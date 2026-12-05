#!/usr/bin/env python3
"""COMPASS steering: add alpha * sigma * theta to the selected attention heads
at every decode step, and generate.

The intervention is the head-level activation shift of Li et al. (2023),
Eq. 2 of that paper:

    x_{l+1} = x_l + sum_h Q_l^h ( Att_l^h(P_l^h x_l) + alpha * sigma_l^h * theta_l^h )

with theta = 0 for every head that is not selected, so head selection is
expressed purely through which slices of the per-layer vector are non-zero.

- theta_l^h  the unit correctness direction of head (l, h): mean activation
  over the pool's correct rows minus the mean over its incorrect rows.
- sigma_l^h  the std of the pool's activations of head (l, h) projected on
  theta_l^h.
- The per-layer vector [sigma^0 theta^0, ..., sigma^{H-1} theta^{H-1}] is
  added, times alpha, to the input of self_attn.o_proj -- where the
  concatenated per-head outputs sit just before the output projection -- at
  the last position, on the prompt and on every generated token.
- The dose follows a cosine schedule over the generation (see RAMPDOWN).

theta and sigma come from one of two places:

  --vectors <file.npz>            a released vector file (src/steering/vectors.py):
                                  nothing is fitted, nothing else is read.
  --exp1_train_collection <dir>   a fitting-pool collection plus the fit
  --probe_report <dir>            directory `run_compass.sh all` wrote
                                  (directions.npz); sigma is computed here.

Generation replays the prompts stored with the standard-prompt collection
(records.jsonl), greedy, and grades each answer against the stored gold. The
stored generations are the alpha = 0 baseline; --sanity N regenerates N rows
with the hooks attached at alpha = 0 and reports whether the text is identical.

Outputs under --out_dir: one resumable gen_<config>.jsonl and
summary_<config>.json per alpha, plus a cumulative sweep_summary.csv.

  python3 -m src.steering.steering_driver \
    --model_name meta-llama/Llama-3.1-8B-Instruct \
    --vectors vectors/llama/gsm8k.npz \
    --exp1_test_collection generations/llama/gsm8k \
    --heads L31H26 L31H24 L31H3 L31H14 L31H1 L31H7 L31H28 L31H15 --heads_tag E31-31 \
    --alpha 16.88 --max_new_tokens 512 --out_dir <out>
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import time
from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from tqdm import tqdm

from src.core import common, grading, io
from src.core.io import (attach_gold_aliases, load_ground_truth,
                         load_head_collection, load_prompts, write_csv, write_json)

# -----------------------------------------------------------------------------
# The intervention primitives. Each mirrors one piece of the reference
# implementation of Li et al. (likenneth/honest_llama); activations are flat
# (N, L, H, D) arrays and the grid sizes are parameters.
# -----------------------------------------------------------------------------


def flattened_idx_to_layer_head(flattened_idx: int, num_heads: int) -> Tuple[int, int]:
    return flattened_idx // num_heads, flattened_idx % num_heads


def layer_head_to_flattened_idx(layer: int, head: int, num_heads: int) -> int:
    return layer * num_heads + head


def split_heads(activations: np.ndarray, num_heads: int) -> np.ndarray:
    """(N, L, H*D) -> (N, L, H, D)."""
    n, layers, hidden = activations.shape
    head_dim = hidden // num_heads
    return activations.reshape(n, layers, num_heads, head_dim)


def get_com_directions(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The correctness direction of every head, flat-indexed: mean activation of
    the correct rows minus mean of the incorrect rows. Unnormalized (callers
    normalize at the point of use). Returns (num_layers * num_heads, head_dim).
    """
    num_layers, num_heads = X.shape[1], X.shape[2]
    com_directions = []
    for layer in tqdm(range(num_layers), desc="get_com_directions"):
        for head in range(num_heads):
            acts = X[:, layer, head, :]
            com_directions.append(np.mean(acts[y == 1], axis=0) - np.mean(acts[y == 0], axis=0))
    return np.array(com_directions)


def build_intervention_vectors(
    top_heads: Sequence[Tuple[int, int]],
    directions: np.ndarray,
    tuning_activations: np.ndarray,
    num_heads: int,
) -> Dict[int, np.ndarray]:
    """Per-layer shift vectors: {layer: (num_heads*head_dim,) float32}.

    The layer vector is zero except in the head_dim slice of each selected
    head, which holds unit_direction * sigma, sigma being the std (ddof=1) of
    the tuning activations projected onto the unit direction. alpha is applied
    by the caller.

    directions: (L*H, head_dim) unnormalized; tuning_activations: (N, L, H, D).
    """
    head_dim = tuning_activations.shape[-1]
    vectors: Dict[int, np.ndarray] = {}
    for layer, head in top_heads:
        vec = vectors.setdefault(layer, np.zeros(num_heads * head_dim, dtype=np.float32))
        direction = directions[layer_head_to_flattened_idx(layer, head, num_heads)].astype(np.float32)
        direction = direction / np.linalg.norm(direction)
        proj_vals = tuning_activations[:, layer, head, :].astype(np.float32) @ direction
        proj_val_std = np.std(proj_vals, ddof=1)
        vec[head * head_dim : (head + 1) * head_dim] = direction * proj_val_std
    return vectors


# -----------------------------------------------------------------------------
# Head lists and the config tag (the one naming rule for gen_/summary_ files)
# -----------------------------------------------------------------------------

HEAD_RE = re.compile(r"^[Ll](\d+)[Hh](\d+)$")
ALT_HEAD_RE = re.compile(r"^(\d+)[:_,](\d+)$")


def parse_head(spec: str) -> Tuple[int, int]:
    """'L45H9' (or '45:9') -> (45, 9)."""
    m = HEAD_RE.match(spec.strip()) or ALT_HEAD_RE.match(spec.strip())
    if not m:
        raise ValueError(f"bad head spec {spec!r}; use L45H9 or 45:9")
    return int(m.group(1)), int(m.group(2))


def parse_heads(specs: Sequence[str]) -> List[Tuple[int, int]]:
    """A head list, order preserved (it is part of the configuration),
    duplicates rejected."""
    heads = [parse_head(s) for s in specs]
    if len(set(heads)) != len(heads):
        dupes = sorted({h for h in heads if heads.count(h) > 1})
        raise ValueError(f"duplicate head(s) in --heads: "
                         f"{', '.join(f'L{l}H{h}' for l, h in dupes)}")
    return heads


def heads_tag(heads: Sequence[Tuple[int, int]], label: Optional[str] = None) -> str:
    """The tag field naming a head set: the label (--heads_tag) verbatim, else
    the set's size and a hash of its members in order."""
    if label:
        return label
    digest = hashlib.sha1(
        ",".join(f"{l}:{h}" for l, h in heads).encode()).hexdigest()[:6]
    return f"sel{len(heads)}_{digest}"


def config_tag(alpha: float, heads_tag: str) -> str:
    """gen_<tag>.jsonl / summary_<tag>.json naming for one steering config:
    the head set, alpha, the direction (com) and the dose schedule (cos)."""
    return f"H{heads_tag}_alpha{alpha:g}_com_cos"


# -----------------------------------------------------------------------------
# Outcome bookkeeping: flips and per-subject accuracy
# -----------------------------------------------------------------------------


def flip_counts(base: np.ndarray, corr: np.ndarray) -> Tuple[int, int]:
    """(wrong->right, right->wrong) counts between baseline and outcome labels."""
    base = np.asarray(base).astype(bool)
    corr = np.asarray(corr).astype(bool)
    return int((corr & ~base).sum()), int((~corr & base).sum())


def per_subject_table(
    subjects: np.ndarray,
    base: np.ndarray,
    corr: np.ndarray,
    flips: bool = False,
) -> Dict[str, Dict]:
    """Per-subject before/after accuracy (+ optional flips)."""
    subjects = np.asarray(subjects)
    base = np.asarray(base)
    corr = np.asarray(corr)
    out: Dict[str, Dict] = {}
    for s in sorted(set(subjects)):
        m = subjects == s
        entry = {
            "n": int(m.sum()),
            "acc": float(corr[m].mean()),
            "baseline_acc": float(base[m].mean()),
        }
        if flips:
            w2r, r2w = flip_counts(base[m], corr[m])
            entry["wrong_to_right"] = w2r
            entry["right_to_wrong"] = r2w
        out[s] = entry
    return out


# -----------------------------------------------------------------------------
# The dose schedule and the hook
# -----------------------------------------------------------------------------
#
# The multiplier on alpha over a generation is
#
#     rate = max(0.5 * (cos(pi * step / RAMPDOWN) + 1), RAMP_FLOOR)
#
# with `step` a per-layer counter of decode passes that resets to 0 on any pass
# carrying more than one position (the prompt). So the dose is a half-cosine
# falling from 1.0 over the first RAMPDOWN generated tokens, clipped at
# RAMP_FLOOR: full dose while the model commits to an approach, then a
# permanent half dose for the rest of the generation.
RAMPDOWN = 50.0
RAMP_FLOOR = 0.5


def cosine_rampdown(current: float, length: float = RAMPDOWN) -> float:
    """1.0 at step 0, 0.0 at step `length`."""
    current = float(np.clip(current, 0.0, length))
    return float(0.5 * (np.cos(np.pi * current / length) + 1))


class Steerer:
    """Adds `alpha * rate * layer_vector` to the o_proj input at position -1,
    in every layer.

    One forward pre-hook per layer, unconditional: the only thing that decides
    whether a head moves is whether its slice of the vector is zero. Layers
    with no selected head carry an all-zero vector and are exact no-ops, and
    alpha == 0 makes every layer one (what --sanity checks).
    """

    def __init__(self, model: Any, layer_vectors: Dict[int, np.ndarray], alpha: float,
                 rampdown: float = RAMPDOWN, ramp_floor: float = RAMP_FLOOR):
        self.alpha = float(alpha)
        self.rampdown = float(rampdown)
        self.ramp_floor = float(ramp_floor)
        # Per-layer decode-step counter. Reset by any pass with more than one
        # position, which is the prompt of the next generate() call -- so
        # nothing has to reset it between batches.
        self.steps: Dict[int, int] = {}
        self.handles = []
        dtype = next(model.parameters()).dtype
        for layer_idx in sorted(layer_vectors):
            shift = torch.tensor(layer_vectors[layer_idx], dtype=dtype)

            def add(x, layer=layer_idx, shift=shift):
                # A decode step feeds exactly one position; the prompt pass
                # feeds the whole prompt and restarts the ramp.
                decode = x.shape[1] == 1
                if not decode:
                    self.steps[layer] = 0
                rate = self._rate(layer)
                if decode:
                    self.steps[layer] = self.steps.get(layer, 0) + 1
                # Vectors are built on the stored grid, which on a
                # width-heterogeneous model (gemma-4) is padded to the widest
                # layer's o_proj width; this layer's true input can be
                # narrower. The pad columns are zero by construction, so
                # truncating to the live width drops nothing.
                width = x.shape[-1]
                if self.alpha != 0.0:
                    x[:, -1, :] = x[:, -1, :] + (self.alpha * rate) * shift[:width].to(x.device)

            module = common.decoder_layers(model)[layer_idx].self_attn.o_proj

            def hook(module, args, add=add):
                add(args[0])
                return None

            self.handles.append(module.register_forward_pre_hook(hook))

    def _rate(self, layer: int) -> float:
        """The multiplier on alpha at this layer's current decode step
        (1.0 on the prompt pass, where the counter is reset)."""
        return max(cosine_rampdown(self.steps.get(layer, 0), self.rampdown),
                   self.ramp_floor)

    def remove(self) -> None:
        for h in self.handles:
            h.remove()


# -----------------------------------------------------------------------------
# sigma * theta for every head of every layer, zero where not selected
# -----------------------------------------------------------------------------


_TUNING_CACHE: Dict[str, np.ndarray] = {}


def load_tuning_activations(args: argparse.Namespace, num_heads: int) -> np.ndarray:
    """The pool activations sigma is measured on: every non-truncated row,
    labels unused. Cached so a sweep loads the per-example files only once."""
    key = args.exp4_train_collection
    if key not in _TUNING_CACHE:
        X_flat, _, _ = load_head_collection(
            args.exp1_train_collection, args.exp4_train_collection,
            balanced_only=False, drop_truncated=True,
        )
        _TUNING_CACHE[key] = split_heads(X_flat, num_heads)
    return _TUNING_CACHE[key]


def assert_structure(
    vectors: Dict[int, np.ndarray],
    top_heads: Sequence[Tuple[int, int]],
    num_layers: int,
    num_heads: int,
    head_dim: int,
) -> None:
    """Verify the built vectors before a single token is generated: every
    layer present, a non-zero shift in the slice of each selected head, and
    exactly zero everywhere else."""
    selected = set(map(tuple, top_heads))
    assert len(selected) == len(top_heads), "duplicate head in top_heads"
    assert set(vectors) == set(range(num_layers)), (
        f"expected all {num_layers} layers; got {sorted(vectors)}")
    n_nonzero = 0
    for layer in range(num_layers):
        vec = vectors[layer]
        assert vec.shape == (num_heads * head_dim,), f"layer {layer}: {vec.shape}"
        for head in range(num_heads):
            block = vec[head * head_dim: (head + 1) * head_dim]
            if (layer, head) in selected:
                norm = float(np.linalg.norm(block))
                assert norm > 0, f"selected head ({layer},{head}) has a zero shift"
                n_nonzero += 1
            else:
                assert not block.any(), (
                    f"not-selected head ({layer},{head}) has a non-zero theta")
    assert n_nonzero == len(selected), "selected-head count mismatch"


def build_layer_vectors(args: argparse.Namespace) -> Tuple[Dict[int, np.ndarray], List[Tuple[int, int]]]:
    """{layer: (num_heads*head_dim,)} for EVERY layer: sigma * theta in the
    slice of each selected head, zero on every other head."""
    top_heads = parse_heads(args.heads)
    if args.vectors:
        from src.steering import vectors as vector_file
        vectors = vector_file.layer_vectors(args.vectors, top_heads)
        theta, _ = vector_file.load(args.vectors)
        num_layers, num_heads, head_dim = theta.shape
    else:
        data = np.load(os.path.join(args.probe_report, "directions.npz"))
        num_heads = int(data["num_heads"])
        num_layers = int(data["val_accs"].shape[0])
        tuning = load_tuning_activations(args, num_heads)
        head_dim = tuning.shape[-1]
        occupied = build_intervention_vectors(
            top_heads, data["com_directions"], tuning, num_heads)
        vectors = {layer: occupied.get(layer, np.zeros(num_heads * head_dim, dtype=np.float32))
                   for layer in range(num_layers)}
    assert_structure(vectors, top_heads, num_layers, num_heads, head_dim)

    per_layer = {l: sum(1 for a, _ in top_heads if a == l)
                 for l in sorted({a for a, _ in top_heads})}
    norms = [float(np.linalg.norm(vectors[l])) for l in per_layer]
    print(f"heads={heads_tag(top_heads, args.heads_tag)}: {len(top_heads)} heads across "
          f"{len(per_layer)}/{num_layers} layers (heads per layer {per_layer}); "
          f"non-zero vector norms min/max = {min(norms):.3f}/{max(norms):.3f}")
    return vectors, top_heads


class Heartbeat:
    """Whole-line progress for a log file, for when the tqdm bar is disabled
    (TQDM_DISABLE=1): at most one line per `step_frac` of the work."""

    def __init__(self, tag: str, total: int, step_frac: float = 0.1):
        self.tag, self.total = tag, int(total or 0)
        self.step = max(1, int(self.total * step_frac))
        self.done = 0
        self.next_at = self.step
        self.start = time.time()
        self.enabled = bool(os.environ.get("TQDM_DISABLE")) and self.total > 0
        if self.enabled:
            print(f"[{tag}] generating {self.total} rows", flush=True)

    def update(self, n: int) -> None:
        self.done += int(n)
        if not self.enabled or self.done < self.next_at:
            return
        self.next_at = self.done + self.step
        elapsed = time.time() - self.start
        rate = self.done / elapsed if elapsed > 0 else 0.0
        eta = (self.total - self.done) / rate if rate > 0 else float("nan")
        print(f"[{self.tag}] {self.done}/{self.total} rows "
              f"({100.0 * self.done / self.total:.0f}%)  "
              f"{rate * 60:.1f} rows/min  elapsed {elapsed / 60:.1f}m  "
              f"eta {eta / 60:.1f}m", flush=True)


# -----------------------------------------------------------------------------
# Rows
# -----------------------------------------------------------------------------


def select_rows(args: argparse.Namespace) -> List[Dict[str, str]]:
    """The rows to steer. Accuracy is always correct / ALL addressed rows: a
    whole-split run addresses every row of the split, and the rows whose
    standard-prompt generation hit the token cap are not steered but stay in
    the denominator, written to the gen file as skipped (incorrect) records.
    """
    all_rows = load_ground_truth(args.exp1_test_collection)
    args.split_n = len(all_rows)
    rows = [r for r in all_rows if r["truncated"] == "0"]
    args.skipped_rows = []
    # An explicit row list names the rows outright (the scan's dev rows), so
    # every band and alpha is compared on the identical problems.
    if args.row_ids_file:
        wanted = load_row_ids(args.row_ids_file)
        by_key = {(r["subject"], str(r["idx"])): r for r in rows}
        missing = [k for k in wanted if k not in by_key]
        if missing:
            raise SystemExit(
                f"{args.row_ids_file}: {len(missing)} of {len(wanted)} named rows are not "
                f"in {args.exp1_test_collection} (first {missing[0]}). The row list and "
                "the collection disagree — regenerate the row list against this collection.")
        print(f"row list: {len(wanted)} rows from {args.row_ids_file}")
        args.covers_split = False
        return [by_key[k] for k in wanted]
    # --subset 0 (the default) is the whole split.
    if not args.subset or args.subset >= len(rows):
        args.covers_split = True
        args.skipped_rows = [r for r in all_rows if r["truncated"] != "0"]
        return rows
    # a seeded subsample, stratified by (subject, baseline correctness)
    strata: Dict[Tuple[str, str], List[Dict[str, str]]] = defaultdict(list)
    for r in rows:
        strata[(r["subject"], r["correct"])].append(r)
    args.covers_split = False
    rng = np.random.default_rng(args.seed)
    picked: List[Dict[str, str]] = []
    for key in sorted(strata):
        group = strata[key]
        k = max(1, round(args.subset * len(group) / len(rows)))
        idx = rng.choice(len(group), size=min(k, len(group)), replace=False)
        picked.extend(group[i] for i in idx)
    return picked


def load_row_ids(path: str) -> List[Tuple[str, str]]:
    """(subject, idx) pairs from a CSV, order preserved, duplicates rejected."""
    import csv as _csv

    with open(path, newline="") as f:
        rows = list(_csv.DictReader(f))
    if not rows or "subject" not in rows[0] or "idx" not in rows[0]:
        raise SystemExit(f"{path}: expected a CSV with 'subject' and 'idx' columns")
    keys = [(str(r["subject"]), str(r["idx"])) for r in rows]
    if len(set(keys)) != len(keys):
        raise SystemExit(f"{path}: duplicate (subject, idx) rows")
    return keys


def load_done(path: str) -> Dict[Tuple[str, str], Dict]:
    if not os.path.exists(path):
        return {}
    return {(str(r["subject"]), str(r["idx"])): r for r in common.load_records(path)}


# -----------------------------------------------------------------------------
# One configuration
# -----------------------------------------------------------------------------


def run_config(
    args: argparse.Namespace,
    get_model: Callable[[], Tuple[Any, Any]],
    rows: List[Dict[str, str]],
    prompts: Dict[Tuple[str, str], str],
) -> Dict:
    heads = parse_heads(args.heads)
    tag = config_tag(args.current_alpha, heads_tag(heads, args.heads_tag))
    gen_path = os.path.join(args.out_dir, f"gen_{tag}.jsonl")
    done = load_done(gen_path)
    os.makedirs(args.out_dir, exist_ok=True)
    added = ensure_skipped_records(gen_path, done, args.skipped_rows)
    if added:
        print(f"{tag}: {added} baseline-truncated rows recorded as skipped "
              "(incorrect on both sides; in the denominator)")
    pending = [(i, r) for i, r in enumerate(rows) if (r["subject"], r["idx"]) not in done]

    # Nothing left to generate: rebuild the summary from the stored rows. The
    # resume path loads neither the model nor any activations.
    if not pending:
        print(f"{tag}: {len(done)}/{len(rows) + len(args.skipped_rows)} "
              "rows already on disk — "
              "nothing to do, summary rebuilt from gen_" + tag + ".jsonl")
        return summarize_config(args, tag, rows, done, heads)

    vectors, top_heads = build_layer_vectors(args)

    # The model family's grader, the same one the standard-prompt collection
    # was graded with.
    grader = grading.grader_for(args.model_name)

    def steered_record(r: Dict[str, str], text: str, truncated: bool) -> Dict:
        pred = grader.extract(text)
        return {
            "subject": r["subject"], "idx": r["idx"],
            "gold_answer": r["gold_answer"],
            "baseline_correct": int(r["correct"]),
            "pred_answer": pred,
            # A generation that hit the cap is graded on its partial text like
            # any other row.
            "correct": int(grader.is_correct(pred, r)),
            "truncated": int(truncated),
            "steered": 1,
            "generated_text": text,
        }

    bs = max(1, int(args.batch_size))
    tokenizer, model = get_model()
    steerer = Steerer(model, vectors, args.current_alpha,
                      rampdown=args.rampdown, ramp_floor=args.ramp_floor)
    try:
        with open(gen_path, "a", encoding="utf-8") as f:
            bar = tqdm(total=len(pending), desc=tag, unit="gen")
            beat = Heartbeat(tag, bar.total)
            for start in range(0, len(pending), bs):
                chunk = pending[start:start + bs]
                out = common.generate_batch(
                    tokenizer, model, [prompts[(r["subject"], r["idx"])] for _, r in chunk],
                    max_new_tokens=args.max_new_tokens, temperature=0.0,
                    max_prompt_tokens=args.max_prompt_tokens,
                )
                bar.update(len(chunk))
                beat.update(len(chunk))
                for (_, r), res in zip(chunk, out):
                    rec = steered_record(r, *res)
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
                    done[(r["subject"], r["idx"])] = rec
            bar.close()
    finally:
        steerer.remove()

    return summarize_config(args, tag, rows, done, top_heads)


def skipped_record(r: Dict[str, str]) -> Dict:
    """A baseline-truncated row that is never steered: in the denominator,
    incorrect on both sides, marked `skipped`."""
    return {
        "subject": r["subject"], "idx": r["idx"],
        "gold_answer": r["gold_answer"],
        "baseline_correct": 0, "pred_answer": "", "correct": 0,
        "truncated": 1, "steered": 0, "skipped": 1,
        "generated_text": "",
    }


def ensure_skipped_records(gen_path: str, done: Dict[Tuple[str, str], Dict],
                           skipped_rows: List[Dict[str, str]]) -> int:
    """Append a skipped record for every baseline-truncated row of a
    whole-split run that the gen file does not yet hold. Returns the count."""
    missing = [r for r in skipped_rows if (r["subject"], r["idx"]) not in done]
    if missing:
        with open(gen_path, "a", encoding="utf-8") as f:
            for r in missing:
                rec = skipped_record(r)
                f.write(json.dumps(rec) + "\n")
                done[(r["subject"], r["idx"])] = rec
    return len(missing)


def summarize_config(
    args: argparse.Namespace,
    tag: str,
    rows: List[Dict[str, str]],
    done: Dict[Tuple[str, str], Dict],
    top_heads: List[Tuple[int, int]],
) -> Dict:
    """summary_<tag>.json, derived purely from gen_<tag>.jsonl."""
    addressed = list(rows) + list(args.skipped_rows)
    recs = [done[(r["subject"], r["idx"])] for r in addressed
            if (r["subject"], r["idx"]) in done]
    trunc = np.array([int(x["truncated"]) for x in recs], dtype=bool)
    corr = np.array([int(x["correct"]) for x in recs])
    base = np.array([int(x["baseline_correct"]) for x in recs]) * (~np.array(
        [int(x.get("skipped", 0)) for x in recs], dtype=bool))
    skipped = np.array([int(x.get("skipped", 0)) for x in recs], dtype=bool)
    subjects = np.array([x["subject"] for x in recs])
    per_subject = per_subject_table(subjects, base, corr)
    w2r, r2w = flip_counts(base, corr)
    summary = {
        "config": tag,
        "K": len(top_heads),
        "alpha": args.current_alpha,
        "schedule": "cosine",
        "rampdown": args.rampdown,
        "ramp_floor": args.ramp_floor,
        "direction": "com",
        "direction_name": "com",
        "random_heads": 0,
        # correct / all addressed rows; `n` is the denominator
        "n": len(recs),
        "n_generated": int((~skipped).sum()),
        "n_skipped": int(skipped.sum()),
        "accuracy": float(corr.mean()),
        "baseline_accuracy": float(base.mean()),
        "delta": float(corr.mean() - base.mean()),
        "truncation_rate": float(trunc[~skipped].mean()) if (~skipped).any() else None,
        "flipped_to_correct": w2r,
        "flipped_to_wrong": r2w,
        "per_subject": per_subject,
        "heads_tag": heads_tag(top_heads, args.heads_tag),
        "top_heads": [[int(l), int(h)] for l, h in top_heads],
        "heads_per_layer": {str(l): sum(1 for a, _ in top_heads if a == l)
                            for l in sorted({a for a, _ in top_heads})},
        "layers_touched": len({l for l, _ in top_heads}),
    }
    # Atomic: a config counts as done when its summary exists.
    write_json(os.path.join(args.out_dir, f"summary_{tag}.json"), summary)
    print({k: summary[k] for k in ("config", "n", "n_generated", "n_skipped",
                                   "accuracy", "baseline_accuracy", "delta",
                                   "truncation_rate", "flipped_to_correct", "flipped_to_wrong")})
    return summary


def sanity_alpha0(args, tokenizer, model, rows, prompts) -> None:
    """With hooks attached on every layer and alpha = 0, regenerate the first
    --sanity rows (unbatched, greedy) and report whether each equals the
    stored standard-prompt generation: the hook plumbing itself is inert."""
    vectors, _ = build_layer_vectors(args)
    steerer = Steerer(model, vectors, alpha=0.0,
                      rampdown=args.rampdown, ramp_floor=args.ramp_floor)
    records = {(str(r["subject"]), str(r["idx"])): r
               for r in common.load_records(os.path.join(args.exp1_test_collection, "records.jsonl"))}
    try:
        for r in rows[: args.sanity]:
            key = (r["subject"], r["idx"])
            text = common.generate_one(
                tokenizer, model, prompts[key],
                max_new_tokens=args.max_new_tokens, temperature=0.0,
                max_prompt_tokens=args.max_prompt_tokens,
            )
            stored = records[key]["generated_text"]
            status = "IDENTICAL" if text == stored else "MISMATCH"
            print(f"sanity alpha=0 {key}: {status}")
            if status == "MISMATCH":
                print(f"  stored : {stored[:160]!r}\n  regen  : {text[:160]!r}")
    finally:
        steerer.remove()


def run(args: argparse.Namespace) -> None:
    # Both collections must belong to the model about to be steered.
    for collection, what in ((args.exp1_train_collection, "the steering directions"),
                             (args.exp1_test_collection, "the prompts being steered")):
        if collection:
            io.assert_model_matches(collection, args.model_name, what)
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    rows = select_rows(args)
    prompts = load_prompts(args.exp1_test_collection)
    rows = [r for r in rows if (r["subject"], r["idx"]) in prompts]
    # The CSV holds one gold answer; accepted alternatives live in
    # records.jsonl, and the steered rows are graded against the same list.
    attach_gold_aliases(args.exp1_test_collection, rows)
    n_skip = len(args.skipped_rows)
    n_addr = len(rows) + n_skip
    print(f"{n_addr} rows addressed: {len(rows)} to steer + {n_skip} baseline-truncated "
          f"(skipped, incorrect on both sides); baseline acc "
          f"{sum(int(r['correct']) for r in rows) / max(n_addr, 1):.4f} over all {n_addr}")

    # Loaded on first use: a fully resumed sweep has no forward pass to make.
    loaded: List[Tuple[Any, Any]] = []

    def get_model() -> Tuple[Any, Any]:
        if not loaded:
            loaded.append(common.load_model_and_tokenizer(args.model_name, args.dtype))
        return loaded[0]

    if args.sanity > 0:
        sanity_alpha0(args, *get_model(), rows, prompts)

    for alpha in args.alpha:
        args.current_alpha = alpha
        run_config(args, get_model, rows, prompts)

    rebuild_sweep_summary(args.out_dir)


SWEEP_SUMMARY_FIELDS = [
    "config", "K", "alpha",
    "schedule", "rampdown", "ramp_floor",
    "direction", "direction_name", "random_heads", "n", "n_generated", "n_skipped",
    "accuracy", "baseline_accuracy", "delta", "truncation_rate",
    "flipped_to_correct", "flipped_to_wrong", "layers_touched"]


def rebuild_sweep_summary(out_dir: str) -> None:
    """Rebuild sweep_summary.csv from every summary_*.json in the directory,
    so reruns and resumed sweeps always produce the same file."""
    summaries = []
    for path in glob.glob(os.path.join(out_dir, "summary_*.json")):
        with open(path) as f:
            summaries.append(json.load(f))
    if not summaries:
        return
    summaries.sort(key=lambda s: (int(s.get("K", 0)), float(s.get("alpha") or 0),
                                  str(s.get("config", ""))))
    sweep_path = os.path.join(out_dir, "sweep_summary.csv")
    write_csv(sweep_path, summaries, SWEEP_SUMMARY_FIELDS)
    print(f"sweep_summary.csv rebuilt from {len(summaries)} summaries -> {sweep_path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--exp1_test_collection", required=True,
                   help="the standard-prompt collection to steer: its stored prompts are "
                        "replayed and its labels are the baseline")
    p.add_argument("--vectors", default=None,
                   help="a vector file (theta and sigma per head, src/steering/vectors.py). "
                        "With it nothing is fitted and no pool is read")
    p.add_argument("--exp1_train_collection", default=None,
                   help="without --vectors: the fitting-pool collection sigma is measured on")
    p.add_argument("--exp4_train_collection", default=None,
                   help="dir holding the pool's head/ activations (default: --exp1_train_collection)")
    p.add_argument("--probe_report", default=None,
                   help="without --vectors: the fit directory holding directions.npz")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--model_name", default="meta-llama/Llama-3.1-8B-Instruct")
    p.add_argument("--dtype", default="bf16", choices=list(common.DTYPES))
    p.add_argument("--mode", default="sweep", choices=["sweep"], help=argparse.SUPPRESS)
    p.add_argument("--K", type=int, nargs="+", default=None, help=argparse.SUPPRESS)
    p.add_argument("--heads", nargs="+", required=True,
                   help="the heads to steer, e.g. L31H26 L31H24 ... (order is part of the config)")
    p.add_argument("--heads_tag", default=None,
                   help="short label naming the head set in filenames, e.g. E31-31 "
                        "(default: sel<N>_<hash>)")
    p.add_argument("--alpha", type=float, nargs="+", default=[15.0],
                   help="steering strength; several values run one config each")
    p.add_argument("--direction", default="com", choices=["com"], help=argparse.SUPPRESS)
    p.add_argument("--steer_steps", default="all", choices=["all"], help=argparse.SUPPRESS)
    p.add_argument("--rampdown", type=float, default=RAMPDOWN,
                   help="decode steps over which the dose falls from full to the floor")
    p.add_argument("--ramp_floor", type=float, default=RAMP_FLOOR,
                   help="the dose the ramp clips at, as a fraction of alpha")
    p.add_argument("--subset", type=int, default=0,
                   help="0 (default): the entire split. N > 0: a seeded, stratified "
                        "subsample of N rows")
    p.add_argument("--row_ids_file", default=None,
                   help="CSV with subject,idx columns naming exactly the rows to "
                        "generate, in place of the whole split (the scan's dev rows)")
    p.add_argument("--sanity", type=int, default=0,
                   help="check N alpha=0 generations against the stored standard-prompt text")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--max_new_tokens", type=int, default=2048)
    p.add_argument("--max_prompt_tokens", type=int, default=2048)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if any(a < 0 for a in args.alpha):
        p.error("alpha must be >= 0")
    try:
        args.K = [len(parse_heads(args.heads))]
    except ValueError as exc:
        p.error(str(exc))
    if args.vectors:
        if args.exp1_train_collection or args.probe_report:
            p.error("--vectors replaces --exp1_train_collection / --probe_report; pass one or the other")
    elif not (args.exp1_train_collection and args.probe_report):
        p.error("pass --vectors, or both --exp1_train_collection and --probe_report")
    if args.exp4_train_collection is None:
        args.exp4_train_collection = args.exp1_train_collection
    return args


if __name__ == "__main__":
    run(parse_args())
