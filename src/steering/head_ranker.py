#!/usr/bin/env python3
"""Rank attention heads by the logit-space attribution score (Eq. 9), and write
the correctness direction of every head.

THE SCORE. The target is the first-token contrast between the pool rows the
model answered correctly and those it answered incorrectly, both under the
standard prompt (src/steering/elicitation_target.py):

    delta_p = p(first token | correct) - p(first token | incorrect)     (vocab,)

Pulled back into the residual stream through the unembedding U,

    u = delta_p @ U                                                     (d_model,)

and head h is scored by the logit shift its steering vector delivers through
the head's own output projection:

    delta_h = W_O^h (sigma_h theta_h)       the vector added at alpha = 1
    score_h = <u, delta_h>                  signed, dose-weighted
    cos_h   = score_h / (||u|| ||delta_h||) dose-free

theta_h is the head's unit correctness direction (mean activation of correct
rows minus mean of incorrect rows) and sigma_h the std of the pool's
activations along it, computed exactly as the steering driver computes them.

This is a direct-path measure: it credits a head for the logit shift its
output produces if nothing downstream changes it. That is nearly exact in the
last layers and increasingly optimistic earlier, which is why heads are taken
as the top K inside a late layer band rather than as a global top K. The bands
are derived from the model's own score profile (src/steering/operating_point.py).

Outputs: heads.sh (the top-K heads of each band, shell-sourceable),
directions.npz (the direction of every head) and elicit_scores.npz (score, cos,
norm, u). CPU only; W_O and the unembedding are read straight from the
checkpoint shards in the local model cache.

  python3 -m src.steering.head_ranker \
      --exp1_train_collection <pool collection> --target_npz <elicit_target.npz> \
      --model_name <hub id> --K 8 --bands auto \
      --heads_out heads.sh --directions_out directions.npz --out_npz elicit_scores.npz
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.core import common, io
from src.steering import operating_point, resume, steering_driver

# --------------------------------------------------------------------------
# Reading W_O straight out of the checkpoint (no model materialised)
# --------------------------------------------------------------------------

# The text decoder's key prefix inside a checkpoint. Dense causal LMs store
# the decoder at "model."; a multimodal wrapper nests it one level deeper --
# gemma-4 stores "model.language_model.layers.N...", older conditional-
# generation exports used "language_model.model.layers.N...". The safetensors
# key namespace and the live module tree (common.decoder_layers) name the SAME
# layers in the same order, whichever prefix is in use.
_TEXT_KEY_PREFIXES = ("model.", "model.language_model.", "language_model.model.")


def text_key_prefix(keys) -> str:
    """The prefix under which `keys` stores the decoder layers."""
    for prefix in _TEXT_KEY_PREFIXES:
        if f"{prefix}layers.0.self_attn.o_proj.weight" in keys:
            return prefix
    raise KeyError(
        "cannot find the decoder layers in this checkpoint under any of "
        f"{_TEXT_KEY_PREFIXES}; add its prefix to head_ranker._TEXT_KEY_PREFIXES")


def checkpoint_keys(model_name: str, snap: str, weight_map) -> "set":
    """Every tensor key of the checkpoint at `snap`.

    A single-file model has no index, and the *.json-only snapshot the callers
    start from does not hold model.safetensors -- resolve it through the cache
    the same way the tensor loads below do.
    """
    if weight_map is not None:
        return set(weight_map)
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    cache_dir = common.model_cache_dir(model_name)
    path = os.path.join(snap, "model.safetensors")
    if not os.path.exists(path):
        path = os.path.join(snapshot_download(
            model_name, cache_dir=cache_dir, local_files_only=True,
            allow_patterns=["model.safetensors"]), "model.safetensors")
    with safe_open(path, framework="pt") as f:
        return set(f.keys())


def load_o_proj(model_name: str, layers: Sequence[int]) -> Dict[int, np.ndarray]:
    """{layer: W_O (d_model, layer_width) float32} for the named layers only.

    Read straight out of the safetensors shards in the repo's per-model cache
    (common.model_cache_dir), so this never materialises the
    full model -- eight (4096, 4096) blocks instead of 16 GB of weights. On a
    width-heterogeneous model (gemma-4) the blocks differ per layer, which is
    exactly what the pad-slot guard in score_heads keys on.
    """
    from huggingface_hub import snapshot_download
    from safetensors import safe_open

    cache_dir = common.model_cache_dir(model_name)
    snap = snapshot_download(model_name, cache_dir=cache_dir, local_files_only=True,
                             allow_patterns=["*.json"])
    index_path = os.path.join(snap, "model.safetensors.index.json")
    if os.path.exists(index_path):
        with open(index_path) as f:
            weight_map = json.load(f)["weight_map"]
    else:
        weight_map = None
    prefix = text_key_prefix(checkpoint_keys(model_name, snap, weight_map))

    out: Dict[int, np.ndarray] = {}
    for layer in sorted(set(int(l) for l in layers)):
        key = f"{prefix}layers.{layer}.self_attn.o_proj.weight"
        shard = weight_map[key] if weight_map else "model.safetensors"
        path = os.path.join(snap, shard)
        if not os.path.exists(path):
            # weights were not part of the *.json allow_patterns fetch above;
            # pull just this shard from the cache.
            path = snapshot_download(model_name, cache_dir=cache_dir,
                                     local_files_only=True,
                                     allow_patterns=[shard])
            path = os.path.join(path, shard)
        with safe_open(path, framework="pt") as f:
            out[layer] = f.get_tensor(key).float().numpy()
    return out


def heads_str(heads: Sequence[Tuple[int, int]]) -> str:
    return " ".join(f"L{l}H{h}" for l, h in heads)




def load_unembedding(model_name: str) -> Tuple[np.ndarray, np.ndarray]:
    """(U (vocab, d_model), final_norm_gain (d_model,)) as float32.

    Read straight from the safetensors shards so this never materialises the
    model -- two tensors instead of 16 GB.
    """
    from huggingface_hub import snapshot_download
    from safetensors import safe_open

    cache_dir = common.model_cache_dir(model_name)
    snap = snapshot_download(model_name, cache_dir=cache_dir, local_files_only=True,
                             allow_patterns=["*.json"])
    # A model small enough to fit one file has no index; its weights are all in
    # model.safetensors. Same fallback load_o_proj uses.
    index_path = os.path.join(snap, "model.safetensors.index.json")
    weight_map = None
    if os.path.exists(index_path):
        with open(index_path) as f:
            weight_map = json.load(f)["weight_map"]

    def shard_path(shard: str) -> str:
        path = os.path.join(snap, shard)
        if not os.path.exists(path):
            path = os.path.join(snapshot_download(
                model_name, cache_dir=cache_dir, local_files_only=True,
                allow_patterns=[shard]), shard)
        return path

    def tensor(key: str) -> np.ndarray:
        shard = weight_map[key] if weight_map else "model.safetensors"
        with safe_open(shard_path(shard), framework="pt") as f:
            return f.get_tensor(key).float().numpy()

    # A tied-embedding model has no lm_head; the input embedding IS the decoder.
    # Which keys exist comes from the index when there is one and from the file
    # itself when there is not -- guessing "lm_head.weight" and letting
    # get_tensor raise would report a missing-key error for a model that is
    # simply tied.
    if weight_map is not None:
        keys = set(weight_map)
    else:
        with safe_open(shard_path("model.safetensors"), framework="pt") as f:
            keys = set(f.keys())
    # The decoder's key prefix: "model." on dense LMs, one level deeper on
    # multimodal wrappers (gemma-4: "model.language_model.") -- same
    # resolution as load_o_proj, so both loaders read the same tree.
    prefix = text_key_prefix(keys)
    key = "lm_head.weight" if "lm_head.weight" in keys else f"{prefix}embed_tokens.weight"
    return tensor(key), tensor(f"{prefix}norm.weight")


def score_heads(u: np.ndarray, com: np.ndarray, tuning: np.ndarray,
                model_name: str, num_layers: int, num_heads: int,
                ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(score, cos, resid_norm), each (num_layers, num_heads).

    sigma is recomputed exactly as steering_driver.build_intervention_vectors does, so
    delta_h is the vector the steering run really adds at alpha=1.
    """
    head_dim = tuning.shape[-1]
    u_norm = float(np.linalg.norm(u))
    score = np.zeros((num_layers, num_heads), dtype=np.float32)
    cos = np.zeros_like(score)
    norm = np.zeros_like(score)
    valid = np.ones((num_layers, num_heads), dtype=bool)
    # One pass over the weight shards for all L layers, not one snapshot lookup
    # and shard open per layer.
    W_O = load_o_proj(model_name, range(num_layers))
    for layer in range(num_layers):
        W = W_O[layer]
        for head in range(num_heads):
            # A grid slot past this layer's true o_proj width is HeadCatcher
            # padding on a width-heterogeneous model (gemma-4): its
            # activations are identically zero, so com is the zero vector
            # (normalizing it would be 0/0) and there is nothing there to
            # steer. Score/cos/norm stay 0 and the slot is marked invalid so
            # band_top_k can never select it.
            if (head + 1) * head_dim > W.shape[1]:
                valid[layer, head] = False
                continue
            theta = com[layer, head].astype(np.float32)
            theta = theta / np.linalg.norm(theta)
            sigma = float(np.std(tuning[:, layer, head, :].astype(np.float32) @ theta, ddof=1))
            delta = W[:, head * head_dim:(head + 1) * head_dim] @ (theta * sigma)
            n = float(np.linalg.norm(delta))
            score[layer, head] = float(u @ delta)
            cos[layer, head] = score[layer, head] / (n * u_norm) if n else 0.0
            norm[layer, head] = n
    return score, cos, norm, valid


def band_top_k(score: np.ndarray, num_heads: int, K: int, lo: int, hi: int,
               valid: Optional[np.ndarray] = None) -> List[Tuple[int, int]]:
    """The K highest-scoring heads inside layers [lo, hi].

    A band that names layers this model does not have is an ERROR, not an empty
    selection. Masking everything to -inf and taking an argsort still returns K
    indices -- in whatever arbitrary order the (unstable) sort left the ties --
    so a band of 28-31 on a 28-layer model silently produced a head set led by
    L0H0. That looks like a result and is not one.
    """
    num_layers = score.shape[0]
    if lo > hi:
        raise SystemExit(f"band {lo}-{hi}: lo > hi")
    if lo >= num_layers:
        raise SystemExit(
            f"band {lo}-{hi} names no layer of this model, which has "
            f"{num_layers} layers (L0-L{num_layers - 1}). The default BANDS are "
            f"written for a 32-layer model; set BANDS for this one.")
    if hi >= num_layers:
        print(f"  note: band {lo}-{hi} clipped to {lo}-{num_layers - 1} "
              f"(model has {num_layers} layers)")
        hi = num_layers - 1
    flat = score.reshape(-1).astype(np.float64).copy()
    layers = np.arange(flat.size) // num_heads
    flat[(layers < lo) | (layers > hi)] = -np.inf
    if valid is not None:
        # Pad pseudo-heads of a width-heterogeneous model (see score_heads):
        # nothing lives there, so they are not candidates, not even at score 0.
        flat[~valid.reshape(-1)] = -np.inf
    in_band = int(np.isfinite(flat).sum())
    if in_band < K:
        raise SystemExit(f"band {lo}-{hi} holds {in_band} heads, fewer than K={K}")
    # stable, so a tie between two heads resolves the same way on every run
    order = np.argsort(flat, kind="stable")[::-1][:K]
    return [steering_driver.flattened_idx_to_layer_head(int(i), num_heads) for i in order]


def run(args: argparse.Namespace) -> None:
    from transformers import AutoConfig, AutoTokenizer

    io.assert_model_matches(args.exp1_train_collection, args.model_name,
                            "the elicitation ranking")

    # Skip only when these exact inputs already produced these exact outputs.
    outputs = [os.path.basename(p) for p in
               (args.directions_out, args.heads_out, args.out_npz) if p]
    out_dir = (os.path.dirname(os.path.abspath(args.directions_out))
               if args.directions_out else None)
    sig = resume.signature(
        [p for p in (args.target_npz, args.exclude_rows_file, args.fit_rows_file,
                     os.path.join(args.exp1_train_collection, "ground_truth.csv")) if p],
        model_name=args.model_name, direction_mode="com",
        K=args.K, bands=list(args.bands), elbow_frac=args.elbow_frac,
        gen_dir=None, readout="u.delta")
    if out_dir and not args.force and resume.is_current(out_dir, sig, outputs,
                                                        name="elicit_stamp.json"):
        print(f"elicit is current for this target and pool — "
              f"skipping ({out_dir})")
        return

    # The gain is read (layer_transmission's lens needs it) but not used here.
    U, _gain = load_unembedding(args.model_name)
    cache_dir = common.model_cache_dir(args.model_name)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True,
                                              cache_dir=cache_dir)

    # --- the target: correct-minus-incorrect first-token contrast ---
    z = np.load(args.target_npz, allow_pickle=True)
    delta_p = z["delta_p"]
    print(f"outcome target from {args.target_npz}")
    print(f"  {int(z['n_prompts'])} prompts, agg={str(z['agg'])}, "
          f"correct vs incorrect under {str(z['direct_mode'])}")
    for key, label in (("p_reason", "correct"), ("p_direct", "incorrect")):
        p = z[key]
        print(f"  {label:6} opens with: " + ", ".join(
            f"{tokenizer.decode([int(t)])!r} {p[t]:.3f}" for t in np.argsort(-p)[:6]))
    u = delta_p @ U
    print(f"  ||u|| = {np.linalg.norm(u):.4f}")

    # --- head activations, and the direction to inject at each head ---
    exp4 = args.exp4_train_collection or args.exp1_train_collection
    # The scan hold-out: rows band and alpha are tuned on are never part of
    # the com fit (run_compass writes them before elicit runs). On MATH the
    # scan rows live in another split, so the file names none of this pool.
    exclude = None
    if args.exclude_rows_file:
        exclude = {(r["subject"], str(r["idx"]))
                   for r in csv.DictReader(open(args.exclude_rows_file, encoding="utf-8"))}
    # A pool manifest names the rows of this collection the direction is
    # fitted on; every other row is left out.
    if args.fit_rows_file:
        with open(args.fit_rows_file, encoding="utf-8") as f:
            keep = {(str(s), str(i)) for s, i in json.load(f)["rows"]}
        exclude = {(r["subject"], str(r["idx"]))
                   for r in io.load_ground_truth(args.exp1_train_collection)} - keep
    X, y, _ = io.load_head_collection(args.exp1_train_collection, exp4,
                                      balanced_only=False, drop_truncated=True,
                                      exclude_keys=exclude)
    # The direction: a difference of two class means over the labelled pool
    # rows.
    bank: Dict[str, np.ndarray] = {}
    cfg = common.text_config(
        AutoConfig.from_pretrained(args.model_name, cache_dir=cache_dir))
    # The GRID, not the architecture's head count: on a width-heterogeneous
    # model (gemma-4) the stored rows are padded to the widest layer and split
    # into pseudo-heads of the config head_dim -- see common.head_grid_num_heads.
    # Homogeneous models get exactly num_attention_heads, as before.
    num_heads = common.head_grid_num_heads(cfg, int(X.shape[-1]))
    num_layers = int(cfg.num_hidden_layers)
    if num_heads != int(cfg.num_attention_heads):
        print(f"head grid: {num_heads} pseudo-heads of "
              f"{int(X.shape[-1]) // num_heads} dims per layer "
              f"(config: {int(cfg.num_attention_heads)} heads; widths differ "
              f"per layer, pad slots are masked from selection)")
    print(f"\ncom directions from {len(y)} labelled rows ({int(y.sum())} correct)")
    bank["com"] = steering_driver.get_com_directions(
        steering_driver.split_heads(X, num_heads), y).reshape(num_layers, num_heads, -1)
    tuning = steering_driver.split_heads(X, num_heads)
    head_dim = bank["com"].shape[-1]

    # RANK by the vector that will actually be INJECTED: com. The score is a
    # property of (head, direction) jointly, so ranking one vector and
    # steering another would select heads for a shift the run never applies.
    theta = bank["com"]
    score, cos, norm, valid = score_heads(u, theta, tuning, args.model_name,
                                          num_layers, num_heads)
    if not valid.all():
        print(f"masked {int((~valid).sum())} pad pseudo-head slots "
              f"(beyond their layer's true o_proj width)")

    # "auto" derives the grid from THIS model's own mass profile, which is the
    # only way a band list ports across models: a layer index means nothing
    # without the depth it indexes into.
    if len(args.bands) == 1 and args.bands[0] == "auto":
        args.bands = [f"{lo}-{hi}"
                      for lo, hi in operating_point.derive_bands(score, args.elbow_frac)]
        print(f"\nbands=auto -> {' '.join(args.bands)}   "
              f"(elbow at L{args.bands[0].split('-')[0]}, "
              f"elbow_frac={args.elbow_frac:g})")

    print("\npositive elicitation mass per layer")
    for layer in range(num_layers):
        pos = score[layer][score[layer] > 0]
        if pos.size:
            print(f"  L{layer:<2} sum+={pos.sum():7.4f}  max={score[layer].max():+7.4f}  "
                  f"heads>0={int((score[layer] > 0).sum()):3}")

    for spec in args.bands:
        lo, _, hi = spec.partition("-")
        lo, hi = int(lo), int(hi or lo)
        heads = band_top_k(score, num_heads, args.K, lo, hi, valid)
        s = [float(score[l, h]) for l, h in heads]
        dose = float(sum(norm[l, h] for l, h in heads))
        print(f"\n# layers {lo}-{hi}: top-{args.K} by elicitation score")
        print(f"  HEADS=\"{heads_str(heads)}\" HEADS_TAG=E{lo}_{hi}")
        c = [float(cos[l, h]) for l, h in heads]
        print(f"  score {min(s):+.4f}..{max(s):+.4f}  (all positive: {all(x > 0 for x in s)})")
        # cos is the fraction of the injected vector that points at the target.
        # Below ~0.1 the steering is mostly off-target push: it will degrade the
        # model before it elicits anything, whatever the alpha.
        print(f"  cos(injection,u) {min(c):.4f}..{max(c):.4f}")
        print(f"  sum||r|| per alpha = {dose:.4f}   "
              f"alpha for dose D = D/{dose:.4f}")

    if args.directions_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.directions_out)), exist_ok=True)
        # val_accs is an all-NaN placeholder: the steering driver takes the
        # layer count from its shape.
        payload = {f"{name}_directions": vec.reshape(num_layers * num_heads, -1)
                   for name, vec in bank.items()}
        np.savez(args.directions_out,
                 val_accs=np.full((num_layers, num_heads), np.nan, dtype=np.float32),
                 num_heads=np.array(num_heads), head_dim=np.array(head_dim),
                 **payload)
        print(f"\nwrote {args.directions_out} "
              f"({', '.join(sorted(payload))}; ranked and steered on "
              f"{"com"})")

    if args.heads_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.heads_out)), exist_ok=True)
        with open(args.heads_out, "w") as f:
            # Stamp WHICH model, depth and direction these heads belong to. The
            # file is sourced by bash, so without this a head list selected for
            # one model is indistinguishable from one selected for another --
            # and layer indices do not mean the same thing across depths.
            f.write(f"# {args.model_name}  L0-L{num_layers - 1}  "
                    f"direction={"com"}  K={args.K}\n")
            f.write(f'HEADS_MODEL="{args.model_name}"\n')
            f.write(f"HEADS_NUM_LAYERS={num_layers}\n")
            f.write(f'HEADS_BANDS="{" ".join(args.bands)}"\n')
            for spec in args.bands:
                lo, _, hi = spec.partition("-")
                lo, hi = int(lo), int(hi or lo)
                hs = band_top_k(score, num_heads, args.K, lo, hi, valid)
                f.write(f'HEADS_E{lo}_{hi}="{heads_str(hs)}"\n')
                f.write(f'DOSE_E{lo}_{hi}={sum(norm[l, h] for l, h in hs):.4f}\n')
        print(f"\nwrote {args.heads_out}")

    if args.out_npz:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_npz)), exist_ok=True)
        np.savez(args.out_npz, score=score, cos=cos, resid_norm=norm, u=u)
        print(f"\nwrote {args.out_npz}")

    if out_dir:
        resume.write_stamp(out_dir, sig, name="elicit_stamp.json")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--exclude_rows_file", default=None,
                   help="(subject, idx) CSV of rows to leave OUT of the com fit: "
                        "the scan hold-out, when the scan rows come from the "
                        "fitting pool itself (run_compass SCAN_ROWS_CSV)")
    p.add_argument("--fit_rows_file", default=None,
                   help="a pool manifest (data/<dataset>_<family>calib.json): fit the "
                        "direction on the rows it names and no others")
    p.add_argument("--exp1_train_collection", required=True)
    p.add_argument("--exp4_train_collection", default=None)
    p.add_argument("--target_npz", required=True,
                   help="from src.steering.elicitation_target: the first-token "
                        "contrast between the pool's correct and incorrect rows")
    p.add_argument("--model_name", default="meta-llama/Llama-3.1-8B-Instruct")
    p.add_argument("--K", type=int, default=8)
    p.add_argument("--bands", nargs="+", default=["auto"],
                   help="layer bands as lo-hi, or the single word 'auto' to derive "
                        "the nested grid from this model's own elicitation-mass "
                        "profile (src.steering.operating_point plan). A literal band list is "
                        "model-specific and does not port across depths.")
    p.add_argument("--elbow_frac", type=float, default=operating_point.ELBOW_FRAC,
                   help="bands=auto: a band floor must hold this share of the peak "
                        "layer's mass, and so must every layer above it")
    p.add_argument("--directions_out", default=None,
                   help="write a directions.npz holding the com directions under "
                        "the key steering_driver's --direction looks up, so the steering "
                        "run needs nothing else.")
    p.add_argument("--heads_out", default=None,
                   help="write one shell-sourceable HEADS_<tag>=... line per band, "
                        "so run_compass.sh can consume the selection directly")
    p.add_argument("--out_npz", default=None)
    p.add_argument("--force", action="store_true",
                   help="recompute even when the stamp says it is current")
    run(p.parse_args())


if __name__ == "__main__":
    main()
