#!/usr/bin/env python3
"""The steering vectors of one fit, in one file.

A vector file holds, for every attention head of the model:

    theta  (L, H, D)  the unit correctness direction (Eq. 3); zero where a head
                      has none (pad slots of a width-heterogeneous model)
    sigma  (L, H)     the std of the fitting pool's activations along theta (Eq. 4)
    score  (L, H)     the attribution score heads are ranked by (Eq. 9)

Steering adds alpha * sigma * theta to the selected heads (Eq. 5), so a vector
file, a head list and an alpha are everything inference needs:

    python3 -m src.steering.steering_driver --vectors vectors/llama/gsm8k.npz ...

The files under vectors/ are the paper's. To write the same file from your own
fit (after `./run_compass.sh all`) and compare the two:

    python3 -m src.steering.vectors export --collection <pool dir> --fit <outcome dir> --out mine.npz
    python3 -m src.steering.vectors compare mine.npz vectors/llama/gsm8k.npz --heads L31H26 L31H24
"""

from __future__ import annotations

import argparse
import os
from typing import Dict, Optional, Sequence, Tuple

import numpy as np


def export(collection: str, fit_dir: str, out: str) -> None:
    """theta and sigma for every head, computed exactly as the steering driver
    computes them for the heads it steers (build_intervention_vectors)."""
    from src.core import io
    from src.steering import steering_driver

    data = np.load(os.path.join(fit_dir, "directions.npz"))
    num_heads = int(data["num_heads"])
    com = data["com_directions"]
    X, _, _ = io.load_head_collection(collection, collection,
                                      balanced_only=False, drop_truncated=True)
    tuning = steering_driver.split_heads(X, num_heads)
    num_layers, head_dim = tuning.shape[1], tuning.shape[-1]
    theta = np.zeros((num_layers, num_heads, head_dim), dtype=np.float32)
    sigma = np.zeros((num_layers, num_heads), dtype=np.float32)
    for layer in range(num_layers):
        for head in range(num_heads):
            direction = com[layer * num_heads + head].astype(np.float32)
            norm = np.linalg.norm(direction)
            if not np.isfinite(norm) or norm == 0:
                continue
            direction = direction / norm
            theta[layer, head] = direction
            sigma[layer, head] = np.std(
                tuning[:, layer, head, :].astype(np.float32) @ direction, ddof=1)
    payload = {"theta": theta, "sigma": sigma}
    scores = os.path.join(fit_dir, "elicit_scores.npz")
    if os.path.exists(scores):
        payload["score"] = np.load(scores)["score"].astype(np.float32)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    np.savez_compressed(out, **payload)
    print(f"wrote {out}: {num_layers} layers x {num_heads} heads x {head_dim} dims, "
          f"sigma from {len(X)} pool rows")


def load(path: str) -> Tuple[np.ndarray, np.ndarray]:
    z = np.load(path)
    return z["theta"], z["sigma"]


def layer_vectors(path: str, heads: Sequence[Tuple[int, int]]) -> Dict[int, np.ndarray]:
    """{layer: (H*D,)} for every layer: sigma * theta in the slice of each
    selected head, zero everywhere else."""
    theta, sigma = load(path)
    num_layers, num_heads, head_dim = theta.shape
    vectors = {layer: np.zeros(num_heads * head_dim, dtype=np.float32)
               for layer in range(num_layers)}
    for layer, head in heads:
        if sigma[layer, head] == 0:
            raise SystemExit(f"{path}: head L{layer}H{head} has no direction")
        vectors[layer][head * head_dim:(head + 1) * head_dim] = (
            theta[layer, head] * sigma[layer, head])
    return vectors


def compare(a: str, b: str, heads: Optional[Sequence[str]] = None) -> None:
    from src.steering import steering_driver

    (ta, sa), (tb, sb) = load(a), load(b)
    if ta.shape != tb.shape:
        raise SystemExit(f"different head grids: {ta.shape} vs {tb.shape}")
    if heads:
        picked = steering_driver.parse_heads(heads)
    else:
        picked = [(l, h) for l in range(ta.shape[0]) for h in range(ta.shape[1])
                  if sa[l, h] > 0 and sb[l, h] > 0]
    cos = np.array([float(ta[l, h] @ tb[l, h]) for l, h in picked])
    rel = np.array([abs(float(sa[l, h]) - float(sb[l, h])) / float(sb[l, h]) for l, h in picked])
    print(f"{len(picked)} heads: cos(theta) min {cos.min():.6f} mean {cos.mean():.6f}; "
          f"sigma relative difference max {rel.max():.2e}")
    print("identical" if all(np.array_equal(ta[l, h], tb[l, h]) and sa[l, h] == sb[l, h]
                             for l, h in picked) else "not bit-identical")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export", help="write a fit's vectors to one file")
    e.add_argument("--collection", required=True, help="the fitting-pool collection")
    e.add_argument("--fit", required=True, help="the fit directory (directions.npz)")
    e.add_argument("--out", required=True)
    c = sub.add_parser("compare", help="compare two vector files")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--heads", nargs="+", default=None,
                   help="compare these heads only (L31H26 ...); default: every head")
    args = p.parse_args()
    if args.cmd == "export":
        export(args.collection, args.fit, args.out)
    else:
        compare(args.a, args.b, args.heads)


if __name__ == "__main__":
    main()
