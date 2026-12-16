#!/usr/bin/env python3
"""Fit the STRATA_L3_PF_PREGATE matrices (the next-layer L3 prefetch's pre-gate) from STRATA_L3_PF_DUMP recordings.

The L3 prefetch (STRATA_L3_PF) guesses layer l+1's experts by applying layer l+1's router to layer l's MoE input. The
pre-gate replaces that router, for the guess only, by W' = R(l+1) + dW, where dW is a ridge fit of the residual
drift: x(l) -> R(l+1) x(l+1) - R(l+1) x(l). Routing and arithmetic never see W', so the fit cannot change outputs.

How to make a file:
  1. Record: run the engine with STRATA_L3_PF=2 and STRATA_L3_PF_DUMP=<dump.bin> on prompts that are NOT the ones
     you benchmark with (e.g. `q4bench.py probe:160`, the 45-prompt probe corpus: ~3.5 GB, ~134k layer pairs).
     Windows of more than 16 rows (prefill) are not recorded.
  2. Fit:   python tools/pregate_fit.py --gguf <model.gguf> --out pregate.bin dump1.bin [dump2.bin ...] [--lam 1000]
  3. Use:   STRATA_L3_PF_PREGATE=pregate.bin
  Optional: --eval <dump.bin> prints the top-16 / top-6 recall of the misses, plain router vs fitted, on held-out data.

Dump record (little endian): int32 layer, n_tok, k, n_embd; f32 x[n_tok*n_embd]; int32 ids[n_tok*k]; u8 resident[n_expert].
Output (PGT1): "PGT1", int32 count, n_expert, n_embd, then per matrix int32 layer + bf16[n_expert*n_embd] (row = expert).
Needs numpy and the vendored gguf-py (engine/third_party/strata-gguf-py).
"""
from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine" / "third_party" / "strata-gguf-py"))


def bf16_round(a: np.ndarray) -> np.ndarray:
    u = a.astype(np.float32).view(np.uint32)
    return (((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16).astype(np.uint32).view(np.float32)


def load_routers(gguf: str) -> dict[int, np.ndarray]:
    from gguf import GGUFReader
    out = {}
    for t in GGUFReader(gguf).tensors:
        if t.name.endswith(".ffn_gate_inp.weight"):
            out[int(t.name.split(".")[1])] = bf16_round(np.array(t.data, dtype=np.float32))
    return out


def records(path: str, n_expert: int):
    """Yields (layer, x, ids, resident) from a dump; stops at a truncated tail."""
    with open(path, "rb") as f:
        while True:
            h = f.read(16)
            if len(h) < 16:
                return
            layer, nt, k, ne = struct.unpack("4i", h)
            body = f.read(4 * nt * ne + 4 * nt * k + n_expert)
            if len(body) < 4 * nt * ne + 4 * nt * k + n_expert or nt <= 0 or ne <= 0:
                return
            if nt > 16:   # prefill windows (dumps made before the engine skipped them)
                continue
            x = np.frombuffer(body, np.float32, nt * ne)
            ids = np.frombuffer(body, np.int32, nt * k, 4 * nt * ne)
            res = np.frombuffer(body, np.uint8, n_expert, 4 * nt * ne + 4 * nt * k)
            yield layer, x.reshape(nt, ne), ids.reshape(nt, k), res


def pairs(path: str, n_expert: int):
    """Yields (l, x(l), x(l+1), ids(l+1), resident(l+1)): consecutive records of one window (same rows)."""
    prev = []
    for r in records(path, n_expert):
        for p in prev:
            if r[0] == p[0] + 1 and r[1].shape[0] == p[1].shape[0]:
                yield p[0], p[1], r[1], r[2], r[3]
                break
        prev = (prev + [r])[-3:]


def picks(logits: np.ndarray, resident: np.ndarray, k: int = 10, n: int = 16) -> list[int]:
    """The engine's votes: each row's top k vote k - rank for non-resident experts; the best n."""
    v = np.zeros(logits.shape[1])
    for z in logits:
        for r, e in enumerate(np.argsort(-z, kind="stable")[:k]):
            if not resident[e]:
                v[e] += k - r
    return [int(e) for e in np.argsort(-v, kind="stable") if v[e] > 0][:n]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dumps", nargs="+", help="STRATA_L3_PF_DUMP files to fit on")
    ap.add_argument("--gguf", required=True, help="the model GGUF (its ffn_gate_inp routers)")
    ap.add_argument("--out", help="PGT1 file to write")
    ap.add_argument("--lam", type=float, default=1000.0, help="ridge strength (default 1000)")
    ap.add_argument("--eval", help="held-out dump: print recall of the misses, router vs fitted")
    ap.add_argument("--k", type=int, default=10, help="--eval vote depth (STRATA_L3_PF_K, default 10)")
    a = ap.parse_args()

    R = load_routers(a.gguf)
    n_expert, n_embd = next(iter(R.values())).shape
    G: dict[int, np.ndarray] = {}
    B: dict[int, np.ndarray] = {}
    count: dict[int, int] = {}
    buf: dict[int, list] = {}

    def flush(l: int) -> None:
        X = np.concatenate([p[0] for p in buf[l]]).astype(np.float64)
        D = (np.concatenate([p[1] for p in buf[l]]).astype(np.float64) - X) @ R[l + 1].astype(np.float64).T
        G[l] = G.get(l, 0) + X.T @ X
        B[l] = B.get(l, 0) + X.T @ D
        count[l] = count.get(l, 0) + X.shape[0]
        buf[l] = []

    for d in a.dumps:   # accumulate X'X and X'D per layer in blocks, so the dumps need not fit in RAM
        for l, x, x2, _, _ in pairs(d, n_expert):
            if l + 1 not in R:
                continue
            buf.setdefault(l, []).append((x, x2))
            if len(buf[l]) >= 2048:
                flush(l)
    for l in list(buf):
        if buf[l]:
            flush(l)
    W = {}
    for l in sorted(G):
        dW = np.linalg.solve(G[l] + a.lam * np.eye(n_embd), B[l]).T
        W[l + 1] = bf16_round((R[l + 1].astype(np.float64) + dW).astype(np.float32))
    print(f"fitted {len(W)} matrices from {sum(count.values())} rows, lambda {a.lam:g}")
    if a.out:
        with open(a.out, "wb") as f:
            f.write(b"PGT1")
            f.write(struct.pack("3i", len(W), n_expert, n_embd))
            for layer, m in sorted(W.items()):
                f.write(struct.pack("i", layer))
                f.write((m.view(np.uint32) >> 16).astype("<u2").tobytes())
        print(f"wrote {a.out}")
    if a.eval:
        hit = np.zeros(4)
        tot = 0
        for l, x, _, ids2, res2 in pairs(a.eval, n_expert):
            miss = {int(e) for e in np.unique(ids2) if not res2[e]}
            if not miss or l + 1 not in W:
                continue
            p0 = picks(x @ R[l + 1].T, res2, a.k)
            p1 = picks(x @ W[l + 1].T, res2, a.k)
            hit += [len(miss & set(p0)), len(miss & set(p1)), len(miss & set(p0[:6])), len(miss & set(p1[:6]))]
            tot += len(miss)
        if tot:
            h = 100 * hit / tot
            print(f"recall of {tot} misses: top 16 router {h[0]:.1f}% fitted {h[1]:.1f}%; top 6 {h[2]:.1f}% -> {h[3]:.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
