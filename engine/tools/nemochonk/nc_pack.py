#!/usr/bin/env python3
"""NemoChonk-Nano: official safetensors -> the engine's pack (dense.bin, experts.bin, index.txt).

experts.bin   one record of 3 342 336 bytes per expert, layers in order (28 trunk MoE layers, then the MTP block).
              The MXFP4 codes and E8M0 scales are kept exactly; only their order changes.
              w1 (4096 x 768) then w2 (768 x 4096), each: codes, then scales.
              codes : [row/16][col/8][row%16][4 bytes]; byte c holds column c (low nibble) and column 4+c (high)
              scales: [row/16][col/32][row%16] u8, value 2^(s-127), 0 = zero
dense.bin     every other text tensor as BF16 or F32, rows first, 4096-byte aligned; the engine quantizes at load.
index.txt     name dtype rows cols offset bytes
"""
import argparse, json, os, struct, sys, time
from multiprocessing import Pool
import numpy as np

REC = 3342336

def headers(src):
    wm = json.load(open(os.path.join(src, "consolidated.safetensors.index.json")))["weight_map"]
    H = {}
    for f in sorted(set(wm.values())):
        p = os.path.join(src, f)
        with open(p, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            h = json.loads(fh.read(n))
        h.pop("__metadata__", None)
        for k, v in h.items():
            H[k] = (p, 8 + n + v["data_offsets"][0], v["data_offsets"][1] - v["data_offsets"][0], v["dtype"], v["shape"])
    return H

def raw(H, name):
    p, off, n, dt, sh = H[name]
    with open(p, "rb") as f:
        f.seek(off)
        b = f.read(n)
    return np.frombuffer(b, np.uint8), dt, sh

def permute_codes(w, rows, cols):
    x = w.reshape(-1, 4).view(np.uint32).reshape(rows, cols // 8)
    y = np.zeros_like(x)
    # nibble i (column i) -> byte i%4, low half for i < 4, high half for i >= 4
    for i in range(8):
        y |= ((x >> np.uint32(4 * i)) & np.uint32(15)) << np.uint32(8 * (i % 4) + 4 * (i // 4))
    return y.reshape(rows // 16, 16, cols // 8).transpose(0, 2, 1)

def permute_scales(s, rows, cols):
    return s.reshape(rows // 16, 16, cols // 32).transpose(0, 2, 1)

_H = None
def _init(src):
    global _H
    _H = headers(src)

def do_layer(a):
    out, li, prefix = a
    # read the layer's experts in file order: they are contiguous enough for a SATA disk
    with open(out, "r+b") as f:
        for e in range(512):
            rec = []
            for w, r, c in (("w1", 4096, 768), ("w2", 768, 4096)):
                q = raw(_H, f"{prefix}.experts.{e}.{w}.weight")[0]
                s = raw(_H, f"{prefix}.experts.{e}.{w}.weight_scale")[0]
                rec.append(permute_codes(q, r, c).tobytes())
                rec.append(permute_scales(s, r, c).tobytes())
            b = b"".join(rec)
            assert len(b) == REC
            f.seek((li * 512 + e) * REC)
            f.write(b)
    return li

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("dst")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--dense-only", action="store_true")
    ap.add_argument("--experts-only", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.dst, exist_ok=True)
    H = headers(a.src)
    pat = json.load(open(os.path.join(a.src, "params.json")))["hybrid_layer_pattern"]
    blk, sub = -1, []
    for ch in pat:
        if ch in "M*": blk += 1
        sub.append(blk)
    moe_sub = [i for i, ch in enumerate(pat) if ch == "E"]
    lines, off = [], 0
    with open(os.path.join(a.dst, "dense.bin") if not a.experts_only else os.devnull, "wb") as f:
        for name in sorted(H):
            if a.experts_only: break
            if ".experts." in name or "qscale" in name or name.startswith(("vision_", "patch_merger", "pre_mm", "vision_language")):
                continue
            b, dt, sh = raw(H, name)
            new = name
            if name.startswith("layers."):
                _, i, rest = name.split(".", 2)
                new = f"b{sub[int(i)]}.{rest}"
            elif name.startswith("mtp_layers.0."):
                new = "b40." + name[len("mtp_layers.0."):]
            f.seek(off); f.write(b.tobytes())
            r, c = (sh[0], sh[1]) if len(sh) == 2 else (1, sh[0])
            lines.append(f"{new} {dt} {r} {c} {off} {len(b)}")
            off = (off + len(b) + 4095) & ~4095
        f.truncate(off)
    if not a.experts_only:
      with open(os.path.join(a.dst, "index.txt"), "w", newline="\n") as f:
        f.write(f"pattern {pat}\n" + "\n".join(lines) + "\n")
    if not a.experts_only: print(f"dense: {len(lines)} tensors, {off/2**30:.2f} GiB", flush=True)
    if a.dense_only: return
    if "--experts-only" in sys.argv: pass
    ex = os.path.join(a.dst, "experts.bin")
    with open(ex, "wb") as f: f.truncate(29 * 512 * REC)
    # a FFN sublayer's tensors are stored under its mixer's index
    jobs = [(ex, li, f"layers.{s - 1}") for li, s in enumerate(moe_sub)] + [(ex, 28, "mtp_layers.0")]
    t = time.time()
    with Pool(a.jobs, _init, (a.src,)) as p:
        for n, li in enumerate(p.imap_unordered(do_layer, jobs)):
            print(f"layer {li} done ({n+1}/29) {time.time()-t:.0f}s", flush=True)

if __name__ == "__main__":
    main()
