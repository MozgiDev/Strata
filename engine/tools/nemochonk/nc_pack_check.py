"""nc_pack_check.py HF PACK: decodes 6 experts from the pack and from the safetensors; they must be identical."""
import sys, os, json, random, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from nc_pack import headers, raw, REC
src, dst = sys.argv[1:3]
H = headers(src)
pat = json.load(open(os.path.join(src, "params.json")))["hybrid_layer_pattern"]
pre = [f"layers.{i - 1}" for i, ch in enumerate(pat) if ch == "E"] + ["mtp_layers.0"]
f = open(os.path.join(dst, "experts.bin"), "rb"); random.seed(7); bad = 0
for li, e in [(0, 0), (27, 511), (28, 5)] + [(random.randrange(29), random.randrange(512)) for _ in range(3)]:
    f.seek((li * 512 + e) * REC); b = np.frombuffer(f.read(REC), np.uint8); o = 0
    for w, r, c in (("w1", 4096, 768), ("w2", 768, 4096)):
        q = raw(H, f"{pre[li]}.experts.{e}.{w}.weight")[0].reshape(r, c // 2)
        s = raw(H, f"{pre[li]}.experts.{e}.{w}.weight_scale")[0].reshape(r, c // 32)
        codes = np.empty((r, c), np.uint8); codes[:, 0::2] = q & 15; codes[:, 1::2] = q >> 4
        pk = b[o:o + r * c // 2].reshape(r // 16, c // 8, 16, 4); o += r * c // 2
        mine = np.empty((r // 16, 16, c // 8, 8), np.uint8)
        x = pk.transpose(0, 2, 1, 3)
        mine[..., :4] = x & 15; mine[..., 4:] = x >> 4
        ok1 = np.array_equal(mine.reshape(r, c), codes)
        ps = b[o:o + r * c // 32].reshape(r // 16, c // 32, 16).transpose(0, 2, 1).reshape(r, c // 32); o += r * c // 32
        ok2 = np.array_equal(ps, s)
        bad += not (ok1 and ok2)
        print(li, e, w, "codes", ok1, "scales", ok2, "nonzero", int((q != 0).sum()))
print("PACK OK" if not bad else "PACK BAD")
