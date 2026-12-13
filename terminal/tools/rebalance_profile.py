"""rebalance_profile.py OUT.bin ALPHA m0 m1 ... m(L-1) - an expert-cache profile (STRP v1, L layers x E experts, the format of
make_profile.py) whose per-layer slot quotas follow the CPU misses measured per layer (STRATA_LAYER_MISS_STATS=1 prints them):
at every prefix length S of the ranking, layer l holds about S * m_l^ALPHA / sum(m^ALPHA) pairs (weighted round-robin), so
`--expert-cache auto` gives the layers that miss most more slots.  Within a layer the experts keep the id order (the adaptive
tier swaps in what a conversation routes; the static order only sets the start).  ALPHA 1 = quotas proportional to the misses,
0.5 = square root (gentler), 0 = the uniform profile the pack ships.

GTX 1080 Ti, Qwen4-35B-A3B UD-Q4_K_XL (2348 slots of 10240, misses 2.6-8.3 a layer-window): ALPHA 1 equalised the misses
(4.0-4.7 a layer) without changing their total and decoded 2.5-3 % faster (speed bench, 4 prompts x 2 passes, ABBA) because
the GPU waits for the CPU on the worst layer of every window.  Opt-in: the pack's own profile stays the default."""
import struct, sys
from pathlib import Path

N_LAYER, N_EXPERT = 40, 256
out, alpha = sys.argv[1], float(sys.argv[2])
m = [float(x) for x in sys.argv[3:]]
assert len(m) == N_LAYER, "need 40 per-layer miss rates"
w = [x ** alpha for x in m]
tot = sum(w)
ranked, nxt, credit = [], [0] * N_LAYER, [0.0] * N_LAYER
for _ in range(N_LAYER * N_EXPERT):
    for l in range(N_LAYER): credit[l] += w[l] / tot
    best = max((l for l in range(N_LAYER) if nxt[l] < N_EXPERT), key=lambda l: credit[l])
    credit[best] -= 1.0
    ranked.append((best, nxt[best]))
    nxt[best] += 1
table = [[-1] * N_EXPERT for _ in range(N_LAYER)]
for slot, (layer, e) in enumerate(ranked): table[layer][e] = slot
with open(out, "wb") as f:
    f.write(b"STRP" + struct.pack("<5I", 1, N_LAYER, N_EXPERT, len(ranked), len(ranked)))
    for layer, e in ranked: f.write(struct.pack("<HH", layer, e))
    for layer in range(N_LAYER): f.write(struct.pack("<%di" % N_EXPERT, *table[layer]))
S = 2348
q = [sum(1 for l, _ in ranked[:S] if l == li) for li in range(N_LAYER)]
print("%s: alpha %.2f, quotas in the first %d slots: min %d max %d :" % (Path(out).name, alpha, S, min(q), max(q)), " ".join(str(x) for x in q))
