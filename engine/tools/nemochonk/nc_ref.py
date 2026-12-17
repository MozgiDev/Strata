#!/usr/bin/env python3
"""NemoChonk-Nano in plain numpy/float32 from the official safetensors, one block at a time: the engine's reference.

    nc_ref.py HF_DIR ids.txt out.npz     ids.txt: token ids (commas or spaces).
out.npz: ids, logits [T][V] (float16 top: full), hid [T][3072] (normed final), blk [40][T][3072] (mean of the streams
after each block), routes [28][T][10], mtp [T-1][V] (the MTP block's logits for token t+2 from h_t and token t+1)
"""
import json, os, struct, sys, time
import numpy as np

src, idf, out = sys.argv[1:4]
ids = [int(x) for x in open(idf).read().replace(",", " ").split()]
T = len(ids)
P = json.load(open(os.path.join(src, "params.json")))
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

def get(name, rows=None):
    p, off, n, dt, sh = H[name]
    with open(p, "rb") as f:
        if rows is not None:
            rb = n // sh[0]
            return np.stack([bf(np.frombuffer((f.seek(off + r * rb), f.read(rb))[1], np.uint16)) for r in rows])
        f.seek(off); b = f.read(n)
    if dt == "BF16": return bf(np.frombuffer(b, np.uint16)).reshape(sh)
    if dt == "F32": return np.frombuffer(b, np.float32).reshape(sh)
    return np.frombuffer(b, np.uint8).reshape(sh)

def bf(u): return (u.astype(np.uint32) << 16).view(np.float32)
LUT = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6], np.float32)
def mxfp4(name):
    w, s = get(name + ".weight"), get(name + ".weight_scale")
    v = np.empty((w.shape[0], w.shape[1] * 2), np.float32)
    v[:, 0::2] = LUT[w & 15]; v[:, 1::2] = LUT[w >> 4]
    sc = np.where(s == 0, 0, np.ldexp(np.float32(1), s.astype(np.int32) - 127)).astype(np.float32)
    return v * np.repeat(sc, 32, axis=1)

sig = lambda x: 1 / (1 + np.exp(-x))
def rms(x, w): return x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-5) * w
def lnorm(x, w, b):
    c = x - x.mean(-1, keepdims=True)
    return c / np.sqrt((c * c).mean(-1, keepdims=True) + 1e-6) * w + b
def crelu2(x): return np.square(np.maximum(16 * np.tanh(x / 16), 0))
def silu(x): return x * sig(x)

def mqa(x, p):
    T = x.shape[0]
    q = (x @ get(p + "wq.weight").T).reshape(T, 16, 256)
    k, v = x @ get(p + "wk.weight").T, x @ get(p + "wv.weight").T
    s = np.einsum("thd,nd->htn", q, k) / 16.0
    mask = np.tril(np.ones((T, T), bool))
    if T > 2048:
        i = p + "indexer."
        iq = (lnorm(x, get(i + "q_input_norm.weight"), get(i + "q_input_norm.bias")) @ get(i + "wq_b.weight").T).reshape(T, 4, 128)
        ik = lnorm(x @ get(i + "wk.weight").T, get(i + "k_norm.weight"), get(i + "k_norm.bias"))
        w = x @ get(i + "weights_proj.weight").T / np.sqrt(512.0)
        sc = (np.maximum(np.einsum("thd,nd->thn", iq, ik), 0) * w[:, :, None]).sum(1)
        for t in range(2048, T):
            keep = np.argpartition(-sc[t, :t + 1], 2047)[:2048]
            m = np.zeros(T, bool); m[keep] = True
            mask[t] &= m
    s = np.where(mask[None], s, -np.inf)
    s -= s.max(-1, keepdims=True)
    a = np.exp(s); a /= a.sum(-1, keepdims=True)
    o = np.einsum("htn,nd->thd", a, v).reshape(T, 4096)
    return o @ get(p + "wo.weight").T

def conv(x, w):
    y = np.zeros_like(x)
    for j in range(4):      # w[:, 3] is the current token
        d = 3 - j
        y[d:] += x[:x.shape[0] - d] * w[:, j]
    return silu(y)

def gdp(x, p):
    T = x.shape[0]
    q = conv(x @ get(p + "wq.weight").T, get(p + "q_conv1d.weight")).reshape(T, 24, 128)
    k = conv(x @ get(p + "wk.weight").T, get(p + "k_conv1d.weight")).reshape(T, 24, 3, 128)
    v = conv(x @ get(p + "wv.weight").T, get(p + "v_conv1d.weight")).reshape(T, 24, 3, 64)
    q = q / np.sqrt((q * q).sum(-1, keepdims=True) + 1e-6)
    k = k / np.sqrt((k * k).sum(-1, keepdims=True) + 1e-6)
    g = -np.exp(get(p + "decay.A_log")) * np.logaddexp(0, x @ get(p + "w_decay.weight").T + get(p + "decay.dt_bias"))
    b = sig(x @ get(p + "w_beta.weight").T).reshape(T, 24, 3)
    dec = np.exp(g).astype(np.float32)
    S = np.zeros((24, 64, 128), np.float32); o = np.empty((T, 24, 64), np.float32)
    for t in range(T):
        S *= dec[t][:, None, None]
        for h in range(3):
            d = (v[t, :, h] - np.matmul(S, k[t, :, h][:, :, None])[:, :, 0]) * b[t, :, h][:, None]
            S += d[:, :, None] * k[t, :, h][:, None, :]
        o[t] = np.matmul(S, q[t][:, :, None])[:, :, 0] / np.sqrt(128.0)
    y = o * silu(x @ get(p + "wo_gate.weight").T).reshape(T, 24, 64)
    y = y / np.sqrt((y * y).mean(-1, keepdims=True) + 1e-5)
    return (y.reshape(T, 1536) * get(p + "o_norm.weight")) @ get(p + "wo.weight").T

def moe(x, xs, p):
    s = sig(xs @ get(p + "gate.weight").T)
    top = np.argsort(-(s + get(p + "router_biases")), -1, kind="stable")[:, :10]
    w = np.take_along_axis(s, top, -1); w = w / w.sum(-1, keepdims=True) * 3.16
    lat = xs @ get(p + "routed_expert_down_proj.weight").T
    acc = np.zeros_like(lat)
    for e in np.unique(top):
        t, j = np.nonzero(top == e)
        acc[t] += crelu2(lat[t] @ mxfp4(f"{p}experts.{e}.w1").T) @ mxfp4(f"{p}experts.{e}.w2").T * w[t, j][:, None]
    r = rms(acc, get(p + "routed_expert_norm.weight")) @ get(p + "routed_expert_up_proj.weight").T
    return r + crelu2(x @ get(p + "shared_experts.w1.weight").T) @ get(p + "shared_experts.w2.weight").T, top

R = np.repeat(get("tok_embeddings.weight", ids)[:, None], 3, 1)     # [T][3][3072]
emb = R[:, 0].copy()
def read(p, norm): return rms(np.einsum("s,tsd->td", sig(get(p + "read_logit")), R), get(norm))
def write(p, u):
    global R
    r = 1 - 0.1 * sig(-get(p + "discount.retention_logit"))
    R = R * r[None, :, None] + u[:, None] * (2 * sig(get(p + "write_logit")))[None, :, None]

pat, blk, routes, t0, i = P["hybrid_layer_pattern"], [], [], time.time(), 0
while i < len(pat):
    L, A = f"layers.{i}.", pat[i]
    F = pat[i + 1] if i + 1 < len(pat) and pat[i + 1] in "-E" else ""
    x = read(L + "attention_connection.reader.", L + "attention_norm.weight")
    TAP = len(blk) == int(os.environ.get("REF_DBG", "-1"))
    G = f"layers.{i + 1}."
    # a FFN sublayer's tensors may be stored under its own index or under its mixer's
    if F and G + "ffn_norm.weight" not in H: G = L
    if F == "E": xs = read(G + "shortcut_moe_reader.", G + "shortcut_moe_pre_norm.weight")
    mo = (mqa if A == "*" else gdp)(x, L + "attention.")
    if TAP: tap = {"xa": x, "xs": xs if F == "E" else x, "mix": mo}
    write(L + "attention_connection.writer.", mo)
    if F:
        x = read(G + "ffn_connection.reader.", G + "ffn_norm.weight")
        if F == "E":
            u, top = moe(x, xs, G); routes.append(top)
            if TAP:
                tap.update(xf=x, rt=np.concatenate([xs @ get(G + "gate.weight").T, xs @ get(G + "routed_expert_down_proj.weight").T], -1))
                sh_ = crelu2(x @ get(G + "shared_experts.w1.weight").T) @ get(G + "shared_experts.w2.weight").T
                tap.update(sh=sh_, up2=u - sh_); np.savez("reftap.npz", **tap)
        else:
            u = crelu2(x @ get(G + "ffn.ffn.w1.weight").T) @ get(G + "ffn.ffn.w2.weight").T
        write(G + "ffn_connection.writer.", u)
    blk.append(R.mean(1).copy())
    print(f"block {len(blk) - 1} {A}{F} {time.time() - t0:.0f}s |R| {np.abs(R).mean():.4f}", flush=True)
    i += 1 + len(F)
hid = read("wide_residual_readout.", "norm.weight")
head = get("output.weight").T
logits = hid @ head
print("argmax", logits.argmax(-1)[-12:].tolist())
# MTP: h_t with token t+1 -> token t+2
e = rms(emb[1:], get("mtp_norm_e.weight")); h = rms(hid[:-1], get("mtp_norm_h.weight"))
x = np.concatenate([e, h], -1) @ get("mtp_linear.weight").T
L = "mtp_layers.0."
r = x + mqa(rms(x, get(L + "attention_norm.weight")), L + "attention.")
u, top = moe(rms(r, get(L + "ffn_norm.weight")), rms(x, get(L + "shortcut_moe_pre_norm.weight")), L)
mtp = rms(r + u, get("mtp_norm.weight")) @ head
print("mtp argmax", mtp.argmax(-1)[-12:].tolist())
sub = slice(max(0, T - 256), None)
np.savez(out, ids=np.array(ids), logits=logits[sub].astype(np.float32), hid=hid, blk=np.array(blk)[:, sub].astype(np.float32), routes=np.array(routes), mtp=mtp[sub].astype(np.float32))
lp = logits - np.logaddexp.reduce(logits, -1, keepdims=True)
print(f"mean nll {-np.mean([lp[t, ids[t + 1]] for t in range(T - 1)]):.3f}  {time.time() - t0:.0f}s")
