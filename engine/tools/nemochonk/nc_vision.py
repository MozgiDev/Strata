"""nc_vision.py - NemoChonk-Nano's image encoder (Pixtral-style) on the CPU with torch, from the official safetensors.

Follows the reference implementation (the vLLM fork's pixtral.py, Mistral format): 14x14 patches through a linear
patch embedding, RMSNorm, 30 transformer blocks with 2D rotary positions and SwiGLU feed-forwards, then the pre-projector
RMSNorm, the 2x2 patch merger and the vision-language adapter (GELU).  One row of 3072 values per [IMG] token, in the
order mistral_common writes the tokens (row by row).  Weights stay bfloat16 (3.3 GB of RAM); the products run in
bfloat16 (AVX-512 BF16: ~2 TFLOPS on 6 cores), the norms, positions and residual stream in float32.

    python nc_vision.py HF_DIR image.png      encodes one picture and prints its shape and the time it took
"""
from __future__ import annotations

import json
import os
import struct
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F


def _read_tensors(hf_dir: str, prefixes: tuple[str, ...]) -> dict[str, torch.Tensor]:
    wm = json.load(open(os.path.join(hf_dir, "consolidated.safetensors.index.json")))["weight_map"]
    want = {k: f for k, f in wm.items() if k.startswith(prefixes)}
    out: dict[str, torch.Tensor] = {}
    for fname in sorted(set(want.values())):
        path = os.path.join(hf_dir, fname)
        with open(path, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            head = json.loads(fh.read(n))
            for k, info in head.items():
                if k == "__metadata__" or k not in want:
                    continue
                a, b = info["data_offsets"]
                fh.seek(8 + n + a)
                raw = fh.read(b - a)
                if info["dtype"] == "BF16":
                    t = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16)
                elif info["dtype"] == "F32":
                    t = torch.frombuffer(bytearray(raw), dtype=torch.float32)
                else:
                    raise ValueError(f"{k}: dtype {info['dtype']}")
                out[k] = t.reshape(info["shape"])
    return out


def _rms(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w.float()


class Vision:
    def __init__(self, hf_dir: str, threads: int = 6):
        torch.set_num_threads(threads)
        # NC_VISION_ATT=manual: bfloat16 attention products, 18 % faster but 18 % off after 30 blocks (cosine 0.983): off
        self.manual = os.environ.get("NC_VISION_ATT", "sdpa") == "manual"
        p = json.load(open(os.path.join(hf_dir, "params.json")))["vision_encoder"]
        self.hidden, self.heads, self.layers = p["hidden_size"], p["num_attention_heads"], p["num_hidden_layers"]
        self.patch, self.merge, self.theta = p["patch_size"], p["spatial_merge_size"], p["rope_theta"]
        self.side = p["image_size"] // self.patch
        self.hd = self.hidden // self.heads
        w = _read_tensors(hf_dir, ("vision_encoder.", "pre_mm_projector_norm.", "patch_merger.", "vision_language_adapter."))
        self.patch_w = w["vision_encoder.patch_conv.weight"].reshape(self.hidden, -1).contiguous()
        self.ln_pre = w["vision_encoder.ln_pre.weight"].float()
        self.blocks = []
        for i in range(self.layers):
            b = f"vision_encoder.transformer.layers.{i}."
            self.blocks.append({
                "an": w[b + "attention_norm.weight"].float(), "fn": w[b + "ffn_norm.weight"].float(),
                "qkv": torch.cat([w[b + "attention.wq.weight"], w[b + "attention.wk.weight"], w[b + "attention.wv.weight"]], 0).contiguous(),
                "wo": w[b + "attention.wo.weight"],
                "w13": torch.cat([w[b + "feed_forward.w1.weight"], w[b + "feed_forward.w3.weight"]], 0).contiguous(),
                "w2": w[b + "feed_forward.w2.weight"],
            })
        self.pre_norm = w["pre_mm_projector_norm.weight"].float()
        self.merge_w = w["patch_merger.merging_layer.weight"]
        self.w_in, self.w_out = w["vision_language_adapter.w_in.weight"], w["vision_language_adapter.w_out.weight"]
        # 2D rotary positions: half of the frequency pairs follow the row, half the column
        freqs = 1.0 / (self.theta ** (torch.arange(0, self.hd, 2).float() / self.hd))
        h = torch.arange(self.side).float()
        fh = torch.outer(h, freqs[::2])
        fw = torch.outer(h, freqs[1::2])
        f2 = torch.cat([fh[:, None, :].repeat(1, self.side, 1), fw[None, :, :].repeat(self.side, 1, 1)], -1)
        self.freqs = torch.polar(torch.ones_like(f2), f2)   # [side][side][hd / 2] complex

    @torch.inference_mode()
    def encode(self, img: np.ndarray) -> np.ndarray:
        """img: [3][H][W] float32 as mistral_common prepares it (H, W multiples of 28).  Returns [tokens][3072] float32."""
        c, H, W = img.shape
        gh, gw = H // self.patch, W // self.patch
        x = torch.from_numpy(np.ascontiguousarray(img)).reshape(c, gh, self.patch, gw, self.patch)
        x = x.permute(1, 3, 0, 2, 4).reshape(gh * gw, c * self.patch * self.patch).to(torch.bfloat16)
        x = _rms(x @ self.patch_w.t(), self.ln_pre)                                  # [N][hidden] float32
        n = x.shape[0]
        rows = torch.arange(gh).repeat_interleave(gw)
        cols = torch.arange(gw).repeat(gh)
        fr = self.freqs[rows, cols][:, None, :]                                       # [N][1][hd / 2]

        def rope(t: torch.Tensor) -> torch.Tensor:
            tc = torch.view_as_complex(t.float().reshape(n, self.heads, self.hd // 2, 2))
            return torch.view_as_real(tc * fr).reshape(n, self.heads, self.hd)

        for b in self.blocks:
            hb = _rms(x, b["an"]).to(torch.bfloat16)
            qkv = (hb @ b["qkv"].t()).float()
            q, k, v = qkv.split(self.hidden, -1)
            # the attention in float32: torch's CPU attention runs faster there than in bfloat16
            q = rope(q.reshape(n, self.heads, self.hd)).transpose(0, 1)[None]
            k = rope(k.reshape(n, self.heads, self.hd)).transpose(0, 1)[None]
            v = v.reshape(n, self.heads, self.hd).transpose(0, 1)[None]
            if self.manual:
                # per head: scores and weighted sums as bfloat16 products (~2 TFLOPS), the softmax in float32
                qb, kb, vb = (q[0] * self.hd ** -0.5).to(torch.bfloat16), k[0].to(torch.bfloat16), v[0].to(torch.bfloat16)
                a = torch.empty(self.heads, n, self.hd, dtype=torch.bfloat16)
                for h in range(self.heads):
                    a[h] = torch.softmax((qb[h] @ kb[h].t()).float(), -1).to(torch.bfloat16) @ vb[h]
                a = a.transpose(0, 1).reshape(n, self.hidden)
            else:
                a = F.scaled_dot_product_attention(q, k, v)[0].transpose(0, 1).reshape(n, self.hidden).to(torch.bfloat16)
            x = x + (a @ b["wo"].t()).float()
            hb = _rms(x, b["fn"]).to(torch.bfloat16)
            g, u = (hb @ b["w13"].t()).split(b["w2"].shape[1], -1)
            x = x + ((F.silu(g.float()) * u.float()).to(torch.bfloat16) @ b["w2"].t()).float()
        x = _rms(x, self.pre_norm)
        # 2x2 patch merger: each block of 4 patches, channel-major (as F.unfold), row by row over the merged grid
        m = self.merge
        idx = torch.arange(n).reshape(gh // m, m, gw // m, m).permute(0, 2, 1, 3).reshape(-1, m * m)
        mx = x[idx].transpose(1, 2).reshape(idx.shape[0], -1).to(torch.bfloat16)
        y = (mx @ self.merge_w.t()).to(torch.bfloat16)
        y = F.gelu((y @ self.w_in.t()).float()).to(torch.bfloat16)
        return (y @ self.w_out.t()).float().numpy()


if __name__ == "__main__":
    from PIL import Image
    from mistral_common.protocol.instruct.messages import ImageChunk, TextChunk, UserMessage
    from mistral_common.protocol.instruct.request import ChatCompletionRequest
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
    hf, path = sys.argv[1], sys.argv[2]
    tok = MistralTokenizer.from_file(os.path.join(hf, "tekken.json"))
    r = tok.encode_chat_completion(ChatCompletionRequest(messages=[UserMessage(content=[TextChunk(text="?"), ImageChunk(image=Image.open(path))])]))
    t0 = time.time(); v = Vision(hf); t1 = time.time()
    e = v.encode(r.images[0]); t2 = time.time()
    print(f"image {r.images[0].shape}, [IMG] tokens {r.tokens.count(10)}, rows {e.shape}, load {t1 - t0:.1f} s, encode {t2 - t1:.1f} s, "
          f"mean {e.mean():.4f} std {e.std():.4f}")
