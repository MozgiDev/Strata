#!/usr/bin/env python3
"""Generate a priority token-ID map for NC_DRAFT_MAP (zero-VRAM head permutation).

Packs special tokens, top Latin/ASCII/code tokens, and French-accented/contraction/suffix
tokens into head[0..N) so the shared MTP draft_head covers ~97-99% of French + Code + English
in 80K rows (3.2x faster than 262K, 0 extra VRAM, 0 KL loss).
"""
import argparse, struct
from mistral_common.tokens.tokenizers.tekken import Tekkenizer

FR_ACCENTS = set("àâäéèêëîïôöùûüÿçœæÀÂÄÉÈÊËÎÏÔÖÙÛÜŸÇŒÆ«»€")
ALLOWED_EXTRA = FR_ACCENTS | set("’‘“”–—…°²³µ§±×÷·•")
FR_SUFFIXES = (
    "tion", "ment", "ique", "able", "ible", "eur", "euse", "oir", "oire", "aire",
    "ance", "ence", "iste", "isme", "eux", "aux", "eaux", "er", "ir", "re",
    "ant", "ent", "ait", "ais", "aient", "ons", "ez", "ont", "es", "ée", "és", "ées",
)

def is_latin(s: str) -> bool:
    return all(ord(ch) < 128 or ch in ALLOWED_EXTRA for ch in s)

def is_french_priority(s: str) -> bool:
    if any(ch in FR_ACCENTS for ch in s):
        return True
    sl = s.lower()
    if "'" in sl or "’" in sl:
        return True
    return len(sl) >= 5 and sl.endswith(FR_SUFFIXES)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True, help="Path to tekken.json")
    ap.add_argument("--out", required=True, help="Output binary int32 map path")
    ap.add_argument("--size", type=int, default=81920, help="Number of priority tokens (multiple of 8192)")
    args = ap.parse_args()
    assert args.size >= 8192 and args.size % 8192 == 0, "--size must be a multiple of 8192"

    tk = Tekkenizer.from_file(args.tokenizer)
    tier0, tier1, tier2, tier3 = [], [], [], []
    for i in range(tk.n_words):
        if i < 1000:
            tier0.append(i)
            continue
        try:
            s = tk.decode([i])
        except Exception:
            continue
        if not s or not is_latin(s):
            continue
        if i < 49152:
            tier1.append(i)
        elif is_french_priority(s):
            tier2.append(i)
        else:
            tier3.append(i)

    ids = sorted((tier0 + tier1 + tier2 + tier3)[:args.size])
    with open(args.out, "wb") as f:
        f.write(struct.pack(f"<{len(ids)}i", *ids))
    print(f"Wrote {len(ids)} priority tokens to {args.out}")

if __name__ == "__main__":
    main()
