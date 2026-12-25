#!/usr/bin/env python3
"""Generate a priority token-ID map for NC_DRAFT_MAP (zero-VRAM head permutation).

Packs special tokens, top Latin/ASCII/code tokens, and French-accented/contraction/suffix/common
tokens into head[0..N) so the shared MTP draft_head covers ~97.5-99.4% of French + Code + English
in 72K rows (3.55x faster than 262K, 0 extra VRAM, 0 KL loss).
"""
import argparse, struct
from mistral_common.tokens.tokenizers.tekken import Tekkenizer

FR_ACCENTS = set("àâäéèêëîïôöùûüÿçœæÀÂÄÉÈÊËÎÏÔÖÙÛÜŸÇŒÆ«»€")
ALLOWED_EXTRA = FR_ACCENTS | set("’‘“”–—…°²³µ§±×÷·•")
FR_SUFFIXES = (
    "tion", "sion", "ment", "ique", "able", "ible", "eur", "euse", "oir", "oire", "aire",
    "ance", "ence", "iste", "isme", "eux", "aux", "eaux", "er", "ir", "re", "ant", "ent",
    "ait", "ais", "aient", "ons", "ez", "ont", "es", "ée", "és", "ées", "age", "ure", "ise",
    "ité", "ive", "if", "el", "elle", "els", "elles", "al", "ale", "ales", "ier", "ière",
    "ien", "ienne", "ois", "oise", "ain", "aine", "ard", "arde", "et", "ette", "ot", "otte",
    "eau", "euil", "ouille", "ail", "aille", "eil", "eille", "on", "onne", "in", "ine",
)
FR_COMMON = {
    "bonjour", "bonsoir", "salut", "merci", "pardon", "oui", "non", "peut", "peux", "dois", "doit",
    "faut", "fait", "faire", "dit", "dire", "voir", "voit", "sait", "savoir", "veut", "vouloir",
    "pour", "avec", "sans", "dans", "sous", "vers", "chez", "entre", "avant", "apres", "depuis",
    "pendant", "contre", "malgre", "selon", "donc", "mais", "pourtant", "cependant", "toutefois",
    "aussi", "encore", "toujours", "jamais", "souvent", "parfois", "beaucoup", "peu", "trop",
    "tres", "plus", "moins", "mieux", "bien", "mal", "tout", "tous", "toute", "toutes", "autre",
    "autres", "meme", "memes", "chaque", "quel", "quelle", "quels", "quelles", "quoi", "quand",
    "comment", "pourquoi", "combien", "ici", "loin", "pres", "haut", "bas", "grand", "petit",
    "bon", "bonne", "mauvais", "nouveau", "nouvelle", "vieux", "vieille", "jeune", "long", "longue",
    "longues", "court", "courte", "rapide", "lent", "simple", "propre", "clair", "vrai", "faux",
    "seul", "seule", "plein", "vide", "libre", "pret", "fort", "faible", "cher", "dure", "doux",
    "serveur", "moteur", "carte", "temps", "travail", "exemple", "valeur", "niveau", "seuil",
    "compteur", "moyenne", "moyennes", "somme", "liste", "table", "fichier", "dossier", "ligne",
    "texte", "mot", "mots", "phrase", "question", "reponse", "solution", "probleme", "erreur",
    "bug", "test", "tests", "code", "projet", "outil", "outils", "mode", "profil", "vitesse",
    "cache", "memoire", "disque", "reseau", "port", "cle", "cles", "lien", "page", "site",
    "jour", "jours", "heure", "heures", "nuit", "matin", "soir", "semaine", "mois", "annee",
    "monde", "pays", "ville", "rue", "maison", "amis", "equipe", "client", "clients", "compte",
    "choix", "suite", "fin", "debut", "point", "points", "cas", "part", "fois", "fond", "bout",
}

def is_latin(s: str) -> bool:
    return all(ord(ch) < 128 or ch in ALLOWED_EXTRA for ch in s)

def is_french_priority(s: str) -> bool:
    if any(ch in FR_ACCENTS for ch in s):
        return True
    sl = s.strip().lower()
    if "'" in sl or "’" in sl:
        return True
    if sl in FR_COMMON:
        return True
    return len(sl) >= 5 and sl.endswith(FR_SUFFIXES)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True, help="Path to tekken.json")
    ap.add_argument("--out", required=True, help="Output binary int32 map path")
    ap.add_argument("--size", type=int, default=73728, help="Number of priority tokens (multiple of 8192)")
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
