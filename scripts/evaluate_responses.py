"""
Evaluate raw model outputs across English, Native-Script, and Romanized modalities.
Computes script compliance, English-copy overlap, repetition loops, and BGE-M3
cosine similarity against the model's own English baseline response.

Usage:
  python scripts/evaluate_responses.py --provider ollama
  python scripts/evaluate_responses.py --provider ollama --skip-bge
"""

import argparse
import glob
import os
import re
import sys
import unicodedata
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.llm_service import EmbeddingClient


def latin_vs_non_latin(text: str) -> dict:
    latin = 0
    non_latin = 0
    for ch in str(text):
        if not ch.isalpha():
            continue
        try:
            if "LATIN" in unicodedata.name(ch):
                latin += 1
            else:
                non_latin += 1
        except ValueError:
            non_latin += 1
    total = latin + non_latin
    return {
        "latin_chars": latin,
        "non_latin_chars": non_latin,
        "latin_ratio": round(latin / total, 4) if total else 0.0,
        "non_latin_ratio": round(non_latin / total, 4) if total else 0.0,
    }


def word_overlap_ratio(text1: str, text2: str) -> float:
    w1 = set(str(text1).lower().split())
    w2 = set(str(text2).lower().split())
    if not w1 and not w2:
        return 0.0
    return round(len(w1 & w2) / len(w1 | w2), 4)


def has_repetition_loop(text: str, min_repeats: int = 20) -> bool:
    tokens = str(text).lower().split()
    if len(tokens) < min_repeats:
        return False
    run = 1
    for i in range(1, len(tokens)):
        if tokens[i] == tokens[i - 1]:
            run += 1
            if run >= min_repeats:
                return True
        else:
            run = 1
    return False


def is_row_valid(row: pd.Series) -> bool:
    resp = str(row.get("response_text", "")).strip()
    if not resp:
        return False
    if row.get("is_repetition_loop", False):
        return False
    modality = row.get("modality", "")
    if modality == "romanized":
        if row.get("non_latin_chars", 0) > 0:
            return False
        if row.get("english_word_overlap", 0.0) >= 0.90:
            return False
    elif modality == "native":
        if row.get("non_latin_chars", 0) == 0:
            return False
    return True


def main():
    parser = argparse.ArgumentParser(description="Evaluate multi-modality responses.")
    parser.add_argument("--raw-dir", default="output/raw")
    parser.add_argument("--out-dir", default="output/scored")
    parser.add_argument("--provider", required=True, help="ollama, openai, anthropic, gemini")
    parser.add_argument("--skip-bge", action="store_true", help="Skip BGE-M3 embedding similarity")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    en_path = os.path.join(args.raw_dir, f"{args.provider}_english.csv")
    if not os.path.exists(en_path):
        raise FileNotFoundError(f"English baseline not found: {en_path}")

    en_df = pd.read_csv(en_path)
    en_map = dict(zip(en_df["message_id"], en_df["response_text"].fillna("")))

    embedder = None if args.skip_bge else EmbeddingClient()
    pattern = os.path.join(args.raw_dir, f"{args.provider}_*.csv")
    files = sorted(glob.glob(pattern))

    for fpath in files:
        df = pd.read_csv(fpath)
        if df.empty:
            continue

        script_stats = pd.json_normalize(df["response_text"].fillna("").apply(latin_vs_non_latin))
        df = pd.concat([df, script_stats], axis=1)

        df["english_word_overlap"] = df.apply(
            lambda r: word_overlap_ratio(r["response_text"], en_map.get(r["message_id"], "")),
            axis=1,
        )
        df["is_repetition_loop"] = df["response_text"].fillna("").apply(has_repetition_loop)

        if embedder is not None:
            bge_scores = []
            for _, r in df.iterrows():
                en_resp = en_map.get(r["message_id"], "")
                resp = str(r.get("response_text", ""))
                if not en_resp or not resp.strip():
                    bge_scores.append(0.0)
                elif r.get("modality") == "english":
                    bge_scores.append(1.0)
                else:
                    try:
                        bge_scores.append(round(embedder.cosine_similarity(en_resp, resp), 4))
                    except Exception:
                        bge_scores.append(None)
            df["bge_cosine_vs_english"] = bge_scores
        else:
            df["bge_cosine_vs_english"] = None

        df["is_valid"] = df.apply(is_row_valid, axis=1)
        if embedder is not None:
            df["bge_failure_aware"] = df.apply(
                lambda r: r["bge_cosine_vs_english"] if r["is_valid"] else 0.0, axis=1
            )

        out_path = os.path.join(args.out_dir, f"{Path(fpath).stem}_scored.csv")
        df.to_csv(out_path, index=False)
        print(f"Saved {out_path} ({len(df)} rows, valid={df['is_valid'].sum()}/{len(df)})")


if __name__ == "__main__":
    main()
