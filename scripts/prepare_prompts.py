"""
Build data/prompts_multilingual.csv with 3 prompt modalities per language:
  - query_en
  - query_romanized_{hindi,telugu,kannada} (from data/romanized_queries.csv)
  - query_native_{hindi,telugu,kannada}    (translated to native script)

Supports incremental saving & resume by message_id.
Usage:
  python scripts/prepare_prompts.py --provider ollama --model qwen3.5:35b
"""

import argparse
import csv
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.llm_clients import get_client

LANGUAGES = {
    "hindi": "Hindi (Devanagari script)",
    "telugu": "Telugu (Telugu script)",
    "kannada": "Kannada (Kannada script)",
}


def translate_to_native(client, lang_label: str, query_en: str) -> str:
    system_prompt = (
        f"You are an expert translator. Translate the user's English query into natural, "
        f"conversational {lang_label}. Output ONLY the translated query in native script—"
        f"no explanations, no quotes, no romanization."
    )
    res = client.generate(system_prompt=system_prompt, user_prompt=query_en, temperature=0.0)
    return res["text"].strip()


def main():
    parser = argparse.ArgumentParser(description="Prepare multilingual prompt dataset.")
    parser.add_argument("--input", default="data/romanized_queries.csv")
    parser.add_argument("--output", default="data/prompts_multilingual.csv")
    parser.add_argument("--provider", default="ollama", help="ollama, openai, anthropic, gemini")
    parser.add_argument("--model", default=None, help="Optional model override")
    parser.add_argument("--limit", type=int, default=None, help="Optional row limit for testing")
    args = parser.parse_args()

    with open(args.input, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    if args.limit:
        rows = rows[: args.limit]

    existing = {}
    if os.path.exists(args.output):
        with open(args.output, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                existing[r["message_id"]] = r

    client = get_client(args.provider, model=args.model)
    fieldnames = [
        "message_id",
        "query_en",
        "query_romanized_hindi",
        "query_native_hindi",
        "query_romanized_telugu",
        "query_native_telugu",
        "query_romanized_kannada",
        "query_native_kannada",
    ]

    write_header = not os.path.exists(args.output)
    with open(args.output, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()

        for idx, row in enumerate(rows, 1):
            mid = row["message_id"]
            if mid in existing and all(existing[mid].get(f"query_native_{l}") for l in LANGUAGES):
                continue

            out_row = {
                "message_id": mid,
                "query_en": row["query_en"],
                "query_romanized_hindi": row["query_romanized_hindi"],
                "query_romanized_telugu": row["query_romanized_telugu"],
                "query_romanized_kannada": row["query_romanized_kannada"],
            }
            for lang, label in LANGUAGES.items():
                out_row[f"query_native_{lang}"] = translate_to_native(client, label, row["query_en"])

            writer.writerow(out_row)
            f.flush()
            print(f"[{idx}/{len(rows)}] Prepared {mid}")

    print(f"Done. Saved to {args.output}")


if __name__ == "__main__":
    main()
