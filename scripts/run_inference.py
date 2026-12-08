"""
Run LLM inference across English, Native-Script, and Romanized prompt modalities.
Saves raw responses, token counts, latency_ms, and finish_reason incrementally.

Usage:
  python scripts/run_inference.py --provider ollama --languages hindi telugu kannada
  python scripts/run_inference.py --provider openai --model gpt-4o --limit 10
"""

import argparse
import csv
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.llm_clients import get_client

SYSTEM_PROMPTS = {
    "english": "You are a helpful assistant. Answer the user's query clearly and thoroughly in English.",
    "native": (
        "You are a helpful assistant. Answer the user's query clearly and thoroughly "
        "in {lang_name} using native script only."
    ),
    "romanized": (
        "You are a helpful assistant. Answer the user's query clearly and thoroughly "
        "in conversational {lang_name} written in romanized Latin script (a-z) only. "
        "Do not use native script characters."
    ),
}

LANG_NAMES = {
    "hindi": "Hindi",
    "telugu": "Telugu",
    "kannada": "Kannada",
}

FIELDNAMES = [
    "message_id",
    "provider",
    "model",
    "language",
    "modality",
    "prompt_text",
    "response_text",
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "latency_ms",
    "finish_reason",
]


def load_done_ids(out_path: str) -> set:
    if not os.path.exists(out_path):
        return set()
    with open(out_path, newline="", encoding="utf-8") as f:
        return {r["message_id"] for r in csv.DictReader(f)}


def run_modality(client, rows, out_path: str, language: str, modality: str, prompt_col: str):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    done_ids = load_done_ids(out_path)
    write_header = not os.path.exists(out_path)

    if modality == "english":
        sys_prompt = SYSTEM_PROMPTS["english"]
    else:
        sys_prompt = SYSTEM_PROMPTS[modality].format(lang_name=LANG_NAMES[language])

    with open(out_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if write_header:
            writer.writeheader()

        for idx, row in enumerate(rows, 1):
            mid = row["message_id"]
            if mid in done_ids:
                continue

            prompt_text = row.get(prompt_col, "").strip()
            if not prompt_text:
                continue

            try:
                res = client.generate(system_prompt=sys_prompt, user_prompt=prompt_text)
                writer.writerow({
                    "message_id": mid,
                    "provider": client.provider,
                    "model": res["model"],
                    "language": language,
                    "modality": modality,
                    "prompt_text": prompt_text,
                    "response_text": res["text"],
                    "input_tokens": res["input_tokens"],
                    "output_tokens": res["output_tokens"],
                    "total_tokens": res["total_tokens"],
                    "latency_ms": res["latency_ms"],
                    "finish_reason": res["finish_reason"],
                })
                f.flush()
                print(f"[{language}/{modality}] {idx}/{len(rows)} {mid} ({res['output_tokens']} tok, {res['latency_ms']} ms)")
            except Exception as e:
                print(f"[ERROR] {language}/{modality} {mid}: {e}")


def main():
    parser = argparse.ArgumentParser(description="Run multi-modality LLM inference.")
    parser.add_argument("--input", default="data/prompts_multilingual.csv")
    parser.add_argument("--out-dir", default="output/raw")
    parser.add_argument("--provider", required=True, help="ollama, openai, anthropic, gemini")
    parser.add_argument("--model", default=None)
    parser.add_argument("--languages", nargs="+", default=["hindi", "telugu", "kannada"])
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    with open(args.input, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if args.limit:
        rows = rows[: args.limit]

    client = get_client(args.provider, model=args.model)

    # 1. English baseline (once per model)
    en_path = os.path.join(args.out_dir, f"{client.provider}_english.csv")
    run_modality(client, rows, en_path, language="english", modality="english", prompt_col="query_en")

    # 2. Native-script and Romanized per language
    for lang in args.languages:
        nat_path = os.path.join(args.out_dir, f"{client.provider}_{lang}_native.csv")
        run_modality(client, rows, nat_path, language=lang, modality="native", prompt_col=f"query_native_{lang}")

        rom_path = os.path.join(args.out_dir, f"{client.provider}_{lang}_romanized.csv")
        run_modality(client, rows, rom_path, language=lang, modality="romanized", prompt_col=f"query_romanized_{lang}")

    print("Inference complete.")


if __name__ == "__main__":
    main()
