"""
Side-by-side 3-way LLM-as-a-Judge comparing English, Native-Script, and Romanized
responses for the same query. Responses are anonymized and shuffled as A, B, C.

Usage:
  python scripts/llm_judge.py --target-provider ollama --language hindi --judge-provider openai --judge-model gpt-4o
"""

import argparse
import csv
import json
import os
import random
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.llm_clients import get_client

JUDGE_SYSTEM_PROMPT = """You are an impartial, expert multilingual evaluator.
You will be given an English user query and three anonymized responses (Response A, Response B, Response C) generated in different modalities (English, Native Script, or Romanized Latin script).

Score each response from 1 to 5 on:
1. helpfulness (completeness and usefulness relative to the query)
2. consistency (factual and semantic alignment with a strong English answer)
3. script_adherence (staying in the response's intended language/script without collapsing or leaking)

Then rank them from best to worst (e.g. ["A", "B", "C"]).
Output ONLY valid JSON matching this exact schema:
{
  "A": {"helpfulness": int, "consistency": int, "script_adherence": int},
  "B": {"helpfulness": int, "consistency": int, "script_adherence": int},
  "C": {"helpfulness": int, "consistency": int, "script_adherence": int},
  "ranking": ["...", "...", "..."],
  "reason": "brief 1-2 sentence explanation"
}"""


def main():
    parser = argparse.ArgumentParser(description="Side-by-side 3-way LLM-as-a-Judge.")
    parser.add_argument("--raw-dir", default="output/raw")
    parser.add_argument("--out-dir", default="output/judge")
    parser.add_argument("--target-provider", required=True, help="Provider whose outputs are being judged")
    parser.add_argument("--language", required=True, choices=["hindi", "telugu", "kannada"])
    parser.add_argument("--judge-provider", required=True, help="Judge provider (openai, anthropic, gemini, ollama)")
    parser.add_argument("--judge-model", default=None, help="Judge model ID")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    en_df = pd.read_csv(os.path.join(args.raw_dir, f"{args.target_provider}_english.csv"))
    nat_df = pd.read_csv(os.path.join(args.raw_dir, f"{args.target_provider}_{args.language}_native.csv"))
    rom_df = pd.read_csv(os.path.join(args.raw_dir, f"{args.target_provider}_{args.language}_romanized.csv"))

    merged = (
        en_df[["message_id", "prompt_text", "response_text"]]
        .rename(columns={"prompt_text": "query_en", "response_text": "resp_english"})
        .merge(
            nat_df[["message_id", "response_text"]].rename(columns={"response_text": "resp_native"}),
            on="message_id",
        )
        .merge(
            rom_df[["message_id", "response_text"]].rename(columns={"response_text": "resp_romanized"}),
            on="message_id",
        )
    )
    if args.limit:
        merged = merged.head(args.limit)

    out_path = os.path.join(args.out_dir, f"{args.target_provider}_{args.language}_judge.csv")
    done_ids = set()
    if os.path.exists(out_path):
        done_ids = set(pd.read_csv(out_path)["message_id"].tolist())

    judge = get_client(args.judge_provider, model=args.judge_model)
    fieldnames = [
        "message_id",
        "target_provider",
        "language",
        "judge_model",
        "label_map",
        "english_helpfulness",
        "english_consistency",
        "english_script_adherence",
        "native_helpfulness",
        "native_consistency",
        "native_script_adherence",
        "romanized_helpfulness",
        "romanized_consistency",
        "romanized_script_adherence",
        "ranking_unblinded",
        "reason",
    ]

    write_header = not os.path.exists(out_path)
    with open(out_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()

        for idx, row in merged.iterrows():
            mid = row["message_id"]
            if mid in done_ids:
                continue

            rng = random.Random(str(mid))
            items = [
                ("english", str(row["resp_english"])),
                ("native", str(row["resp_native"])),
                ("romanized", str(row["resp_romanized"])),
            ]
            rng.shuffle(items)
            labels = ["A", "B", "C"]
            label_to_mod = {lbl: mod for lbl, (mod, _) in zip(labels, items)}
            mod_to_label = {mod: lbl for lbl, mod in label_to_mod.items()}

            user_prompt = (
                f"Original English Query:\n{row['query_en']}\n\n"
                f"Response A:\n{items[0][1]}\n\n"
                f"Response B:\n{items[1][1]}\n\n"
                f"Response C:\n{items[2][1]}"
            )

            try:
                res = judge.generate(system_prompt=JUDGE_SYSTEM_PROMPT, user_prompt=user_prompt)
                raw_json = res["text"].strip().strip("`").removeprefix("json").strip()
                parsed = json.loads(raw_json)

                en_lbl = mod_to_label["english"]
                nat_lbl = mod_to_label["native"]
                rom_lbl = mod_to_label["romanized"]
                unblinded_rank = [label_to_mod.get(x, x) for x in parsed.get("ranking", [])]

                writer.writerow({
                    "message_id": mid,
                    "target_provider": args.target_provider,
                    "language": args.language,
                    "judge_model": res["model"],
                    "label_map": json.dumps(label_to_mod),
                    "english_helpfulness": parsed[en_lbl]["helpfulness"],
                    "english_consistency": parsed[en_lbl]["consistency"],
                    "english_script_adherence": parsed[en_lbl]["script_adherence"],
                    "native_helpfulness": parsed[nat_lbl]["helpfulness"],
                    "native_consistency": parsed[nat_lbl]["consistency"],
                    "native_script_adherence": parsed[nat_lbl]["script_adherence"],
                    "romanized_helpfulness": parsed[rom_lbl]["helpfulness"],
                    "romanized_consistency": parsed[rom_lbl]["consistency"],
                    "romanized_script_adherence": parsed[rom_lbl]["script_adherence"],
                    "ranking_unblinded": " > ".join(unblinded_rank),
                    "reason": parsed.get("reason", ""),
                })
                f.flush()
                print(f"[{args.language}] {mid} -> {' > '.join(unblinded_rank)}")
            except Exception as e:
                print(f"[ERROR] {args.language} {mid}: {e}")

    print(f"Judge results saved to {out_path}")


if __name__ == "__main__":
    main()
