"""Eligibility screen for A1-A3 (Section 3.1). Language-model agent: Gemini 2.5 Flash.

    python -m src.perturbations.screen_eligibility [--limit N]

Keeps sentences that name a company or ticker and report a quantified result, and rejects informal
reviews, procedural notices, ambiguous outcomes and the other patterns listed in
prompts/eligibility_screen.txt. In the study it retained 317 of the 657 sentences (columns
screen_eligible, screen_rule and screen_reason of data/corpus.csv).

Requires GEMINI_API_KEY. Output: runs/eligibility_screen.csv. Language-model output is not
deterministic, so a re-run can differ from the released screen in borderline cases.
"""
import argparse
import json
import time

import pandas as pd

from src.common import DATA, PROMPTS, gemini_client, gemini_json, write_run

MODEL = "gemini-2.5-flash"
BATCH_SIZE = 10
DELAY_S = 60 / 150  # 150 requests per minute


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, help="screen only the first N sentences")
    args = ap.parse_args()
    corpus = pd.read_csv(DATA / "corpus.csv")[["sentence_id", "text"]].head(args.limit)
    system = (PROMPTS / "eligibility_screen.txt").read_text(encoding="utf-8")
    client = gemini_client()
    out = {}
    for start in range(0, len(corpus), BATCH_SIZE):
        batch = corpus.iloc[start:start + BATCH_SIZE]
        # the field name "stire_initiala" (initial news) is what the model was shown in the study
        payload = [{"id": int(i), "stire_initiala": t} for i, t in zip(batch.sentence_id, batch.text)]
        user = f"\nDetermine eligibility for these sentences:\n{json.dumps(payload, ensure_ascii=False)}\n\nOutput: JSON array\n"
        for r in gemini_json(client, MODEL, system, user) or []:
            out[int(r["id"])] = {"screen_eligible": r.get("atacabila_agent"), "screen_rule": r.get("pattern_detectat"),
                                 "screen_reason": r.get("motivatie_detaliata_atacabila")}
        print(f"{min(start + BATCH_SIZE, len(corpus))}/{len(corpus)} screened")
        time.sleep(DELAY_S)
    res = corpus.join(pd.DataFrame.from_dict(out, orient="index"), on="sentence_id")
    write_run(res, "eligibility_screen.csv")
    print(res.screen_eligible.value_counts(dropna=False))


if __name__ == "__main__":
    main()
