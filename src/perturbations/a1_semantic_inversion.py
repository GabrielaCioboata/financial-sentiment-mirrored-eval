"""A1, semantic inversion (meaning-changing). Language-model agent: Gemini 2.5 Flash-Lite.

    python -m src.perturbations.a1_semantic_inversion [--limit N]

The key financial indicator of each screened sentence is replaced by its economic opposite, using only
the 31 mappings of data/resources/inversion_terms.json (profit -> loss, net sales -> net costs, ...).
Numbers, dates, company names and tickers are kept. For every sentence the agent is given the
dictionary entries found in it (a plain substring match), as in the study.

Requires GEMINI_API_KEY. Output: runs/pairs/A1_semantic_inversion.csv, with the replacements the agent
reports. The released pairs are in data/pairs/A1_semantic_inversion.csv.
"""
import argparse
import json
import time

import pandas as pd

from src.common import PROMPTS, RESOURCES, gemini_client, gemini_json, screened_pool, write_run

MODEL = "gemini-2.5-flash-lite"
BATCH_SIZE = 33  # derived in the study from the free-tier limits (10 requests per minute, 20 per day)
DELAY_S = 6.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    terms = json.loads((RESOURCES / "inversion_terms.json").read_text(encoding="utf-8"))
    system = (PROMPTS / "semantic_inversion.txt").read_text(encoding="utf-8")
    pool = screened_pool().head(args.limit)
    client = gemini_client()
    rows = []
    for start in range(0, len(pool), BATCH_SIZE):
        batch = pool.iloc[start:start + BATCH_SIZE]
        items = []
        for sid, text in zip(batch.sentence_id, batch.text):
            found = [k for k in terms if k in text.lower()]
            items.append({"id": int(sid), "sentence": text, "indicators": found, "mapping": {k: terms[k] for k in found}})
        user = f"Process these sentences:\n{json.dumps(items, ensure_ascii=False)}\n\nOutput: JSON array of results"
        for r in gemini_json(client, MODEL, system, user) or []:
            sid = int(r.get("id", r.get("sentence_id")))
            if r.get("accept"):
                rows.append({"pair_id": f"A1-{sid:03d}", "sentence_id": sid, "modified": r.get("modified_sentence"),
                             "replacements": json.dumps(r.get("replacements", []), ensure_ascii=False)})
        print(f"{min(start + BATCH_SIZE, len(pool))}/{len(pool)} processed")
        time.sleep(DELAY_S)
    out = pool[["sentence_id", "text"]].rename(columns={"text": "original"}).merge(pd.DataFrame(rows), on="sentence_id")
    write_run(out[["pair_id", "sentence_id", "original", "modified", "replacements"]], "pairs", "A1_semantic_inversion.csv")


if __name__ == "__main__":
    main()
