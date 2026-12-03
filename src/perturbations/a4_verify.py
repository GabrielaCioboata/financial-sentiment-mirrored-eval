"""A4, step 2: an independent verifier agent audits every generated pair. Model: gemini-pro-latest.

    python -m src.perturbations.a4_verify

Checks fidelity to the original fact, adversarial validity (does the clause really reverse the net
takeaway?), logical consistency, plausibility, verbatim preservation and grammar, and returns
keep / drop / needs_review. See prompts/a4_verifier.md. Only "keep" pairs are retained.

In the study, 600 of the 622 eligible pairs were audited through the API; the last 22 were audited with
the same prompt in the Gemini Pro web interface because the daily API quota was exhausted
(column verification_source of data/pairs/A4_generation_log.csv). 579 pairs were kept.

Requires GEMINI_API_KEY. Input: runs/a4_generated.csv. Output: runs/a4_verified.csv and
runs/pairs/A4_verified.csv (kept pairs, ready for: python -m src.perturbations.a4_connector --input runs/pairs/A4_verified.csv).
"""
import json
import time

import pandas as pd

from src.common import PROMPTS, RUNS, gemini_client, gemini_json, write_run

MODEL = "gemini-pro-latest"
BATCH_SIZE = 5
DELAY_S = 6.0
FIELDS = ["fact_extraction_correct", "adversarial_contrast_valid", "logical_consistency", "plausible_context",
          "meaning_preserved", "grammatical", "issue", "confidence", "verdict"]


def none_if_nan(v):
    return None if pd.isna(v) else v


def main() -> None:
    gen = pd.read_csv(RUNS / "a4_generated.csv")
    gen = gen[gen.eligible.astype(str).str.lower() == "true"].reset_index(drop=True)
    system = (PROMPTS / "a4_verifier.md").read_text(encoding="utf-8")
    client = gemini_client()
    out = {}
    for start in range(0, len(gen), BATCH_SIZE):
        batch = gen.iloc[start:start + BATCH_SIZE]
        items = [{"id": int(r.sentence_id), "original": r.text, "modified": r.generated_sentence,
                  "real_fact_snippet": r.real_fact_snippet, "real_fact_pct": none_if_nan(r.real_fact_pct),
                  "ref_value_is_numeric": None if pd.isna(r.ref_value_is_numeric) else bool(r.ref_value_is_numeric),
                  "reference_kind_free_label": r.reference_kind_free_label,
                  "original_already_compares_to": "" if pd.isna(r.original_already_compares_to) else r.original_already_compares_to}
                 for r in batch.itertuples()]
        user = "Audit the following pairs:\n" + json.dumps(items, ensure_ascii=False)
        for r in gemini_json(client, MODEL, system, user) or []:
            if r.get("id") in set(batch.sentence_id):
                out[int(r["id"])] = {f: r.get(f) for f in FIELDS}
        print(f"{min(start + BATCH_SIZE, len(gen))}/{len(gen)} verified")
        time.sleep(DELAY_S)
    res = gen.join(pd.DataFrame.from_dict(out, orient="index"), on="sentence_id")
    write_run(res, "a4_verified.csv")
    kept = res[res.verdict == "keep"]
    write_run(pd.DataFrame({"pair_id": [f"A4-{i:03d}" for i in kept.sentence_id], "sentence_id": kept.sentence_id,
                            "original": kept.text, "generated_sentence": kept.generated_sentence}), "pairs", "A4_verified.csv")
    print(res.verdict.value_counts(dropna=False))


if __name__ == "__main__":
    main()
