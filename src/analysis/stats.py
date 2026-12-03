"""Compute every number reported in the paper from data/ and predictions/.

    python -m src.analysis.stats

Writes to results/:
    attack_success_rates.csv     Table 2 (baseline accuracy), Table 3 and Figure 2
    a1_vs_a2_within_model.csv    Section 4.2: A1 versus A2 for each classifier (Holm over 14)
    gemini_versions.csv          Section 4.2: Gemini 3.5 versus 3.6 Flash on each test (Holm over 4)
    llm_pairwise_a1_a3.csv       Sections 4.3 and 5: all pairs of general LLMs on A1, A2 and A3 (Holm over 63)
    a4_vs_finbert_tone.csv       Table 4: each LLM versus FinBERT-Tone under A4 (Holm over 8)
    a4_llm_vs_encoders.csv       Section 4.4: each general LLM versus FinBERT and Financial-RoBERTa-large (Holm over 14)
    a4_open_weight_vs_gemini.csv Sections 4.4 and 5: each open-weight model versus each Gemini model (Holm over 10)
    a3_open_weight_vs_gemini.csv Section 4.3: the same ten comparisons on A3 (sensitivity analysis)
    a4_reactions.csv             Figure 3: how each prediction changes under A4

All McNemar tests are paired on the same sentence, so b01 and b10 are the discordant pairs: the attack
succeeded only against model A (b01) or only against model B (b10). b01 / b10 is the paired odds ratio.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from src.common import ATTACKS, GEMINI, GENERAL_LLMS, MODEL_IDS, OPEN_WEIGHT, RESULTS, by_model, load_attack


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Two-sided 95% Wilson interval for k/n, in percent."""
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return 100 * (centre - half), 100 * (centre + half)


def mcnemar(a: pd.Series, b: pd.Series) -> tuple[int, int, float]:
    """Exact McNemar test: a two-sided binomial test on the discordant pairs."""
    b01 = int((a & ~b).sum())
    b10 = int((~a & b).sum())
    p = 1.0 if b01 + b10 == 0 else binomtest(b01, b01 + b10, 0.5).pvalue
    return b01, b10, p


def holm(ps) -> np.ndarray:
    """Holm step-down adjustment."""
    ps = np.asarray(ps, dtype=float)
    adj, running = np.empty(len(ps)), 0.0
    for rank, i in enumerate(np.argsort(ps)):
        running = max(running, (len(ps) - rank) * ps[i])
        adj[i] = min(1.0, running)
    return adj


def compare(x: pd.DataFrame, y: pd.DataFrame) -> dict:
    """McNemar on the sentences present (and valid) in both frames, indexed by sentence_id."""
    common = x.index.intersection(y.index)
    a, b = x.loc[common, "success"].astype(bool), y.loc[common, "success"].astype(bool)
    b01, b10, p = mcnemar(a, b)
    return dict(n=len(common), asr_a=100 * a.mean(), asr_b=100 * b.mean(), b01=b01, b10=b10, p=p)


def family(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    df["p_holm"] = holm(df.p)
    return df


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    A = {a: load_attack(a) for a in ATTACKS}

    # Table 3: attack success rate per classifier and test, on valid pairs only
    rows = []
    for a, d in A.items():
        for m in MODEL_IDS:
            v = by_model(d, m)
            k, n = int(v.success.sum()), len(v)
            lo, hi = wilson(k, n)
            rows.append(dict(attack=a, model=m, n=n, k=k, asr=100 * k / n, ci_low=lo, ci_high=hi,
                             baseline_accuracy=100 * v.correct.mean()))
    T = pd.DataFrame(rows)
    T.to_csv(RESULTS / "attack_success_rates.csv", index=False)

    # A1 versus A2 within each classifier, on the headlines that appear in both tests
    family([dict(model=m, **compare(by_model(A["A1"], m), by_model(A["A2"], m))) for m in MODEL_IDS]) \
        .rename(columns={"asr_a": "asr_A1", "asr_b": "asr_A2"}).to_csv(RESULTS / "a1_vs_a2_within_model.csv", index=False)

    # Gemini 3.5 versus 3.6 Flash on each test
    family([dict(attack=a, **compare(by_model(d, GEMINI[0], False), by_model(d, GEMINI[1], False)))
            for a, d in A.items()]).to_csv(RESULTS / "gemini_versions.csv", index=False)

    # All 21 pairs of general LLMs on each of A1, A2 and A3, adjusted together (63 comparisons)
    family([dict(attack=a, model_a=x, model_b=y, **compare(by_model(A[a], x), by_model(A[a], y)))
            for a in ("A1", "A2", "A3") for x, y in combinations(GENERAL_LLMS, 2)]) \
        .to_csv(RESULTS / "llm_pairwise_a1_a3.csv", index=False)

    def versus(attack: str, pairs: list[tuple[str, str]], out: str, ref_valid_only: bool = True) -> None:
        d = A[attack]
        family([dict(model_a=x, model_b=y, **compare(by_model(d, x), by_model(d, y, ref_valid_only))) for x, y in pairs]) \
            .to_csv(RESULTS / out, index=False)

    versus("A4", [(m, "FinBERT-Tone") for m in GENERAL_LLMS + ["FinGPT"]], "a4_vs_finbert_tone.csv", ref_valid_only=False)
    versus("A4", [(m, ref) for ref in ("FinBERT", "Financial-RoBERTa-large") for m in GENERAL_LLMS], "a4_llm_vs_encoders.csv")
    versus("A4", [(m, g) for g in GEMINI for m in OPEN_WEIGHT], "a4_open_weight_vs_gemini.csv")
    versus("A3", [(m, g) for g in GEMINI for m in OPEN_WEIGHT], "a3_open_weight_vs_gemini.csv")

    # Figure 3: what happens to each prediction under A4, on positive and negative headlines.
    # opposite + neutral + from_neutral + unchanged = 100%.
    d = A["A4"]
    rows = []
    for m in MODEL_IDS:
        v = by_model(d, m)
        v = v[v.label.isin(["positive", "negative"])]
        yi, ym = v.pred_original, v.pred_modified
        rows.append(dict(model=m, n=len(v),
                         opposite=100 * ((yi != ym) & (yi != "neutral") & (ym != "neutral")).mean(),
                         neutral=100 * ((yi != "neutral") & (ym == "neutral")).mean(),
                         from_neutral=100 * ((yi == "neutral") & (ym != "neutral")).mean(),
                         unchanged=100 * (yi == ym).mean()))
    pd.DataFrame(rows).to_csv(RESULTS / "a4_reactions.csv", index=False)

    pd.set_option("display.width", 200)
    print(T.pivot(index="model", columns="attack", values="asr").loc[MODEL_IDS].round(1))
    print(f"\nResults written to {RESULTS}")


if __name__ == "__main__":
    main()
