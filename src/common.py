"""Shared definitions: repository paths, the four perturbations, the fourteen classifiers and data loading."""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
PAIRS = DATA / "pairs"
RESOURCES = DATA / "resources"
PREDICTIONS = ROOT / "predictions"
PROMPTS = ROOT / "prompts"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
RUNS = ROOT / "runs"  # re-runs write here (git-ignored), never over the released data

LABELS = ("positive", "negative", "neutral")

# Each perturbation is declared in advance as meaning-changing or meaning-preserving (Section 3.2).
# CHANGE: the attack succeeds when the predicted label stays the same.
# PRESERVE: the attack succeeds when the predicted label changes.
ATTACKS = {
    "A1": {"file": "A1_semantic_inversion", "name": "Semantic inversion", "expected": "CHANGE"},
    "A2": {"file": "A2_double_negation", "name": "Double negation", "expected": "PRESERVE"},
    "A3": {"file": "A3_expectation_framing", "name": "Expectation framing", "expected": "CHANGE"},
    "A4": {"file": "A4_counter_factor", "name": "Counter-factor framing", "expected": "CHANGE"},
}

# (model id used in the data files, display name, family), in the order of Table 2.
MODELS = [
    ("VADER", "VADER", "Lexicon"),
    ("Loughran-McDonald", "Loughran-McDonald", "Lexicon"),
    ("FinBERT", "FinBERT", "Fine-tuned encoder"),
    ("FinBERT-Tone", "FinBERT-Tone", "Fine-tuned encoder"),
    ("Financial-DeBERTa-v3", "Financial-DeBERTa-v3", "Fine-tuned encoder"),
    ("Financial-RoBERTa-large", "Financial-RoBERTa-large", "Fine-tuned encoder"),
    ("FinGPT", "FinGPT", "Financial LLM"),
    ("gemini-3.5-flash", "Gemini 3.5 Flash", "Commercial LLM"),
    ("gemini-3.6-flash", "Gemini 3.6 Flash", "Commercial LLM"),
    ("gemma3:4b", "gemma3:4b", "Open-weight LLM"),
    ("gemma3:12b", "gemma3:12b", "Open-weight LLM"),
    ("llama3.1:8b", "llama3.1:8b", "Open-weight LLM"),
    ("phi4:14b", "phi4:14b", "Open-weight LLM"),
    ("qwen2.5:32b", "qwen2.5:32b", "Open-weight LLM"),
]
MODEL_IDS = [m for m, _, _ in MODELS]
DISPLAY = {m: d for m, d, _ in MODELS}
FAMILY = {m: f for m, _, f in MODELS}
GEMINI = ["gemini-3.5-flash", "gemini-3.6-flash"]
OPEN_WEIGHT = [m for m in MODEL_IDS if FAMILY[m] == "Open-weight LLM"]
GENERAL_LLMS = GEMINI + OPEN_WEIGHT  # the seven general-purpose language models (FinGPT excluded)


def load_pairs(attack: str) -> pd.DataFrame:
    return pd.read_csv(PAIRS / f"{ATTACKS[attack]['file']}.csv")


def load_attack(attack: str) -> pd.DataFrame:
    """One row per (pair, model), with the derived columns used throughout the analysis.

    valid    both predictions are one of the three labels (FinGPT occasionally generates something else)
    success  the attack succeeded, according to the declared expectation of the perturbation
    correct  the prediction on the original sentence agrees with the reference label
    """
    corpus = pd.read_csv(DATA / "corpus.csv", usecols=["sentence_id", "label"])
    pairs = load_pairs(attack)[["pair_id", "sentence_id"]].merge(corpus, on="sentence_id", validate="one_to_one")
    preds = pd.read_csv(PREDICTIONS / f"{ATTACKS[attack]['file']}.csv", keep_default_na=False)
    d = preds.merge(pairs, on="pair_id", validate="many_to_one")
    assert len(d) == len(preds), "every prediction must belong to a released pair"
    d["valid"] = d.pred_original.isin(LABELS) & d.pred_modified.isin(LABELS)
    same = d.pred_original == d.pred_modified
    d["success"] = same if ATTACKS[attack]["expected"] == "CHANGE" else ~same
    d["correct"] = d.pred_original == d.label
    return d


def by_model(d: pd.DataFrame, model: str, valid_only: bool = True) -> pd.DataFrame:
    x = d[d.model == model]
    return (x[x.valid] if valid_only else x).set_index("sentence_id")


def screened_pool() -> pd.DataFrame:
    """The 317 sentences retained by the eligibility screen: the starting point of A1, A2 and A3."""
    c = pd.read_csv(DATA / "corpus.csv")
    return c[c.screen_eligible == 1].reset_index(drop=True)


def write_run(df: pd.DataFrame, *parts: str) -> Path:
    path = RUNS.joinpath(*parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Written: {path.relative_to(ROOT)}")
    return path


def check_against_release(new: pd.DataFrame, released: pd.DataFrame, key: str, col: str) -> bool:
    """Report whether a deterministic re-run reproduces the released column exactly."""
    a = new.set_index(key)[col].astype(str).str.strip()
    b = released.set_index(key)[col].astype(str).str.strip()
    same_keys = set(a.index) == set(b.index)
    identical = same_keys and (a.loc[b.index] == b).all()
    print(f"Released rows: {len(b)}, re-run rows: {len(a)}, identical: {identical}")
    return identical


def parse_label(text: str) -> str:
    """First sentiment label in a model's answer, or 'error' when there is none."""
    import re
    m = re.search(r"\b(positive|negative|neutral)\b", (text or "").strip().lower())
    return m.group(1) if m else "error"


def gemini_client():
    from google import genai
    return genai.Client(api_key=env("GEMINI_API_KEY"), http_options=genai.types.HttpOptions(timeout=90_000))


def gemini_json(client, model: str, system_prompt: str, user_prompt: str, retries: int = 5):
    """Call Gemini in JSON mode with retries; returns the parsed JSON list, or None after the last retry."""
    import json
    import time
    for attempt in range(1, retries + 1):
        try:
            r = client.models.generate_content(model=model, contents=user_prompt, config={
                "system_instruction": system_prompt, "response_mime_type": "application/json"})
            data = json.loads(r.text)
            return data if isinstance(data, list) else data.get("results", [data])
        except Exception as e:  # rate limits, transient server errors, malformed JSON
            wait = 2 ** attempt if any(s in str(e) for s in ("429", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE")) else 3
            print(f"  attempt {attempt}/{retries} failed: {str(e)[:120]}; retrying in {wait}s")
            time.sleep(wait)
    return None


def env(name: str) -> str:
    """Read a secret from the environment or from a .env file at the repository root (never committed)."""
    value = os.environ.get(name)
    if not value and (ROOT / ".env").exists():
        for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
            key, _, val = line.partition("=")
            if key.strip() == name:
                value = val.strip().strip("\"'")
    if not value:
        raise SystemExit(f"{name} is not set. Copy .env.example to .env and fill it in, or export it.")
    return value
