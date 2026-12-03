"""The seven general-purpose language models, used zero-shot with one response per sentence.

    python -m src.classifiers.llm --attack A2 [--models gemini-3.6-flash gemma3:4b] [--limit 20]

Gemini 3.5 Flash and Gemini 3.6 Flash: Gemini API, system instruction prompts/classifier_gemini.txt,
the provider's default sampling settings (no temperature was set in the study). Needs GEMINI_API_KEY.

gemma3:4b, gemma3:12b, llama3.1:8b, phi4:14b, qwen2.5:32b: local Ollama server (OLLAMA_URL, default
http://localhost:11434), system prompt prompts/classifier_ollama.txt, temperature 0. Pull the models
first, e.g. `ollama pull gemma3:4b`.

The first sentiment word in the answer is the label; an answer without one is recorded as "error".
Language-model answers can change between runs and after provider updates.
"""
import json
import os
import time
from urllib.request import Request, urlopen

from src.classifiers.base import cli, predict_pairs, save_and_compare
from src.common import GEMINI, OPEN_WEIGHT, PROMPTS, gemini_client, parse_label

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434").rstrip("/")
GEMINI_DELAY_S = 2.0


def gemini(model: str):
    from google.genai import types
    client = gemini_client()
    config = types.GenerateContentConfig(system_instruction=(PROMPTS / "classifier_gemini.txt").read_text(encoding="utf-8").strip())

    def predict(text: str, retries: int = 5) -> str:
        for attempt in range(1, retries + 1):
            try:
                time.sleep(GEMINI_DELAY_S)
                return parse_label(client.models.generate_content(model=model, contents=text, config=config).text)
            except Exception as e:
                print(f"  {model} attempt {attempt}/{retries}: {str(e)[:120]}")
                time.sleep(2 ** attempt)
        return "error"
    return predict


def ollama(model: str):
    system = (PROMPTS / "classifier_ollama.txt").read_text(encoding="utf-8").strip()

    def predict(text: str, retries: int = 3) -> str:
        body = json.dumps({"model": model, "stream": False, "options": {"temperature": 0},
                           "messages": [{"role": "system", "content": system}, {"role": "user", "content": text}]})
        for attempt in range(1, retries + 1):
            try:
                req = Request(f"{OLLAMA_URL}/api/chat", data=body.encode(), headers={"Content-Type": "application/json"})
                with urlopen(req, timeout=180) as r:
                    return parse_label(json.loads(r.read())["message"]["content"])
            except Exception as e:
                print(f"  {model} attempt {attempt}/{retries}: {str(e)[:120]}")
                time.sleep(attempt)
        return "error"
    return predict


def main() -> None:
    args = cli(GEMINI + OPEN_WEIGHT, __doc__)
    save_and_compare(args.attack, [predict_pairs(args.attack, m, (gemini if m in GEMINI else ollama)(m), args.limit)
                                   for m in args.models])


if __name__ == "__main__":
    main()
