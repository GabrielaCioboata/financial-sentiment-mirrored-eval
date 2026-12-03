"""The six non-generative classifiers: two lexicons and four fine-tuned encoders (Table 2).

    python -m src.classifiers.encoders_lexicons --attack A2 [--models FinBERT VADER] [--limit 20]

Encoders: Hugging Face checkpoints, argmax of the softmax over the model's own labels, on CPU or GPU.
VADER: compound >= 0.05 positive, <= -0.05 negative, otherwise neutral (the authors' recommended cut-offs).
Loughran-McDonald: pysentiment2 word lists; positive if positive words outnumber negative ones,
negative in the opposite case, otherwise neutral.
These classifiers are deterministic, so a re-run should reproduce the released predictions.
"""
from src.classifiers.base import cli, predict_pairs, save_and_compare

ENCODERS = {
    "FinBERT": "ProsusAI/finbert",
    "FinBERT-Tone": "yiyanghkust/finbert-tone",
    "Financial-DeBERTa-v3": "mrm8488/deberta-v3-ft-financial-news-sentiment-analysis",
    "Financial-RoBERTa-large": "soleimanian/financial-roberta-large-sentiment",
}
MODELS = ["VADER", "Loughran-McDonald", *ENCODERS]


def encoder(checkpoint: str):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint).to(device).eval()

    def predict(text: str) -> str:
        inputs = tok(text, return_tensors="pt", truncation=True, padding=True).to(device)
        with torch.no_grad():
            pred = int(model(**inputs).logits.argmax(-1))
        return model.config.id2label[pred].lower()
    return predict


def vader():
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    analyzer = SentimentIntensityAnalyzer()

    def predict(text: str) -> str:
        c = analyzer.polarity_scores(text)["compound"]
        return "positive" if c >= 0.05 else "negative" if c <= -0.05 else "neutral"
    return predict


def loughran_mcdonald():
    import pysentiment2 as ps
    lm = ps.LM()

    def predict(text: str) -> str:
        s = lm.get_score(lm.tokenize(text))
        return "positive" if s["Positive"] > s["Negative"] else "negative" if s["Negative"] > s["Positive"] else "neutral"
    return predict


def main() -> None:
    args = cli(MODELS, __doc__)
    build = {"VADER": vader, "Loughran-McDonald": loughran_mcdonald,
             **{m: (lambda c=c: encoder(c)) for m, c in ENCODERS.items()}}
    save_and_compare(args.attack, [predict_pairs(args.attack, m, build[m](), args.limit) for m in args.models])


if __name__ == "__main__":
    main()
