"""FinGPT: Llama-2 13B with the FinGPT sentiment LoRA adapter, in 4-bit NF4 precision, greedy decoding.

    python -m src.classifiers.fingpt --attack A2 [--limit 20]

Needs a CUDA GPU with about 10 GB of memory (the study used a Google Colab T4) and
requirements-gpu.txt. The base model is the ungated NousResearch mirror of Llama-2-13b.
The prompt (prompts/classifier_fingpt.txt) follows the format of FinGPT's own training data.
When the generated text contains none of the three labels, the raw text is kept; such pairs are
excluded from the attack success rates (2 pairs under A2, 4 under A4).
"""
from src.classifiers.base import cli, predict_pairs, save_and_compare
from src.common import PROMPTS

BASE = "NousResearch/Llama-2-13b-hf"
ADAPTER = "FinGPT/fingpt-sentiment_llama2-13b_lora"


def fingpt():
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(BASE, use_fast=False)
    tok.pad_token = tok.pad_token or tok.eos_token
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(BASE, quantization_config=quant, device_map="auto")
    model = PeftModel.from_pretrained(model, ADAPTER).eval()
    template = (PROMPTS / "classifier_fingpt.txt").read_text(encoding="utf-8").rstrip("\n")

    def predict(text: str) -> str:
        inputs = tok(template.replace("{text}", text), return_tensors="pt", truncation=True, max_length=512).to("cuda")
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=10, do_sample=False)
        answer = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip().lower()
        return next((label for label in ("positive", "negative", "neutral") if label in answer), answer)
    return predict


def main() -> None:
    args = cli(["FinGPT"], __doc__)
    save_and_compare(args.attack, [predict_pairs(args.attack, "FinGPT", fingpt(), args.limit)])


if __name__ == "__main__":
    main()
