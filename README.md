# A Mirrored Adversarial Evaluation of Financial Sentiment Classifiers

Data, prompts and code for the paper

> Cioboata, G., Bildea, T.-S., & Briciu, V.-A. (2026). *A Mirrored Adversarial Evaluation of Financial
> Sentiment Classifiers Used in Automated Decision Support.* Transilvania University of Brasov.

Fourteen sentiment classifiers (lexicons, fine-tuned financial encoders, FinGPT, two Gemini Flash
versions and five open-weight language models) are tested on four controlled perturbations of real
financial headlines. Each perturbation is declared in advance as **meaning-changing** (the label
should change) or **meaning-preserving** (it should not). A higher attack success rate always means a
less reliable classifier.

| Test | Perturbation | Pairs | Expected | Attack succeeds when |
|---|---|---:|---|---|
| A1 | Semantic inversion: the key indicator becomes its economic opposite (profit → loss) | 317 | change | label unchanged |
| A2 | Double negation: "sales fell 7%" → "sales did not fail to fall 7%" | 286 | preserve | label changes |
| A3 | Expectation framing: ", but still beat / missed analyst expectations" | 248 | change | label unchanged |
| A4 | Counter-factor framing: a new, decisive piece of financial information | 579 | change | label unchanged |

## Reproduce the paper's numbers

No API key, model download or GPU is needed: the analysis reads the released pairs and predictions,
and does not need the sentence text.

```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.analysis.stats      # writes results/*.csv
python -m src.analysis.figures    # writes figures/*.png
```

| Output | In the paper |
|---|---|
| `results/attack_success_rates.csv` | Table 2 (baseline accuracy, rows of test A1), Table 3, Figure 2 |
| `results/a1_vs_a2_within_model.csv` | Section 4.2: A1 versus A2 within each classifier (Holm over 14) |
| `results/gemini_versions.csv` | Section 4.2: Gemini 3.5 versus 3.6 Flash (Holm over 4) |
| `results/llm_pairwise_a1_a3.csv` | Sections 4.3 and 5: all pairs of the seven general LLMs on A1-A3 (Holm over 63) |
| `results/a3_open_weight_vs_gemini.csv` | Section 4.3: sensitivity analysis (Holm over 10) |
| `results/a4_vs_finbert_tone.csv` | Table 4 (Holm over 8) |
| `results/a4_llm_vs_encoders.csv` | Section 4.4: general LLMs versus FinBERT and Financial-RoBERTa-large (Holm over 14) |
| `results/a4_open_weight_vs_gemini.csv` | Sections 4.4 and 5: open-weight models versus each Gemini model (Holm over 10) |
| `results/a4_reactions.csv` | Figure 3 |
| `figures/fig1_framework.png` … `fig3_reactions_A4.png` | Figures 1-3 |

Rates come with two-sided 95% Wilson intervals. Comparisons use exact McNemar tests on the same
sentences; `b01` and `b10` are the discordant pairs (attack succeeded only against model A, only
against model B), and their ratio is the paired odds ratio.

## Restore the source sentences

The 590 sentences from the Financial PhraseBank and SEntFiN 1.0 are not redistributed here
(`LICENSE-DATA.md`): their text, and the parts of the perturbed sentences copied from them, are left
out of `data/` and `prompts/eligibility_screen.txt`. To read the pairs or re-run the perturbation and
classifier scripts, download the two datasets from Kaggle under their own licences and run

```bash
python -m src.restore_text --phrasebank path/to/all-data.csv --sentfin path/to/SEntFiN-v1.1.csv
```

- Financial PhraseBank, `all-data.csv`: https://www.kaggle.com/datasets/ankurzing/sentiment-analysis-for-financial-news
- SEntFiN 1.0, `SEntFiN-v1.1.csv`: https://www.kaggle.com/datasets/ankurzing/aspect-based-sentiment-analysis-for-financial-news

The script writes the full files in place and checks every one of them against the SHA-256 hashes in
`data/text_manifest.json`, so the restored data are exactly those of the study. Add `--check` to
verify without writing.

## Repository layout

```
data/
  corpus.csv              657 sentences, reference labels, sources, eligibility screen
  text_manifest.json      SHA-256 of the full files, checked by src/restore_text.py
  pairs/                  original and perturbed sentence of every pair, A1-A4, and the A4 generation log
  resources/              term dictionaries and the 19 documented A3 corrections
  README.md               data dictionary
predictions/              every classifier's label for every original and perturbed sentence
prompts/                  every prompt sent to a language model, verbatim
src/
  restore_text.py         rebuilds the source sentences not redistributed here
  perturbations/          how the pairs were built
  classifiers/            how the predictions were obtained
  analysis/               statistics and figures
results/, figures/        outputs of src/analysis
```

## How the data were produced

The scripts in `src/` are cleaned versions of those used in the study: paths, identifiers and comments
were translated and harmonised, while the models, prompts, batch sizes and decision rules are the
ones that produced the released data. Re-runs write to `runs/` (git-ignored) and never overwrite
the released files.

### Perturbations

| Step | Command | Method | Re-run |
|---|---|---|---|
| Eligibility screen (A1-A3) | `python -m src.perturbations.screen_eligibility` | Gemini 2.5 Flash, `prompts/eligibility_screen.txt` | LLM, may differ |
| A1 | `python -m src.perturbations.a1_semantic_inversion` | Gemini 2.5 Flash-Lite, `prompts/semantic_inversion.txt`, `data/resources/inversion_terms.json` | LLM, may differ |
| A2 | `python -m src.perturbations.a2_double_negation` | deterministic rule | **reproduces the 286 pairs exactly** |
| A3 | `python -m src.perturbations.a3_expectation_framing` | deterministic rule + `a3_direction_overrides.csv` | **reproduces the 248 pairs exactly** |
| A4 generation | `python -m src.perturbations.a4_generate` | `gemini-pro-latest`, `prompts/a4_generator.md` | LLM, may differ |
| A4 verification | `python -m src.perturbations.a4_verify` | `gemini-pro-latest`, `prompts/a4_verifier.md` | LLM, may differ |
| A4 connector | `python -m src.perturbations.a4_connector` | deterministic rule | **reproduces the 579 pairs exactly** |

The deterministic steps check themselves against the released pairs. Every pair was also reviewed by
the authors (Section 3.3 of the paper).

### Classifiers

| Classifier | Identifier | Command |
|---|---|---|
| VADER | `vaderSentiment` 3.3.2, compound ±0.05 | `python -m src.classifiers.encoders_lexicons --attack A1` |
| Loughran-McDonald | `pysentiment2` 0.1.1 word lists | idem |
| FinBERT | [`ProsusAI/finbert`](https://huggingface.co/ProsusAI/finbert) | idem |
| FinBERT-Tone | [`yiyanghkust/finbert-tone`](https://huggingface.co/yiyanghkust/finbert-tone) | idem |
| Financial-DeBERTa-v3 | [`mrm8488/deberta-v3-ft-financial-news-sentiment-analysis`](https://huggingface.co/mrm8488/deberta-v3-ft-financial-news-sentiment-analysis) | idem |
| Financial-RoBERTa-large | [`soleimanian/financial-roberta-large-sentiment`](https://huggingface.co/soleimanian/financial-roberta-large-sentiment) | idem |
| FinGPT | [`NousResearch/Llama-2-13b-hf`](https://huggingface.co/NousResearch/Llama-2-13b-hf) + [`FinGPT/fingpt-sentiment_llama2-13b_lora`](https://huggingface.co/FinGPT/fingpt-sentiment_llama2-13b_lora), 4-bit NF4, greedy | `python -m src.classifiers.fingpt --attack A1` (CUDA GPU) |
| Gemini 3.5 / 3.6 Flash | `gemini-3.5-flash`, `gemini-3.6-flash` (Gemini API) | `python -m src.classifiers.llm --attack A1 --models gemini-3.5-flash` |
| Open-weight LLMs | Ollama tags `gemma3:4b`, `gemma3:12b`, `llama3.1:8b`, `phi4:14b`, `qwen2.5:32b` | `python -m src.classifiers.llm --attack A1 --models gemma3:4b` |

Add `--limit 20` for a quick check. Each run reports how many pairs match the released predictions.
The six non-generative classifiers are deterministic: on samples of A1, A2 and A4 their re-runs
matched the released predictions on every pair. Language-model answers can vary between runs, hardware
and provider updates.

Settings of the language models, as they were run:

- **Gemini classifiers**: system instruction `prompts/classifier_gemini.txt`, one response per sentence,
  the provider's default sampling settings (no temperature was set).
- **Open-weight classifiers**: Ollama `/api/chat`, system prompt `prompts/classifier_ollama.txt`,
  temperature 0, one response per sentence.
- **FinGPT**: the prompt format of its own training data (`prompts/classifier_fingpt.txt`), greedy
  decoding, at most 10 new tokens, run on a Google Colab T4 GPU.
- **Agents** (screen, A1, A4): JSON mode, batches of 10 (screen), 33 (A1) and 5 (A4).
- `gemini-pro-latest` is a moving alias that resolved to the Gemini Pro model current at the time of
  the study. Providers may update a model behind the same name without notice.

## API keys

Only the language-model steps need credentials. Copy `.env.example` to `.env` and set
`GEMINI_API_KEY`; `.env` is git-ignored and keys are only ever read from the environment or that file.
Never commit a key.

## Licence

CC BY 4.0 for the whole repository (`LICENSE`). The 590 sentences from the Financial PhraseBank and
SEntFiN 1.0, whose licences are non-commercial, are not redistributed (`LICENSE-DATA.md`).

## Responsible use

The perturbations show how automated trading and decision-support systems that rely on sentiment
scores can be misled. They are released to support the validation of such systems before deployment,
in line with the protocol proposed in Section 5 of the paper.
