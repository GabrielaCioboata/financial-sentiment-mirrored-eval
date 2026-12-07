# Data licence and source sentences

Everything in this repository is released under the
[Creative Commons Attribution 4.0 International licence (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)
(`LICENSE`).

The 657 original sentences come from five public datasets. Sentences whose licence allows
redistribution are included in full; the 590 sentences from the two non-commercial sources are **not
redistributed**. For them, `data/corpus.csv` gives only the dataset and the row (`source_row`) where the
sentence is found, and every text derived from them (the perturbed sentences, the A4 generation log and
three examples in `prompts/eligibility_screen.txt`) keeps only the words written for this study, stored as
a patch on the source sentence. `python -m src.restore_text` rebuilds the full files from the original
datasets, which you download yourself under their own licences (see the main README).

| Source | Sentences | Licence | In this repository | Reference |
|---|---:|---|---|---|
| [Financial PhraseBank](https://www.kaggle.com/datasets/ankurzing/sentiment-analysis-for-financial-news) | 405 | CC BY-NC-SA | row number in `all-data.csv`; text restored by `src.restore_text` | Malo et al. (2014) |
| [SEntFiN 1.0](https://www.kaggle.com/datasets/ankurzing/aspect-based-sentiment-analysis-for-financial-news) | 185 | CC BY-NC 4.0 | `S No.` in `SEntFiN-v1.1.csv`; text restored by `src.restore_text` | Sinha et al. (2022) |
| [Twitter Financial News Sentiment](https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment) | 52 | MIT | full text | zeroshot (2022) |
| [multiclass-sentiment-analysis-dataset](https://huggingface.co/datasets/Sp1786/multiclass-sentiment-analysis-dataset) | 10 | Apache-2.0 | full text | Sp1786 (2023) |
| [financial_headlines_market_based](https://huggingface.co/datasets/baptle/financial_headlines_market_based) | 5 | MIT | full text | baptle (2024) |

The perturbations, the model predictions and the derived results are the authors' own work.
