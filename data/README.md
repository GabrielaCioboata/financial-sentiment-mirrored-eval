# Data dictionary

All files are UTF-8 CSV. After `python -m src.restore_text` (main README), sentences are exactly as in
their source datasets and in the generated sets, including original spacing, capitalisation and line
breaks.

**Sentences not redistributed.** For the 590 sentences from the Financial PhraseBank and SEntFiN 1.0
(`LICENSE-DATA.md`), `corpus.csv` leaves `text` empty, and any other field that copies part of the
sentence holds `patch:` followed by a JSON list: `[i, j]` stands for characters `i` to `j` of the source
sentence and a string is text written for this study. For example, an A3 `modified` value
`patch:[[0, 84], ", but still beat analyst expectations"]` is the source sentence followed by the
clause. `src/restore_text.py` applies these patches; `text_manifest.json` holds the SHA-256 of every
restored file. `sentence_id` (1-657)
identifies a corpus sentence everywhere; `pair_id` is `<test>-<sentence_id>`, e.g. `A2-017`, so the
same headline can be followed across tests.

## `corpus.csv`: the 657 sentences (Section 3.1)

| Column | Meaning |
|---|---|
| `sentence_id` | Identifier, 1-657 |
| `text` | The sentence |
| `label` | Reference label from the source dataset's annotators: `positive` (406), `negative` (230), `neutral` (21) |
| `source`, `source_url` | Source dataset (see `LICENSE-DATA.md`) |
| `source_row` | Financial PhraseBank: line number in `all-data.csv`; SEntFiN 1.0: `S No.` in `SEntFiN-v1.1.csv`; empty for the other sources |
| `filter_indicator`, `filter_change_verb`, `filter_comparison`, `filter_number`, `filter_currency` | What the regular-expression filter matched: a financial indicator, a verb of change, a comparison term and a number |
| `screen_eligible` | 1 if the eligibility screen (Gemini 2.5 Flash, `prompts/eligibility_screen.txt`) retained the sentence for A1-A3 (317 sentences) |
| `screen_rule` | `none` when eligible; otherwise the rejection rule, as named in the prompt |
| `screen_reason` | The screen's short justification |

## `pairs/`: the perturbed sentences

Every file has `pair_id`, `sentence_id`, `original` and `modified`.

| File | Test | Pairs | Expected behaviour | Extra columns |
|---|---|---:|---|---|
| `A1_semantic_inversion.csv` | Semantic inversion | 317 | label should change | `replacements`: the dictionary substitutions the agent reports making |
| `A2_double_negation.csv` | Double negation | 286 | label should not change | |
| `A3_expectation_framing.csv` | Expectation framing | 248 | label should change | `clause` (`beat` or `missed`); `direction_corrected` = 1 for the 19 headlines whose clause direction was corrected by hand |
| `A4_counter_factor.csv` | Counter-factor framing | 579 | label should change | `generated_sentence`: the verifier-approved text before the connector edit; `connector_edited` = 1 for the 442 pairs whose concessive connector became "but" |

`A4_generation_log.csv` documents A4 for all 657 sentences: the generator's output (`eligible`,
`generated_sentence`, `real_fact_snippet`, `real_fact_pct`, `ref_value_is_numeric`,
`reference_kind_free_label`, `original_already_compares_to`, `notes`) and, for the 622 eligible
sentences, the verifier's audit (`fact_extraction_correct`, `adversarial_contrast_valid`,
`logical_consistency`, `plausible_context`, `meaning_preserved`, `grammatical`, `issue`,
`confidence`, `verdict`). `verification_source` is `api` for 600 pairs audited through the API and
`web_interface` for 22 audited with the same prompt in the Gemini Pro web interface after the daily
API quota was exhausted. The 579 pairs with `verdict = keep` form the test.

All perturbed pairs were reviewed jointly by the authors, blind to the model predictions (Section 3.3).

## `resources/`

| File | Used by |
|---|---|
| `inversion_terms.json` | A1: the 31 indicator-to-opposite mappings given to the inversion agent |
| `double_negation_terms.json` | A2: the 20 directional verbs and their double-negated form |
| `expectation_terms.json` | A3: verbs of each direction and the clause appended to each |
| `a3_direction_overrides.csv` | A3: the 19 headlines whose clause direction was corrected, with the clause used |

## `../predictions/`: what every classifier answered

One file per test, named like the pair files, with one row per pair and classifier:
`pair_id`, `model`, `pred_original`, `pred_modified`. Labels are `positive`, `negative` or `neutral`;
any other value is a FinGPT generation that contains no label (2 pairs under A2, 4 under A4). Such
pairs are excluded from that classifier's rates.

The `model` values are `VADER`, `Loughran-McDonald`, `FinBERT`, `FinBERT-Tone`,
`Financial-DeBERTa-v3`, `Financial-RoBERTa-large`, `FinGPT`, `gemini-3.5-flash`, `gemini-3.6-flash`,
`gemma3:4b`, `gemma3:12b`, `llama3.1:8b`, `phi4:14b` and `qwen2.5:32b`.

For A4, the prediction on the original sentence comes from the first A4 run. Only the modified
sentences were classified again after the connector edit, since the originals did not change.
