"""Restore the source sentences that are not redistributed with this repository.

590 of the 657 corpus sentences come from the Financial PhraseBank (CC BY-NC-SA) and SEntFiN 1.0
(CC BY-NC), whose licences do not allow them to be re-released under CC BY 4.0. For those sentences
the released files keep only where the sentence sits in its source dataset (`source_row`), and every
text derived from it is stored as `patch:` + a JSON list of steps: [i, j] copies characters i..j of
the source sentence, a string is text written for this study. This script reads the two source
datasets, rebuilds the full files in place and checks them against data/text_manifest.json.

    python -m src.restore_text --phrasebank all-data.csv --sentfin SEntFiN-v1.1.csv

all-data.csv: https://www.kaggle.com/datasets/ankurzing/sentiment-analysis-for-financial-news
SEntFiN-v1.1.csv: https://www.kaggle.com/datasets/ankurzing/aspect-based-sentiment-analysis-for-financial-news
"""
import argparse
import csv
import hashlib
import io
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CSV_FILES = ["corpus.csv", "pairs/A1_semantic_inversion.csv", "pairs/A2_double_negation.csv",
             "pairs/A3_expectation_framing.csv", "pairs/A4_counter_factor.csv", "pairs/A4_generation_log.csv"]
PROMPT = ROOT / "prompts" / "eligibility_screen.txt"
TOKEN = re.compile(r"<<(phrasebank|sentfin):(\d+)(?::(patch:.*?))?>>")  # optional patch: an edited example
PHRASEBANK, SENTFIN = "Financial PhraseBank", "SEntFiN 1.0"


def read_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.reader(f))


def write_csv(rows):
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\r\n").writerows(rows)  # the released CSVs use CRLF
    return buf.getvalue()


def apply_patch(base, value):
    if not value.startswith("patch:"):
        return value
    return "".join(base[s[0]:s[1]] if isinstance(s, list) else s for s in json.loads(value[6:]))


def load_sources(phrasebank, sentfin):
    # all-data.csv has no header: source_row is its line number (1-based)
    with open(phrasebank, encoding="latin-1", newline="") as f:
        pb = {str(i): row[1] for i, row in enumerate(csv.reader(f), start=1)}
    with open(sentfin, encoding="utf-8", newline="") as f:
        sf = {row["S No."]: row["Title"] for row in csv.DictReader(f)}
    return {PHRASEBANK: pb, SENTFIN: sf, "phrasebank": pb, "sentfin": sf}


def restore(phrasebank, sentfin, check_only=False):
    src = load_sources(phrasebank, sentfin)
    manifest = json.loads((DATA / "text_manifest.json").read_text(encoding="utf-8"))
    corpus = read_csv(DATA / "corpus.csv")
    h = corpus[0]
    base = {}
    for r in corpus[1:]:
        if r[h.index("source")] in (PHRASEBANK, SENTFIN) and not r[h.index("text")]:
            r[h.index("text")] = src[r[h.index("source")]][r[h.index("source_row")]]
        base[r[h.index("sentence_id")]] = r[h.index("text")]

    out = {}
    for name in CSV_FILES:
        rows = corpus if name == "corpus.csv" else read_csv(DATA / name)
        sid = rows[0].index("sentence_id")
        out[DATA / name] = write_csv([rows[0]] + [[apply_patch(base[r[sid]], v) for v in r] for r in rows[1:]])
    out[PROMPT] = TOKEN.sub(lambda m: apply_patch(src[m.group(1)][m.group(2)], m.group(3) or "patch:[[0, 99999]]"),
                            PROMPT.read_text(encoding="utf-8"))

    bad = [str(p.relative_to(ROOT)) for p, text in out.items()
           if hashlib.sha256(text.encode("utf-8")).hexdigest() != manifest[p.relative_to(ROOT).as_posix()]]
    if bad:
        raise SystemExit(f"Restored text does not match the study's files: {bad}. "
                         "Check that the source files are the Kaggle versions named in the docstring.")
    if not check_only:
        for p, text in out.items():
            p.write_text(text, encoding="utf-8", newline="")
    print(f"Restored {len(out)} files; all match data/text_manifest.json.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phrasebank", required=True, help="all-data.csv from the Financial PhraseBank Kaggle page")
    ap.add_argument("--sentfin", required=True, help="SEntFiN-v1.1.csv from the SEntFiN Kaggle page")
    ap.add_argument("--check", action="store_true", help="verify only, do not write")
    a = ap.parse_args()
    restore(a.phrasebank, a.sentfin, a.check)
