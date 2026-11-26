"""predict.py - inference helpers (model loading, rule layer, entity extraction)."""
import re
from pathlib import Path

import pandas as pd
import spacy

MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "trained_ner_model"
MODEL_LABELS = ["PERSON", "ORGANIZATION", "LOCATION", "DATE_TIME", "EVENT"]
RULE_LABELS = ["MONEY", "PERCENT"]            # NOT learned by the model (not in GMB), regex only
ALL_LABELS = MODEL_LABELS + RULE_LABELS

_NUM = r"\d+(?:,\d{3})*(?:\.\d+)?"
_SCALE = r"(?:\s?(?:thousand|million|billion|trillion|crore|lakh|k|m|bn)\b)?"
MONEY_PATTERNS = [
    re.compile(rf"(?:US\$|A\$|\$|£|€|₹|Rs\.?\s?|INR\s?|USD\s?|AUD\s?|EUR\s?|GBP\s?){_NUM}{_SCALE}", re.I),
    re.compile(rf"(?<![\w.]){_NUM}\s?(?:thousand\s|million\s|billion\s|trillion\s|crore\s|lakh\s)?"
               rf"(?:dollars|euros|pounds|rupees|USD|AUD|EUR|GBP|INR)\b", re.I),
]
PERCENT_PATTERN = re.compile(rf"(?<![\w.]){_NUM}\s?(?:%|percent\b|per\s?cent\b)", re.I)


def load_model(model_dir=None):
    path = Path(model_dir) if model_dir else MODEL_DIR
    if not path.exists():
        raise FileNotFoundError(
            f"Trained model not found at: {path}. Train the model first (python src/train.py) "
            f"or copy your trained model folder to models/trained_ner_model.")
    return spacy.load(path)


def split_paragraphs(text):
    """Blank line = new paragraph."""
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]


def rule_entities(text):
    found = []
    for pat in MONEY_PATTERNS:
        found += [(m.start(), m.end(), "MONEY") for m in pat.finditer(text)]
    found += [(m.start(), m.end(), "PERCENT") for m in PERCENT_PATTERN.finditer(text)]
    found.sort(key=lambda x: (-(x[1] - x[0]), x[0]))      # longest first
    kept = []
    for s, e, lab in found:
        if all(e <= ks or s >= ke for ks, ke, _ in kept):  # no overlap with already kept spans
            kept.append((s, e, lab))
    return sorted(kept)


def extract_entities(nlp, paragraphs, use_rules=True):
    """Return [{'text': paragraph, 'entities': [(start, end, label, source), ...]}, ...]"""
    results = []
    for para, doc in zip(paragraphs, nlp.pipe(paragraphs, batch_size=32)):
        ents = [(e.start_char, e.end_char, e.label_, "Model") for e in doc.ents]
        if use_rules:
            rules = rule_entities(para)
            # rule spans win over overlapping model spans (e.g. model tagging "30" in "30 percent")
            ents = [x for x in ents if all(x[1] <= rs or x[0] >= rend for rs, rend, _ in rules)]
            ents += [(s, e, lab, "Rules") for s, e, lab in rules]
        ents.sort(key=lambda x: x[0])
        results.append({"text": para, "entities": ents})
    return results


def results_to_dataframe(results):
    rows = []
    for i, r in enumerate(results, 1):
        for s, e, label, src in r["entities"]:
            rows.append({"Paragraph": i, "Entity": r["text"][s:e], "Type": label,
                         "Source": src, "Start": s, "End": e})
    return pd.DataFrame(rows, columns=["Paragraph", "Entity", "Type", "Source", "Start", "End"])
