"""spacy_data.py - convert processed JSON records into spaCy DocBin (.spacy) files."""
import json
import os

import spacy
from spacy.tokens import DocBin

# our 'val' split is used as spaCy's 'dev' set. 'test' stays untouched until evaluation.
SPLIT_FILES = {"train": "train.json", "dev": "val.json", "test": "test.json"}


def records_to_docbin(records, nlp):
    db = DocBin()
    total, skipped = 0, 0
    for r in records:
        doc = nlp.make_doc(r["text"])
        ents = []
        for start, end, label in r["entities"]:
            total += 1
            # strict: the char offsets must match spaCy token boundaries exactly
            span = doc.char_span(start, end, label=label, alignment_mode="strict")
            if span is None:
                skipped += 1
            else:
                ents.append(span)
        doc.ents = ents
        db.add(doc)
    return db, total, skipped


def build_docbins(processed_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    nlp = spacy.blank("en")   # tokenizer only, no pretrained weights
    summary = {}
    for split, fname in SPLIT_FILES.items():
        with open(os.path.join(processed_dir, fname), encoding="utf-8") as f:
            records = json.load(f)
        db, total, skipped = records_to_docbin(records, nlp)
        db.to_disk(os.path.join(out_dir, f"{split}.spacy"))
        summary[split] = {"sentences": len(records), "entities": total, "skipped_entities": skipped}
        print(f"[spacy_data] {split:5s}: {len(records):6d} sentences | {total:6d} entities | skipped: {skipped}")
    return summary
