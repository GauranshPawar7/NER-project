"""preprocessing.py - grouping, label mapping, BIO -> char spans, dedup, split, save."""
import json
import re
from collections import Counter
from sklearn.model_selection import train_test_split

# GMB tag -> final project label. art / nat are not mapped, so they become "O".
LABEL_MAP = {
    "per": "PERSON",
    "org": "ORGANIZATION",
    "geo": "LOCATION",
    "gpe": "LOCATION",
    "tim": "DATE_TIME",
    "eve": "EVENT",
}
FINAL_LABELS = ["PERSON", "ORGANIZATION", "LOCATION", "DATE_TIME", "EVENT"]


def map_tag(tag):
    if tag == "O":
        return "O"
    prefix, _, etype = tag.partition("-")
    if prefix in ("B", "I") and etype in LABEL_MAP:
        return f"{prefix}-{LABEL_MAP[etype]}"
    return "O"


def group_sentences(df):
    """Group token rows by Sentence # and map labels."""
    sentences = []
    stats = {"empty_tokens_dropped": 0, "whitespace_tokens_fixed": 0}
    for sid, g in df.groupby("Sentence #", sort=False):
        words = g["Word"].astype(str).tolist()
        tags = [map_tag(t.strip()) for t in g["Tag"].astype(str)]
        clean_words, clean_tags = [], []
        for w, t in zip(words, tags):
            w2 = w.strip()
            if w2 == "":
                stats["empty_tokens_dropped"] += 1
                continue
            if re.search(r"\s", w2):          # a token with a space would break offsets
                w2 = re.sub(r"\s+", "_", w2)
                stats["whitespace_tokens_fixed"] += 1
            clean_words.append(w2)
            clean_tags.append(t)
        if clean_words:
            sentences.append({"sent_id": sid, "words": clean_words, "tags": clean_tags})
    return sentences, stats


def remove_duplicate_sentences(sentences):
    """Drop sentences with identical word sequence. Count label conflicts."""
    seen, unique, conflicts = {}, [], 0
    for s in sentences:
        key = tuple(s["words"])
        if key in seen:
            if seen[key] != tuple(s["tags"]):
                conflicts += 1
            continue
        seen[key] = tuple(s["tags"])
        unique.append(s)
    return unique, len(sentences) - len(unique), conflicts


def repair_bio(tags):
    """An I-X must follow B-X or I-X. If not, turn it into B-X."""
    fixed, repairs, prev = [], 0, "O"
    for t in tags:
        if t.startswith("I-") and prev not in (f"B-{t[2:]}", f"I-{t[2:]}"):
            t = "B-" + t[2:]
            repairs += 1
        fixed.append(t)
        prev = t
    return fixed, repairs


def bio_to_char_spans(words, tags):
    """Convert BIO tags to (start_char, end_char, label) on ' '.join(words)."""
    starts, pos = [], 0
    for w in words:
        starts.append(pos)
        pos += len(w) + 1
    spans, i = [], 0
    while i < len(words):
        if tags[i].startswith("B-"):
            label = tags[i][2:]
            j = i + 1
            while j < len(words) and tags[j] == f"I-{label}":
                j += 1
            spans.append([starts[i], starts[j - 1] + len(words[j - 1]), label])
            i = j
        else:
            i += 1
    return spans


def build_records(sentences):
    records, total_repairs = [], 0
    for s in sentences:
        tags, repairs = repair_bio(s["tags"])
        total_repairs += repairs
        text = " ".join(s["words"])
        records.append({
            "sent_id": s["sent_id"],
            "words": s["words"],
            "tags": tags,
            "text": text,
            "entities": bio_to_char_spans(s["words"], tags),
        })
    return records, total_repairs


def validate_record(rec):
    """Return number of problems found in the entity offsets of one record."""
    text, problems = rec["text"], 0
    n_b = sum(t.startswith("B-") for t in rec["tags"])
    if n_b != len(rec["entities"]):
        problems += 1
    for s, e, _label in rec["entities"]:
        if not (0 <= s < e <= len(text)):
            problems += 1
            continue
        span = text[s:e]
        if span != span.strip():
            problems += 1
        if s > 0 and text[s - 1] != " ":
            problems += 1
        if e < len(text) and text[e] != " ":
            problems += 1
    return problems


def count_entities(records):
    c = Counter()
    for r in records:
        for _s, _e, label in r["entities"]:
            c[label] += 1
    return c


def split_records(records, seed=42, val_size=0.15, test_size=0.15):
    """Sentence-level split. Stratified on 'sentence has at least one entity'."""
    strat = [bool(r["entities"]) for r in records]
    train_val, test, strat_tv, _ = train_test_split(
        records, strat, test_size=test_size, random_state=seed, stratify=strat)
    train, val = train_test_split(
        train_val, test_size=val_size / (1 - test_size), random_state=seed, stratify=strat_tv)
    return train, val, test


def save_json(records, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False)
