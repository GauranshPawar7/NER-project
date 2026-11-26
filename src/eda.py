"""eda.py - exploratory data analysis helpers for the processed NER data."""
import json
import os
from collections import Counter, defaultdict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

LABELS = ["PERSON", "ORGANIZATION", "LOCATION", "DATE_TIME", "EVENT"]


def load_all(processed_dir):
    data = {}
    for name in ["train", "val", "test"]:
        with open(os.path.join(processed_dir, f"{name}.json"), encoding="utf-8") as f:
            data[name] = json.load(f)
    return data


def entity_frequency(records):
    c = Counter(label for r in records for _s, _e, label in r["entities"])
    return pd.Series(c).reindex(LABELS).fillna(0).astype(int)


def token_label_counts(records):
    """Token-level counts: B- and I- merged into one label, plus O."""
    c = Counter()
    for r in records:
        for t in r["tags"]:
            c["O" if t == "O" else t[2:]] += 1
    return pd.Series(c).reindex(["O"] + LABELS).fillna(0).astype(int)


def entity_lengths(records):
    """Number of words in each entity, grouped by label."""
    lens = defaultdict(list)
    for r in records:
        for s, e, label in r["entities"]:
            lens[label].append(r["text"][s:e].count(" ") + 1)
    return lens


def entities_per_sentence(records):
    return pd.Series([len(r["entities"]) for r in records])


def sentence_lengths(records):
    return pd.Series([len(r["words"]) for r in records])


def top_entities(records, n=10):
    tops = defaultdict(Counter)
    for r in records:
        for s, e, label in r["entities"]:
            tops[label][r["text"][s:e]] += 1
    return {lab: tops[lab].most_common(n) for lab in LABELS}


def ambiguous_entities(records, min_count=10, top=15):
    """Same surface text that appears with more than one label."""
    surf = defaultdict(Counter)
    for r in records:
        for s, e, label in r["entities"]:
            surf[r["text"][s:e]][label] += 1
    rows = []
    for text, c in surf.items():
        if len(c) > 1 and sum(c.values()) >= min_count:
            rows.append((text, sum(c.values()), dict(c)))
    rows.sort(key=lambda x: -x[1])
    return rows[:top]


def annotate(rec):
    """Return the sentence with entities shown as [text | LABEL]."""
    w, t, out, i = rec["words"], rec["tags"], [], 0
    while i < len(w):
        if t[i].startswith("B-"):
            lab = t[i][2:]
            j = i + 1
            while j < len(w) and t[j] == f"I-{lab}":
                j += 1
            out.append("[" + " ".join(w[i:j]) + " | " + lab + "]")
            i = j
        else:
            out.append(w[i])
            i += 1
    return " ".join(out)


# ------------------------- plots -------------------------
def plot_entity_frequency(freq, path):
    plt.figure(figsize=(9, 5))
    ax = sns.barplot(x=freq.index, y=freq.values, hue=freq.index, palette="viridis", legend=False)
    for i, v in enumerate(freq.values):
        ax.text(i, v, f"{v:,}", ha="center", va="bottom", fontsize=9)
    plt.title("Entity Frequency (all splits)")
    plt.ylabel("Number of entities")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.show()


def plot_token_balance(tok, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    o = tok["O"]
    ent = tok.drop("O").sum()
    axes[0].pie([o, ent], labels=["O (not entity)", "Entity tokens"],
                autopct="%1.1f%%", colors=["#cbd5e1", "#2563eb"], startangle=90)
    axes[0].set_title("Token-level balance")
    ent_tok = tok.drop("O")
    sns.barplot(x=ent_tok.index, y=ent_tok.values, hue=ent_tok.index,
                palette="mako", legend=False, ax=axes[1])
    axes[1].set_title("Entity tokens per label")
    axes[1].tick_params(axis="x", rotation=15)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.show()


def plot_sentence_stats(sent_len, ent_per_sent, path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.histplot(sent_len, bins=40, color="steelblue", ax=axes[0])
    axes[0].axvline(sent_len.mean(), color="red", linestyle="--",
                    label=f"mean = {sent_len.mean():.1f}")
    axes[0].set_title("Sentence length (words)")
    axes[0].legend()
    capped = ent_per_sent.clip(upper=10)
    sns.countplot(x=capped, color="seagreen", ax=axes[1])
    axes[1].set_title("Entities per sentence (10 = 10 or more)")
    axes[1].set_xlabel("Entities in sentence")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.show()


def plot_entity_length(lens, path):
    rows = [(lab, n) for lab, ns in lens.items() for n in ns]
    d = pd.DataFrame(rows, columns=["label", "words"])
    d["words"] = d["words"].clip(upper=6)
    plt.figure(figsize=(9, 5))
    sns.countplot(data=d, x="label", hue="words", order=LABELS, palette="rocket")
    plt.yscale("log")
    plt.title("Entity length in words (6 = 6 or more, log scale)")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.show()


def plot_top_entities(tops, path):
    fig, axes = plt.subplots(3, 2, figsize=(13, 12))
    axes = axes.ravel()
    for ax, lab in zip(axes, LABELS):
        items = tops[lab]
        names = [x[0] for x in items][::-1]
        vals = [x[1] for x in items][::-1]
        ax.barh(names, vals, color="#2563eb")
        ax.set_title(f"Top entities: {lab}")
    axes[-1].axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.show()
