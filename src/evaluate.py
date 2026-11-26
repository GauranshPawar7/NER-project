"""evaluate.py - entity-level and token-level evaluation on the TEST split."""
import json
import os
from collections import defaultdict

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import spacy
from sklearn.metrics import classification_report, confusion_matrix
from spacy.training import Example

LABELS = ["PERSON", "ORGANIZATION", "LOCATION", "DATE_TIME", "EVENT"]
ALL = ["O"] + LABELS


def _ent_set(doc):
    return {(e.start_char, e.end_char, e.label_) for e in doc.ents}


def _token_labels(doc):
    return [t.ent_type_ if t.ent_iob_ in ("B", "I") else "O" for t in doc]


def _prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def make_graphs(per_entity, token_report, cm_norm, graph_dir):
    os.makedirs(graph_dir, exist_ok=True)

    # 1) Entity-level P / R / F1 per label
    d = pd.DataFrame(per_entity).T[["precision", "recall", "f1"]].reindex(LABELS)
    ax = d.plot(kind="bar", figsize=(9, 5), color=["#2563eb", "#16a34a", "#f59e0b"])
    for c in ax.containers:
        ax.bar_label(c, fmt="%.2f", fontsize=8)
    ax.set_ylim(0, 1.1)
    ax.set_title("Entity-level Precision / Recall / F1 (test set)")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(os.path.join(graph_dir, "eval_per_entity.png"), dpi=150)
    plt.show()

    # 2) Token-level F1 vs entity-level F1
    cmp = pd.DataFrame({
        "Token-level F1": [token_report[l]["f1-score"] for l in LABELS],
        "Entity-level F1": [per_entity[l]["f1"] for l in LABELS],
    }, index=LABELS)
    ax = cmp.plot(kind="bar", figsize=(9, 5), color=["#94a3b8", "#2563eb"])
    for c in ax.containers:
        ax.bar_label(c, fmt="%.2f", fontsize=8)
    ax.set_ylim(0, 1.1)
    ax.set_title("Token-level vs Entity-level F1")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(os.path.join(graph_dir, "eval_token_vs_entity.png"), dpi=150)
    plt.show()

    # 3) Confusion matrix (token level, row-normalised)
    plt.figure(figsize=(8, 6.5))
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=ALL, yticklabels=ALL)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Token-level Confusion Matrix (each row sums to 1)")
    plt.tight_layout()
    plt.savefig(os.path.join(graph_dir, "eval_confusion_matrix.png"), dpi=150)
    plt.show()


def run_evaluation(model_dir, test_path, report_path, graph_dir, max_errors=300):
    nlp = spacy.load(model_dir)
    with open(test_path, encoding="utf-8") as f:
        records = json.load(f)

    gold = [Example.from_dict(nlp.make_doc(r["text"]),
                              {"entities": [tuple(e) for e in r["entities"]]})
            for r in records]
    spacy_scores = nlp.evaluate(gold)                      # spaCy's own scorer (for cross-check)
    preds = list(nlp.pipe([r["text"] for r in records], batch_size=256))

    tp, fp, fn = defaultdict(int), defaultdict(int), defaultdict(int)
    y_true, y_pred, errors, n_err = [], [], [], 0
    for rec, ex, pdoc in zip(records, gold, preds):
        g, p = _ent_set(ex.reference), _ent_set(pdoc)
        for e in g & p:
            tp[e[2]] += 1
        for e in p - g:
            fp[e[2]] += 1
        for e in g - p:
            fn[e[2]] += 1
        if g != p:
            n_err += 1
            if len(errors) < max_errors:
                t = rec["text"]
                errors.append({
                    "text": t,
                    "missed (gold only)": "; ".join(f"{t[s:e]} [{l}]" for s, e, l in sorted(g - p)),
                    "wrong (pred only)": "; ".join(f"{t[s:e]} [{l}]" for s, e, l in sorted(p - g)),
                })
        gt, pt = _token_labels(ex.reference), _token_labels(pdoc)
        assert len(gt) == len(pt), "token mismatch between gold and prediction"
        y_true += gt
        y_pred += pt

    # Entity-level (exact span + label must match)
    per_entity = {}
    for lab in LABELS:
        p, r, f = _prf(tp[lab], fp[lab], fn[lab])
        per_entity[lab] = {"precision": p, "recall": r, "f1": f,
                           "support": tp[lab] + fn[lab], "tp": tp[lab], "fp": fp[lab], "fn": fn[lab]}
    TP, FP, FN = sum(tp.values()), sum(fp.values()), sum(fn.values())
    p, r, f = _prf(TP, FP, FN)
    overall = {"precision": p, "recall": r, "f1": f, "support": TP + FN}

    # Token-level
    token_report = classification_report(y_true, y_pred, labels=ALL, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=ALL)
    cm_norm = confusion_matrix(y_true, y_pred, labels=ALL, normalize="true")

    results = {
        "model_dir": str(model_dir),
        "n_test_sentences": len(records),
        "sentences_with_errors": n_err,
        "entity_level": {"overall": overall, "per_entity": per_entity},
        "token_level": token_report,
        "spacy_scorer": {k: spacy_scores[k] for k in ("ents_p", "ents_r", "ents_f")},
    }
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, "w") as f_out:
        json.dump(results, f_out, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    joblib.dump({"y_true": y_true, "y_pred": y_pred},
                os.path.join(os.path.dirname(report_path), "token_predictions.joblib"))

    make_graphs(per_entity, token_report, cm_norm, graph_dir)
    errors_df = pd.DataFrame(errors)
    errors_df.to_csv(os.path.join(os.path.dirname(report_path), "prediction_errors.csv"), index=False)
    return results, cm, errors_df
