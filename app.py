"""app.py - Streamlit dashboard for the custom spaCy NER model."""
import html
import json
import sys
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import predict  # noqa: E402

st.set_page_config(page_title="NER Studio", page_icon="🔎", layout="wide",
                   initial_sidebar_state="expanded")

# ----------------------------- constants -----------------------------
COLORS = {                      # (highlight background, strong colour)
    "PERSON": ("#dbeafe", "#1d4ed8"),
    "ORGANIZATION": ("#dcfce7", "#15803d"),
    "LOCATION": ("#fef3c7", "#b45309"),
    "DATE_TIME": ("#fce7f3", "#be185d"),
    "EVENT": ("#ede9fe", "#6d28d9"),
    "MONEY": ("#ccfbf1", "#0f766e"),
    "PERCENT": ("#ffedd5", "#c2410c"),
}
MAX_CHARS = 20000
PLACEHOLDER = "— choose a sample —"
SAMPLES = {
    "📰 News": (
        "Prime Minister Anita Rao arrived in Berlin on Monday to attend a summit with European "
        "leaders. The meeting, organised by the European Union, focuses on climate policy and trade. "
        "Officials from Germany, France and Japan are expected to sign an agreement before Friday."
    ),
    "💼 Business": (
        "Helix Motors announced on 12 March that its quarterly revenue rose 18 percent to $4.2 billion. "
        "Chief Executive Maria Fernandes said the company will open a new factory in Pune and hire "
        "2,500 workers by December. Shares closed 3.5% higher in Mumbai on Thursday."
    ),
    "🎉 Events": (
        "Tickets for the Australian Open in Melbourne go on sale next month. Meanwhile, thousands of "
        "delegates from the United Nations and the World Bank are expected in Davos in January "
        "for the World Economic Forum."
    ),
    "📑 Multi-paragraph": (
        "Doctor Ravi Mehta of the World Health Organization visited Nairobi on Tuesday to review a "
        "new vaccination programme.\n\n"
        "The government of Kenya has set aside 50 million dollars for the project, which aims to "
        "reach 90 percent of children by 2028.\n\n"
        "Local officials in Mombasa said the first clinics will open in March."
    ),
}

CSS = """
#MainMenu {visibility: hidden;} footer {visibility: hidden;}
.block-container {padding-top: 1.4rem; max-width: 1250px;}
.hero {background: linear-gradient(120deg,#1e3a8a,#2563eb 55%,#7c3aed); border-radius: 18px;
       padding: 28px 32px; margin-bottom: 18px;}
.hero h1, .hero p {color: #ffffff !important; margin: 0;}
.hero h1 {font-size: 2rem; font-weight: 800;}
.hero p {opacity: .92; margin-top: 8px; font-size: 1.02rem;}
.kpis {display: flex; flex-wrap: wrap; gap: 14px; margin: 8px 0 18px;}
.kpi {flex: 1 1 150px; background: #ffffff; border: 1px solid #e2e8f0; border-radius: 14px;
      padding: 14px 16px; box-shadow: 0 1px 3px rgba(15,23,42,.06);}
.kv {font-size: 1.7rem; font-weight: 700; color: #1e3a8a;}
.kl {font-size: .78rem; color: #475569; text-transform: uppercase; letter-spacing: .05em;}
.ks {font-size: .74rem; color: #64748b;}
.para {background: #ffffff; color: #0f172a; border: 1px solid #e2e8f0; border-radius: 12px;
       padding: 14px 18px; margin-bottom: 10px; line-height: 2.2; font-size: 1.02rem;}
.pno {color: #94a3b8; font-size: .75rem; margin-right: 8px;}
mark.ent {padding: 2px 6px; border-radius: 8px; margin: 0 1px; font-weight: 600;}
.tag {font-size: .62rem; color: #ffffff; padding: 1px 5px; border-radius: 5px; margin-left: 5px;
      vertical-align: middle; letter-spacing: .03em;}
.chip {display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: .78rem;
       font-weight: 600; margin: 0 6px 6px 0; border: 1px solid;}
.feat {flex: 1 1 230px; background: #ffffff; border: 1px solid #e2e8f0; border-radius: 14px; padding: 16px;}
.feat h4 {margin: 0 0 6px; color: #1e3a8a;} .feat p {margin: 0; color: #475569; font-size: .92rem;}
"""
st.markdown("<style>" + CSS + "</style>", unsafe_allow_html=True)


# ----------------------------- helpers -----------------------------
@st.cache_resource(show_spinner="Loading trained NER model...")
def get_model():
    return predict.load_model()


def esc(t):
    return html.escape(t).replace("\n", "<br>")


def chip(label):
    bg, fg = COLORS[label]
    return (f'<span class="chip" style="background:{bg};color:{fg};border-color:{fg}55">'
            f'{label.replace("_", "/")}</span>')


def kpi(label, value, sub=""):
    return f'<div class="kpi"><div class="kv">{value}</div><div class="kl">{label}</div><div class="ks">{sub}</div></div>'


def highlight_html(results, selected):
    blocks = []
    for i, r in enumerate(results, 1):
        text, pos, out = r["text"], 0, []
        for s, e, label, _src in r["entities"]:
            if label not in selected:
                continue
            bg, fg = COLORS[label]
            out.append(esc(text[pos:s]))
            out.append(f'<mark class="ent" style="background:{bg};color:{fg};border:1px solid {fg}55">'
                       f'{esc(text[s:e])}<span class="tag" style="background:{fg}">'
                       f'{label.replace("_", "/")}</span></mark>')
            pos = e
        out.append(esc(text[pos:]))
        blocks.append(f'<div class="para"><span class="pno">¶ {i}</span>{"".join(out)}</div>')
    return "".join(blocks)


def type_chart(df):
    counts = df["Type"].value_counts().iloc[::-1]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.barh(counts.index, counts.values, color=[COLORS[l][1] for l in counts.index])
    for i, v in enumerate(counts.values):
        ax.text(v, i, f"  {v}", va="center", fontsize=9)
    ax.set_title("Entities by type", fontweight="bold")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    return fig


def top_chart(df, n=10):
    g = (df.groupby(["Entity", "Type"]).size().reset_index(name="Count")
           .sort_values("Count", ascending=False).head(n).iloc[::-1])
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.barh(g["Entity"], g["Count"], color=[COLORS[t][1] for t in g["Type"]])
    for i, v in enumerate(g["Count"]):
        ax.text(v, i, f"  {v}", va="center", fontsize=9)
    ax.set_title(f"Most frequent entities (top {n})", fontweight="bold")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    return fig


def load_metrics():
    path = ROOT / "outputs" / "reports" / "evaluation_metrics.json"
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


# ----------------------------- state & callbacks -----------------------------
st.session_state.setdefault("text", "")
st.session_state.setdefault("results", None)
st.session_state.setdefault("run_id", 0)
st.session_state.setdefault("sample_choice", PLACEHOLDER)


def load_sample():
    choice = st.session_state.sample_choice
    if choice in SAMPLES:
        st.session_state.text = SAMPLES[choice]
        st.session_state.results = None


def clear_all():
    st.session_state.text = ""
    st.session_state.results = None
    st.session_state.sample_choice = PLACEHOLDER


try:
    nlp, model_error = get_model(), None
except Exception as exc:           # model folder missing etc.
    nlp, model_error = None, str(exc)

# ----------------------------- sidebar -----------------------------
with st.sidebar:
    st.markdown("### 🔎 NER Studio")
    st.caption("BCA AI & Data Science · NLP Project 7")
    if nlp is not None:
        st.success("Custom model loaded")
    else:
        st.error("Model not found")
    st.selectbox("Quick sample texts", [PLACEHOLDER] + list(SAMPLES), key="sample_choice",
                 on_change=load_sample)
    use_rules = st.toggle("Detect MONEY & PERCENT (rule-based)", value=True,
                          help="These two types are not in the GMB dataset, so they are found with "
                               "regular expressions, not by the ML model.")
    st.markdown("**Colour legend**")
    st.markdown("".join(chip(l) for l in predict.ALL_LABELS), unsafe_allow_html=True)
    st.caption("Tip: leave a blank line between paragraphs to analyse several paragraphs at once.")

# ----------------------------- header -----------------------------
st.markdown(
    '<div class="hero"><h1>🔎 Named Entity Recognition Studio</h1>'
    '<p>A custom spaCy NER model trained from scratch on the GMB corpus. Paste English text, '
    'and instantly see people, organisations, locations, dates, events, money and percentages.</p></div>',
    unsafe_allow_html=True)

tab_an, tab_perf, tab_about = st.tabs(["🔍 Analyzer", "📊 Model performance", "ℹ️ About"])

# ----------------------------- analyzer -----------------------------
with tab_an:
    if model_error:
        st.error(f"⚠️ {model_error}")

    st.text_area("Enter or paste English text", key="text", height=220,
                 placeholder="Type or paste a news article, business report or any English paragraph...")
    n_chars = len(st.session_state.text)
    st.caption(f"{n_chars:,} characters · {len(st.session_state.text.split()):,} words "
               f"(max {MAX_CHARS:,} characters)")

    b1, b2, _ = st.columns([1, 1, 4])
    analyze_clicked = b1.button("🔍 Analyze Text", type="primary")
    b2.button("🧹 Clear", on_click=clear_all)

    if analyze_clicked:
        text = st.session_state.text
        if not text or not text.strip():
            st.session_state.results = None
            st.error("⚠️ The text box is empty. Please type some text or choose a sample from the sidebar.")
        elif len(text) > MAX_CHARS:
            st.session_state.results = None
            st.error(f"⚠️ Text is too long ({len(text):,} characters). Please keep it under {MAX_CHARS:,}.")
        elif nlp is None:
            st.error("⚠️ The model is not loaded, so analysis is not possible.")
        else:
            with st.spinner("Analyzing text..."):
                paras = predict.split_paragraphs(text)
                st.session_state.results = predict.extract_entities(nlp, paras, use_rules=use_rules)
            st.session_state.run_id += 1

    results = st.session_state.results
    if results is None:
        st.markdown(
            '<div class="kpis">'
            '<div class="feat"><h4>1 · Paste text</h4><p>Type your own English text or load a ready sample from the sidebar.</p></div>'
            '<div class="feat"><h4>2 · Analyze</h4><p>The custom model finds entities; regex rules add money and percentages.</p></div>'
            '<div class="feat"><h4>3 · Explore</h4><p>Filter by type, view charts and download everything as CSV.</p></div>'
            '</div>', unsafe_allow_html=True)
    else:
        df = predict.results_to_dataframe(results)
        st.markdown("---")
        if df.empty:
            st.info("No entities were found in this text. Try a longer paragraph with names, places or dates.")
        else:
            present = [l for l in predict.ALL_LABELS if l in set(df["Type"])]
            selected = st.multiselect("Filter by entity type", options=present, default=present,
                                      key=f"flt_{st.session_state.run_id}")
            df_f = df[df["Type"].isin(selected)]

            if df_f.empty:
                st.info("Select at least one entity type to see results.")
            else:
                top_type = df_f["Type"].mode()[0].replace("_", "/")
                st.markdown(
                    '<div class="kpis">'
                    + kpi("Total entities", f"{len(df_f):,}", f"of {len(df):,} found")
                    + kpi("Unique entities", f"{df_f['Entity'].str.lower().nunique():,}")
                    + kpi("Paragraphs", len(results))
                    + kpi("Entity types", df_f["Type"].nunique())
                    + kpi("Most common type", top_type)
                    + '</div>', unsafe_allow_html=True)

                st.markdown("#### Highlighted text")
                st.markdown("".join(chip(l) for l in selected), unsafe_allow_html=True)
                st.markdown(highlight_html(results, set(selected)), unsafe_allow_html=True)

                t_table, t_charts = st.tabs(["📋 Entity table & download", "📊 Charts"])
                with t_table:
                    st.dataframe(df_f, hide_index=True)
                    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    st.download_button("⬇️ Download entities as CSV",
                                       data=df_f.to_csv(index=False).encode("utf-8-sig"),
                                       file_name=f"extracted_entities_{stamp}.csv", mime="text/csv")
                    with st.expander("Frequency table"):
                        freq = (df_f.groupby(["Entity", "Type"]).size().reset_index(name="Count")
                                .sort_values("Count", ascending=False))
                        st.dataframe(freq, hide_index=True)
                with t_charts:
                    c1, c2 = st.columns(2)
                    with c1:
                        fig = type_chart(df_f)
                        st.pyplot(fig)
                        plt.close(fig)
                    with c2:
                        fig = top_chart(df_f)
                        st.pyplot(fig)
                        plt.close(fig)

# ----------------------------- model performance -----------------------------
with tab_perf:
    m = load_metrics()
    if m is None:
        st.info("Evaluation results not found yet. Run the evaluation step to create "
                "`outputs/reports/evaluation_metrics.json`.")
    else:
        ov = m["entity_level"]["overall"]
        st.markdown(
            '<div class="kpis">'
            + kpi("Precision", f"{ov['precision']:.3f}", "entity-level, test set")
            + kpi("Recall", f"{ov['recall']:.3f}", "entity-level, test set")
            + kpi("F1-score", f"{ov['f1']:.3f}", "entity-level, test set")
            + kpi("Test sentences", f"{m['n_test_sentences']:,}")
            + '</div>', unsafe_allow_html=True)

        per = (pd.DataFrame(m["entity_level"]["per_entity"]).T
               [["precision", "recall", "f1", "support"]].reset_index()
               .rename(columns={"index": "Entity type", "precision": "Precision",
                                "recall": "Recall", "f1": "F1", "support": "Support"}))
        per["Support"] = per["Support"].astype(int)
        st.markdown("#### Per-entity performance")
        prog = lambda name: st.column_config.ProgressColumn(name, min_value=0.0, max_value=1.0, format="%.3f")
        st.dataframe(per, hide_index=True, column_config={
            "Precision": prog("Precision"), "Recall": prog("Recall"), "F1": prog("F1")})
        st.caption("Scores are on the held-out test split, which was never used for training or tuning. "
                   "EVENT has very few examples, so its score is less stable. "
                   "MONEY and PERCENT come from rules and are not part of these metrics.")

        graphs = ROOT / "outputs" / "graphs"
        for fname, cap in [("eval_per_entity.png", "Entity-level precision / recall / F1"),
                           ("eval_token_vs_entity.png", "Token-level vs entity-level F1"),
                           ("eval_confusion_matrix.png", "Token-level confusion matrix")]:
            if (graphs / fname).exists():
                st.image(str(graphs / fname), caption=cap)

# ----------------------------- about -----------------------------
with tab_about:
    st.markdown("""
### About this project
**Named Entity Recognition (NER)** finds and classifies names in text. This app uses a **custom spaCy model
trained from a blank pipeline on the GMB (Groningen Meaning Bank) entity-annotated corpus**. No pretrained
spaCy model or pretrained word vectors are used.

**How it works**
1. Text is split into paragraphs and tokenised.
2. A `tok2vec` layer turns tokens into vectors learned from the GMB data.
3. The `ner` component predicts entity spans and labels.
4. A small rule layer (regular expressions) adds **MONEY** and **PERCENT**, which are not present in GMB.

**Labels**

| Label | Source | Note |
|---|---|---|
| PERSON, ORGANIZATION, EVENT | Model | GMB `per`, `org`, `eve` |
| LOCATION | Model | GMB `geo` + `gpe` merged |
| DATE_TIME | Model | GMB `tim` (dates and times share one tag) |
| MONEY, PERCENT | Rules | Regular expressions, not machine learning |

**Limitations**
- GMB is news-style English; very different text (social media, other languages) will perform worse.
- The dataset has some inconsistent labels (for example country names and "U.N."), which limits accuracy.
- EVENT has few training examples.
- Rule-based MONEY / PERCENT only catch common written patterns.

**Stack:** Python · spaCy · scikit-learn · pandas · NumPy · Matplotlib / Seaborn · Streamlit · Joblib
""")
