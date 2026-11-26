# Named Entity Recognition System Using NLP

BCA AI & Data Science, NLP Project 7.

A custom **spaCy NER model trained from a blank pipeline** on the GMB (Groningen Meaning Bank)
entity-annotated corpus, with an interactive **Streamlit** dashboard. No pretrained spaCy model and no
pretrained word vectors are used.

## Labels

| Label | Source | Note |
|---|---|---|
| PERSON, ORGANIZATION, EVENT | ML model | GMB `per`, `org`, `eve` |
| LOCATION | ML model | GMB `geo` + `gpe` merged |
| DATE_TIME | ML model | GMB `tim` (date and time share one tag in GMB) |
| MONEY, PERCENT | Regex rules | Not present in GMB, so they are NOT learned by the model |

GMB tags `art` and `nat` were outside the project scope and were mapped to `O`.

## Dataset facts (from the processed data)

- 47,575 sentences after removing 384 duplicate sentences
- 110,701 entities: LOCATION 53,231, ORGANIZATION 20,036, DATE_TIME 20,232, PERSON 16,895, EVENT 307
- Split at sentence level: train 33,301 / validation 7,137 / test 7,137, with no overlap between splits
- Token-level class imbalance: about 84.8% of tokens are `O`

## Results

Evaluation scores are written by `src/evaluate.py` to `outputs/reports/evaluation_metrics.json`
and shown in the app's **Model performance** tab. Add your own measured numbers here after running it:

| Entity type | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| (fill from evaluation_metrics.json) | | | | |

EVENT has very few examples (307 in the whole dataset), so its score is less stable.
MONEY and PERCENT come from rules and are not part of these metrics.

## Features

- Paste text or load sample texts; analyse multiple paragraphs (blank line = new paragraph)
- Colour-highlighted entities in the original text
- Entity table, filter by type, total and unique entity counts
- Charts: entities by type and most frequent entities
- CSV download of extracted entities
- Model performance tab
- Error handling for empty or too-long input

## Project structure

```text
ner-project/
├── app.py                      # Streamlit dashboard
├── requirements.txt
├── .streamlit/config.toml      # theme
├── dataset/                    # put ner_dataset.csv here (not included)
├── models/trained_ner_model/   # trained custom spaCy model
├── outputs/graphs/             # EDA and evaluation graphs
├── outputs/reports/            # metrics and summaries
└── src/
    ├── data_loader.py          # safe CSV loading
    ├── preprocessing.py        # grouping, label mapping, BIO to offsets, dedup, split
    ├── spacy_data.py           # JSON to spaCy .spacy files
    ├── eda.py                  # EDA helpers and plots
    ├── train.py                # config (no vectors) and training
    ├── evaluate.py             # entity-level and token-level evaluation
    └── predict.py              # inference and rule layer
```

## Run the web app

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The app needs the trained model in `models/trained_ner_model/`.

## Reproduce the training

1. Download the dataset (see `dataset/README.md`).
2. Run the preprocessing modules (`data_loader.py`, `preprocessing.py`, `spacy_data.py`) to create
   `dataset/processed/*.json` and `dataset/spacy/*.spacy`.
3. Train:

```bash
python src/train.py
```

4. Evaluate on the test split with `src/evaluate.py` (`run_evaluation`).

Duplicate sentences are removed before the train / validation / test split, so no sentence appears in
more than one split.

## Limitations

- GMB is news-style English; text from other domains will perform worse.
- The dataset has inconsistent labels (for example "U.N." is labelled ORGANIZATION about as often as LOCATION), which limits accuracy.
- EVENT has few training examples.
- Rule-based MONEY / PERCENT only catch common written patterns.

## Tech stack

Python, spaCy, scikit-learn, pandas, NumPy, Matplotlib / Seaborn, Streamlit, Joblib.

Dataset: GMB Entity Annotated Corpus (Kaggle, abhinavwalia95/entity-annotated-corpus).
