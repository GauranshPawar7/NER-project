# Dataset

The dataset is NOT included in this repository.

Download `ner_dataset.csv` from Kaggle (GMB Entity Annotated Corpus):
https://www.kaggle.com/datasets/abhinavwalia95/entity-annotated-corpus

and place it in this folder as `dataset/ner_dataset.csv`.

Notes found while inspecting the file:
- Columns: `Sentence #`, `Word`, `POS`, `Tag`
- `Sentence #` is filled only on the first word of each sentence (forward fill is needed)
- The file is not valid UTF-8; it is read with `cp1252` (fallback `latin-1`)
