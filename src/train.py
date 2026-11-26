"""train.py - create a spaCy config WITHOUT pretrained vectors and train the custom NER model.

Run from the project root:
    python src/train.py

Needs dataset/spacy/train.spacy and dataset/spacy/dev.spacy (see src/spacy_data.py).
Final model is copied to models/trained_ner_model.
"""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "models" / "config.cfg"
OUT_DIR = ROOT / "models" / "run_full"
FINAL_DIR = ROOT / "models" / "trained_ner_model"
TRAIN = ROOT / "dataset" / "spacy" / "train.spacy"
DEV = ROOT / "dataset" / "spacy" / "dev.spacy"

MAX_STEPS = 4000
EVAL_FREQUENCY = 500
PATIENCE = 1000
DROPOUT = 0.2


def run(cmd):
    print("$", " ".join(str(c) for c in cmd))
    subprocess.run([str(c) for c in cmd], check=True)


def main():
    for p in (TRAIN, DEV):
        if not p.exists():
            raise SystemExit(f"Missing {p}. Create the .spacy files first (src/spacy_data.py).")

    CONFIG.parent.mkdir(parents=True, exist_ok=True)
    # 'efficiency' = no pretrained static vectors. 'accuracy' would use en_core_web_lg vectors.
    run([sys.executable, "-m", "spacy", "init", "config", CONFIG, "--lang", "en",
         "--pipeline", "ner", "--optimize", "efficiency", "--force"])

    run([sys.executable, "-m", "spacy", "train", CONFIG, "--output", OUT_DIR,
         "--paths.train", TRAIN, "--paths.dev", DEV, "--paths.vectors", "null",
         "--training.max_steps", MAX_STEPS, "--training.eval_frequency", EVAL_FREQUENCY,
         "--training.patience", PATIENCE, "--training.dropout", DROPOUT])

    best = OUT_DIR / "model-best"
    if not best.exists():
        raise SystemExit("model-best was not created. Check the training output above.")
    if FINAL_DIR.exists():
        shutil.rmtree(FINAL_DIR)
    shutil.copytree(best, FINAL_DIR)
    print(f"\nSaved final model to: {FINAL_DIR}")


if __name__ == "__main__":
    main()
