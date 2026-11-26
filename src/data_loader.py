"""data_loader.py - load the GMB dataset safely."""
import pandas as pd

REQUIRED_COLUMNS = ["Sentence #", "Word", "POS", "Tag"]


def load_raw_dataset(path):
    df = None
    for enc in ["cp1252", "latin-1"]:
        try:
            # keep_default_na=False: words like "NA" or "null" are NOT treated as missing
            df = pd.read_csv(path, encoding=enc, keep_default_na=False, na_values=[""])
            print(f"[data_loader] loaded with {enc}, shape={df.shape}")
            break
        except UnicodeDecodeError:
            continue
    if df is None:
        raise ValueError("Could not read the file with cp1252 or latin-1")

    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing columns: {missing_cols}. Found: {list(df.columns)}")

    # Sentence # is written only on the first word of each sentence -> forward fill
    df["Sentence #"] = df["Sentence #"].ffill()

    before = len(df)
    df = df.dropna(subset=["Sentence #", "Word", "Tag"]).reset_index(drop=True)
    print(f"[data_loader] rows dropped (missing Sentence#/Word/Tag): {before - len(df)}")
    return df
