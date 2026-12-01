"""Score a new CSV (needs Time, Amount, V1..V28).  python predict.py new.csv scored.csv"""
import sys

import joblib
import pandas as pd

from src.config import MODEL_DIR
from src.data import make_features


def main(inp, out="predictions.csv"):
    art = joblib.load(MODEL_DIR / "final_model.joblib")
    df = pd.read_csv(inp)
    df["score"] = art["scorer"].score(make_features(df).reset_index(drop=True))
    df["alert"] = (df["score"] >= art["threshold"]).astype(int)
    df.to_csv(out, index=False)
    print(f"{len(df)} rows scored, {int(df.alert.sum())} alerts at threshold {art['threshold']:.3f} -> {out}")


if __name__ == "__main__":
    main(*sys.argv[1:3]) if len(sys.argv) > 1 else print(__doc__)
