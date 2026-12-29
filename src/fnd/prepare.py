"""Write the preprocessed splits: python -m fnd.prepare"""

import argparse
from pathlib import Path

from fnd.data import load_raw, preprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/liar")
    parser.add_argument("--out-dir", default="data/processed")
    args = parser.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for split, df in preprocess(load_raw(args.data_dir)).items():
        path = out / f"{split}_df_preprocessed.csv"
        df.to_csv(path, index=False)
        print(f"{path}: {len(df)} rows")


if __name__ == "__main__":
    main()
