import argparse, sys
from pathlib import Path
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--data", required=True)
p.add_argument("--outputs", required=True)       #folder that holds one subfolder per method
p.add_argument("--new", nargs="+", required=True)
p.add_argument("--repo", default=str(Path.home() / "vx"))
args = p.parse_args()

sys.path.insert(0, f"{args.repo}/dehazing")
from evaluation import evaluate

outputs = Path(args.outputs)
all_csv = outputs / "per_image.csv"
per_image_new, _ = evaluate(args.data, {m: str(outputs / m) for m in args.new})
old = pd.read_csv(all_csv) if all_csv.exists() else per_image_new.iloc[0:0]
if (old.method == "hazy").any():
    per_image_new = per_image_new[per_image_new.method != "hazy"]
per_image = pd.concat([old[~old.method.isin(args.new)], per_image_new])
per_image.to_csv(all_csv, index=False)

summary = per_image.groupby("method", sort=False).mean(numeric_only=True)
summary.to_csv(outputs / "summary.csv")
print(summary.to_string())
