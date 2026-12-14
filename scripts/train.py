"""Train the PhishOff Random Forest. Usage: python scripts/train.py [--csv data.csv] [--extra more.csv ...] [--n 8000]

  --csv    labelled dataset; 25% of it is held out for the reported test metrics
  --extra  additional datasets used for TRAINING ONLY (e.g. data/synthetic_dataset.csv for DGA coverage)
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from phishoff.dataset import generate_synthetic, load_csv, save_csv
from phishoff.model import DomainClassifier

ap = argparse.ArgumentParser()
ap.add_argument("--csv", help="Real labelled dataset (see dataset.py for schema)")
ap.add_argument("--extra", nargs="*", default=[], help="Training-only datasets (same schema)")
ap.add_argument("--n", type=int, default=8000)
ap.add_argument("--out", default="models/phishoff_rf.joblib")
a = ap.parse_args()

rows = load_csv(a.csv) if a.csv else generate_synthetic(a.n)
if not a.csv:
    save_csv(rows, "data/synthetic_dataset.csv")
extra = [r for p in a.extra for r in load_csv(p)]
clf = DomainClassifier()
m = clf.fit(rows, extra_train=extra)
m["test_data"] = a.csv or "synthetic"
m["extra_training_data"] = a.extra
os.makedirs(os.path.dirname(a.out), exist_ok=True)
clf.save(a.out)
with open("models/metrics.json", "w") as f:
    json.dump(m, f, indent=2)
print(json.dumps(m, indent=2))
print("saved ->", a.out)
