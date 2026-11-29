"""Chạy toàn bộ thí nghiệm và in bảng tóm tắt.

    python run_all.py --data data            # chạy tất cả
    python run_all.py --data data --only nids
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from soc_ml import log_anomaly, nids, nids_modern, phishing  # noqa: E402

KEYS = ["precision", "recall", "f1", "fpr", "roc_auc", "pr_auc", "recall@fpr=1%", "train_seconds"]
TASKS = {"nids": nids.run, "nids_modern": nids_modern.run, "logs": log_anomaly.run, "phishing": phishing.run}


def table(title, models):
    print(f"\n## {title}\n")
    print("| Model | " + " | ".join(KEYS) + " |")
    print("|---" * (len(KEYS) + 1) + "|")
    for name, r in models.items():
        print(f"| {name} | " + " | ".join(str(r.get(k, "")) for k in KEYS) + " |")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--only", choices=list(TASKS))
    args = ap.parse_args()
    for key, fn in TASKS.items():
        if args.only and key != args.only:
            continue
        out = fn(args.data)
        table(key, out["models"])
