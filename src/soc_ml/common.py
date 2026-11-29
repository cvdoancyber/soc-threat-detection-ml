"""Tiện ích dùng chung: lưu kết quả, vẽ ROC/PR."""
from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

RESULTS = Path(__file__).resolve().parents[2] / "results"


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.seconds = round(time.perf_counter() - self.t0, 2)


def save_json(obj, name: str) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / name
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False))
    return path


def plot_curves(y_true, scores_by_model: dict, title: str, fname: str) -> Path:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.5))
    for name, s in scores_by_model.items():
        fpr, tpr, _ = roc_curve(y_true, s)
        p, r, _ = precision_recall_curve(y_true, s)
        a1.plot(fpr, tpr, label=name, lw=1.6)
        a2.plot(r, p, label=name, lw=1.6)
    a1.set(xscale="log", xlim=(1e-4, 1), xlabel="False positive rate (log)", ylabel="True positive rate",
           title="ROC")
    a2.set(xlabel="Recall", ylabel="Precision", title="Precision-Recall")
    for a in (a1, a2):
        a.grid(alpha=0.3)
    a2.legend(loc="lower left", fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    out = RESULTS / "figures" / fname
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out
