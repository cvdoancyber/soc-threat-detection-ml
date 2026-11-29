"""Use case 1b - Kiểm chứng NIDS trên dataset hiện đại hơn NSL-KDD.

NSL-KDD dựa trên traffic mô phỏng năm 1998. Module này chạy lại cùng họ mô
hình trên hai dataset mới hơn để xem kết luận ở use case 1 có còn đúng:

  * UNSW-NB15 (Moustafa & Slay, 2015): 9 nhóm tấn công hiện đại, đặc trưng
    trích bằng Argus/Bro. Dùng bộ chia train/test chính thức.
    Lưu ý: trong bản phát hành, hai file bị đặt tên ngược (file
    ``testing-set`` có 175.341 dòng, đúng bằng số dòng tập train trong bài
    báo). Ta dùng file lớn làm train, file nhỏ làm test như bài báo mô tả.

  * CIC-IDS2017 (Sharafaldin et al., 2018): 5 ngày traffic (2,83 triệu flow)
    trích bằng CICFlowMeter, mỗi ngày có các tấn công khác nhau. Chạy 2 cách
    chia để thấy rõ sự khác biệt:
      - random: chia ngẫu nhiên 70/30 (cách nhiều bài báo dùng);
      - temporal: train thứ Hai đến thứ Năm, test thứ Sáu. Bot, PortScan và
        DDoS chỉ xuất hiện ngày thứ Sáu, nên đây là phép thử "tấn công mới"
        giống như vận hành thật.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .common import Timer, plot_curves, save_json
from .metrics import soc_report, threshold_for_fpr

SEED = 42


# ----------------------------------------------------------------- helpers
def _signed_log1p(X):
    X = np.asarray(X, dtype=np.float64)
    return np.sign(X) * np.log1p(np.abs(X))


def _prep(categorical, numeric):
    num = Pipeline([("log", FunctionTransformer(_signed_log1p)), ("sc", StandardScaler())])
    parts = [("num", num, numeric)]
    if categorical:
        parts.insert(0, ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), categorical))
    return ColumnTransformer(parts)


def _supervised_models():
    return {
        "LogisticRegression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "RandomForest": RandomForestClassifier(n_estimators=150, n_jobs=-1, random_state=SEED,
                                               class_weight="balanced_subsample",
                                               max_samples=0.5, min_samples_leaf=2),
        "LightGBM": LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=63,
                                   random_state=SEED, verbose=-1),
    }


def _per_class_recall(pred, classes):
    out = {}
    for c in sorted(set(classes)):
        m = classes == c
        out[str(c)] = round(float(pred[m].mean()), 4)
    return out


def _evaluate(Xtr, ytr, Xte, yte, cls_te, prep, normal_fit=None, normal_val=None):
    """Chạy 3 mô hình có giám sát + Isolation Forest, trả về (results, scores)."""
    results, scores = {}, {}
    for name, clf in _supervised_models().items():
        pipe = Pipeline([("prep", prep()), ("clf", clf)])
        with Timer() as t:
            pipe.fit(Xtr, ytr)
        s = pipe.predict_proba(Xte)[:, 1]
        pred = (s >= 0.5).astype(int)
        rep = soc_report(yte, pred, s)
        rep["train_seconds"] = t.seconds
        rep["recall_by_class"] = _per_class_recall(pred, cls_te)
        results[name], scores[name] = rep, s

    if normal_fit is None:
        normal = Xtr[ytr == 0]
        normal_fit, normal_val = train_test_split(normal, test_size=0.2, random_state=SEED)
    pipe = Pipeline([("prep", prep()),
                     ("clf", IsolationForest(n_estimators=300, max_samples=4096,
                                             random_state=SEED, n_jobs=-1))])
    with Timer() as t:
        pipe.fit(normal_fit)
    thr = threshold_for_fpr(-pipe.score_samples(normal_val), 0.01)
    s = -pipe.score_samples(Xte)
    pred = (s > thr).astype(int)
    rep = soc_report(yte, pred, s)
    rep["train_seconds"] = t.seconds
    rep["recall_by_class"] = _per_class_recall(pred, cls_te)
    name = "IsolationForest (unsupervised)"
    results[name], scores[name] = rep, s
    return results, scores


# --------------------------------------------------------------- UNSW-NB15
def run_unsw(data_dir: str) -> dict:
    d = Path(data_dir) / "unsw"
    a = pd.read_csv(d / "UNSW_NB15_training-set.csv")
    b = pd.read_csv(d / "UNSW_NB15_testing-set.csv")
    tr, te = (b, a) if len(b) > len(a) else (a, b)  # sửa lỗi đặt tên ngược
    cat = ["proto", "service", "state"]
    num = [c for c in tr.columns if c not in cat + ["id", "attack_cat", "label"]]
    feats = cat + num
    results, scores = _evaluate(tr[feats], tr["label"].values, te[feats], te["label"].values,
                                te["attack_cat"].values, lambda: _prep(cat, num))
    out = {"dataset": {"train": len(tr), "test": len(te),
                       "test_attack_ratio": round(float(te["label"].mean()), 4)},
           "models": results}
    save_json(out, "nids_unsw_nb15.json")
    plot_curves(te["label"].values, scores, "NIDS - UNSW-NB15 (official split)", "nids_unsw_curves.png")
    return out


# -------------------------------------------------------------- CIC-IDS2017
CIC_DAYS = {
    "Monday-WorkingHours": "Mon",
    "Tuesday-WorkingHours": "Tue",
    "Wednesday-workingHours": "Wed",
    "Thursday-WorkingHours-Morning-WebAttacks": "Thu",
    "Thursday-WorkingHours-Afternoon-Infilteration": "Thu",
    "Friday-WorkingHours-Morning": "Fri",
    "Friday-WorkingHours-Afternoon-PortScan": "Fri",
    "Friday-WorkingHours-Afternoon-DDos": "Fri",
}


def load_cic(data_dir: str) -> pd.DataFrame:
    frames = []
    for f, day in CIC_DAYS.items():
        df = pd.read_csv(Path(data_dir) / "cicids2017" / f"{f}.pcap_ISCX.csv",
                         skipinitialspace=True, encoding="latin1", low_memory=False)
        df.columns = df.columns.str.strip()
        df["day"] = day
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df = df.drop(columns=["Fwd Header Length.1"], errors="ignore")
    df["Label"] = df["Label"].str.replace(r"Web Attack.*?(Brute Force|XSS|Sql Injection)",
                                          r"Web Attack - \1", regex=True)
    feats = [c for c in df.columns if c not in ("Label", "day")]
    df[feats] = df[feats].apply(pd.to_numeric, errors="coerce").astype(np.float32)
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    # Loại cột hằng (vd các cờ luôn bằng 0)
    const = [c for c in feats if df[c].nunique() <= 1]
    df = df.drop(columns=const)
    df["y"] = (df["Label"] != "BENIGN").astype(int)
    return df


def run_cic(data_dir: str, max_train_benign: int = 400_000) -> dict:
    df = load_cic(data_dir)
    n_raw = len(df)
    feats = [c for c in df.columns if c not in ("Label", "day", "y")]
    prep = lambda: _prep([], feats)  # noqa: E731
    rng = np.random.RandomState(SEED)

    def cap_benign(part):
        # Giới hạn số flow benign khi train cho nhanh; giữ toàn bộ tấn công.
        ben = part[part["y"] == 0]
        if len(ben) > max_train_benign:
            ben = ben.sample(max_train_benign, random_state=rng)
        return pd.concat([ben, part[part["y"] == 1]])

    out = {"dataset": {"flows_after_cleaning": n_raw, "features": len(feats),
                       "attack_ratio": round(float(df["y"].mean()), 4),
                       "labels": df["Label"].value_counts().to_dict()}}

    # (1) Chia ngẫu nhiên: bỏ trùng lặp trước để tránh cùng một flow nằm ở cả 2 phía
    dd = df.drop_duplicates(subset=feats + ["Label"])
    tr, te = train_test_split(dd, test_size=0.3, stratify=dd["Label"], random_state=SEED)
    tr = cap_benign(tr)
    res_r, sc_r = _evaluate(tr[feats], tr["y"].values, te[feats], te["y"].values,
                            te["Label"].values, prep)
    out["random_split"] = {"train": len(tr), "test": len(te), "models": res_r}

    # (2) Chia theo thời gian: train Mon-Thu, test Fri
    tr = cap_benign(df[df["day"] != "Fri"])
    te = df[df["day"] == "Fri"]
    mon = df[df["day"] == "Mon"]
    mon_fit, mon_val = train_test_split(mon[feats], test_size=0.2, random_state=SEED)
    res_t, sc_t = _evaluate(tr[feats], tr["y"].values, te[feats], te["y"].values,
                            te["Label"].values, prep,
                            normal_fit=mon_fit.sample(min(len(mon_fit), 300_000), random_state=SEED),
                            normal_val=mon_val)
    out["temporal_split"] = {"train": len(tr), "test": len(te),
                             "test_attack_types_unseen_in_train": sorted(
                                 set(te["Label"]) - set(tr["Label"])),
                             "models": res_t}
    save_json(out, "nids_cicids2017.json")
    plot_curves(te["y"].values, sc_t, "NIDS - CIC-IDS2017 (train Mon-Thu, test Fri)",
                "nids_cic_temporal_curves.png")
    return out


def run(data_dir: str) -> dict:
    unsw = run_unsw(data_dir)
    cic = run_cic(data_dir)
    models = {f"UNSW | {k}": v for k, v in unsw["models"].items()}
    models.update({f"CIC random | {k}": v for k, v in cic["random_split"]["models"].items()})
    models.update({f"CIC temporal | {k}": v for k, v in cic["temporal_split"]["models"].items()})
    return {"models": models}
