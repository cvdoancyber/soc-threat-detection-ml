"""Use case 1 - Phát hiện xâm nhập mạng (NIDS) trên NSL-KDD.

Bối cảnh SOC: phân loại flow/connection là bình thường hay tấn công để ưu
tiên cảnh báo từ NetFlow/Zeek. Tập KDDTest+ chứa 17 loại tấn công KHÔNG có
trong tập train -> kiểm tra khả năng tổng quát với tấn công mới.

Mô hình:
  * Có giám sát: Logistic Regression (baseline tuyến tính), Random Forest,
    LightGBM (gradient boosting).
  * Không giám sát: Isolation Forest chỉ học trên traffic bình thường,
    ngưỡng hiệu chỉnh ở FPR 2% trên tập validation bình thường.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .common import Timer, plot_curves, save_json
from .metrics import soc_report, threshold_for_fpr

COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes", "land",
    "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in", "num_compromised",
    "root_shell", "su_attempted", "num_root", "num_file_creations", "num_shells",
    "num_access_files", "num_outbound_cmds", "is_host_login", "is_guest_login", "count",
    "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
    "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
    "label", "difficulty",
]
CATEGORICAL = ["protocol_type", "service", "flag"]

# Ánh xạ loại tấn công -> nhóm (theo tài liệu NSL-KDD / DARPA 1998-99)
ATTACK_GROUP = {
    **dict.fromkeys(["back", "land", "neptune", "pod", "smurf", "teardrop", "apache2",
                     "mailbomb", "processtable", "udpstorm"], "DoS"),
    **dict.fromkeys(["ipsweep", "nmap", "portsweep", "satan", "mscan", "saint"], "Probe"),
    **dict.fromkeys(["ftp_write", "guess_passwd", "imap", "multihop", "phf", "spy",
                     "warezclient", "warezmaster", "named", "sendmail", "snmpgetattack",
                     "snmpguess", "worm", "xlock", "xsnoop", "httptunnel"], "R2L"),
    **dict.fromkeys(["buffer_overflow", "loadmodule", "perl", "rootkit", "ps", "sqlattack",
                     "xterm"], "U2R"),
}


def load(data_dir):
    tr = pd.read_csv(f"{data_dir}/KDDTrain+.txt", names=COLUMNS)
    te = pd.read_csv(f"{data_dir}/KDDTest+.txt", names=COLUMNS)
    for d in (tr, te):
        d["y"] = (d["label"] != "normal").astype(int)
        d["group"] = d["label"].map(ATTACK_GROUP).fillna("normal")
    return tr, te


def _features(df):
    X = df.drop(columns=["label", "difficulty", "y", "group"]).copy()
    for c in ("src_bytes", "dst_bytes", "duration"):
        X[c] = np.log1p(X[c])  # phân phối đuôi dài
    return X


def _preprocessor():
    num = [c for c in COLUMNS[:-2] if c not in CATEGORICAL]
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("num", StandardScaler(), num),
    ])


def run(data_dir: str, seed: int = 42) -> dict:
    tr, te = load(data_dir)
    Xtr, Xte = _features(tr), _features(te)
    ytr, yte = tr["y"].values, te["y"].values
    train_labels = set(tr["label"])
    novel = ~te["label"].isin(train_labels)

    models = {
        "LogisticRegression": LogisticRegression(max_iter=2000, C=1.0),
        "RandomForest": RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=seed,
                                               class_weight="balanced_subsample"),
        "LightGBM": LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=63,
                                   random_state=seed, verbose=-1),
    }
    results, scores = {}, {}
    for name, clf in models.items():
        pipe = Pipeline([("prep", _preprocessor()), ("clf", clf)])
        with Timer() as t:
            pipe.fit(Xtr, ytr)
        s = pipe.predict_proba(Xte)[:, 1]
        pred = (s >= 0.5).astype(int)
        rep = soc_report(yte, pred, s)
        rep["train_seconds"] = t.seconds
        rep["recall_by_group"] = {g: round(float(pred[(te["group"] == g).values].mean()), 4)
                                  for g in ["DoS", "Probe", "R2L", "U2R"]}
        rep["recall_novel_attacks"] = round(float(pred[novel.values].mean()), 4)
        rep["recall_known_attacks"] = round(float(pred[(~novel & (te["y"] == 1)).values].mean()), 4)
        results[name], scores[name] = rep, s

    # --- Không giám sát: Isolation Forest học trên traffic bình thường ---
    normal = Xtr[ytr == 0]
    n_fit, n_val = train_test_split(normal, test_size=0.2, random_state=seed)
    pipe = Pipeline([("prep", _preprocessor()),
                     ("clf", IsolationForest(n_estimators=300, random_state=seed, n_jobs=-1))])
    with Timer() as t:
        pipe.fit(n_fit)
    val_s = -pipe.score_samples(n_val)
    thr = threshold_for_fpr(val_s, 0.02)
    s = -pipe.score_samples(Xte)
    pred = (s > thr).astype(int)
    rep = soc_report(yte, pred, s)
    rep["train_seconds"] = t.seconds
    rep["recall_by_group"] = {g: round(float(pred[(te["group"] == g).values].mean()), 4)
                              for g in ["DoS", "Probe", "R2L", "U2R"]}
    rep["recall_novel_attacks"] = round(float(pred[novel.values].mean()), 4)
    rep["recall_known_attacks"] = round(float(pred[(~novel & (te["y"] == 1)).values].mean()), 4)
    results["IsolationForest (unsupervised)"], scores["IsolationForest (unsupervised)"] = rep, s

    # Feature importance của LightGBM: hỗ trợ giải thích cho analyst
    out = {
        "dataset": {"train": len(tr), "test": len(te), "test_attack_ratio": round(float(yte.mean()), 4),
                    "test_novel_attack_rows": int(novel.sum())},
        "models": results,
    }
    save_json(out, "nids_nsl_kdd.json")
    plot_curves(yte, scores, "NIDS - NSL-KDD (KDDTest+)", "nids_curves.png")
    return out
