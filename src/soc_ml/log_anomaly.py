"""Use case 2 - Phát hiện bất thường trong log hệ thống (HDFS).

Bối cảnh SOC: log máy chủ/ứng dụng sinh hàng triệu dòng/ngày và hầu như
không có nhãn. Log được parse thành template sự kiện (Drain/Spell), gom
theo phiên (ở HDFS: block_id) thành chuỗi event, ví dụ ``5 5 22 11 9 26``.

Dữ liệu: bộ benchmark của DeepLog (Du et al., CCS 2017) trên HDFS đầy đủ
(Xu et al., SOSP 2009): 4.855 phiên bình thường để train, 553.366 phiên
bình thường + 16.838 phiên bất thường để test.

Hai cách biểu diễn:
  * Event count vector (bag-of-events) -> PCA-SPE (Xu et al.), Isolation
    Forest, LOF; và mô hình có giám sát (Logistic Regression, Random Forest).
  * Chuỗi có thứ tự -> mô hình ngôn ngữ n-gram có backoff, ý tưởng giống
    DeepLog (dự đoán event kế tiếp, phiên có event "khó đoán" là bất thường)
    nhưng không cần GPU/LSTM.

Giao thức đánh giá:
  * Mô hình không giám sát chỉ thấy ``hdfs_train`` (bình thường); 20% giữ
    lại để đặt ngưỡng ở FPR 1%.
  * Pool test được chia đôi (stratified): nửa ``label`` dùng làm dữ liệu
    có nhãn cho mô hình có giám sát (mô phỏng "nhãn từ các incident cũ"),
    nửa ``eval`` dùng để chấm điểm TẤT CẢ mô hình - so sánh công bằng.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import LocalOutlierFactor

from .common import Timer, plot_curves, save_json
from .metrics import soc_report, threshold_for_fpr

N_EVENTS = 30


def _read(path):
    return [tuple(int(e) for e in line.split()) for line in Path(path).read_text().splitlines()]


def load(data_dir):
    d = Path(data_dir) / "hdfs_seq"
    train = _read(d / "hdfs_train")
    normal = _read(d / "hdfs_test_normal")
    abnormal = _read(d / "hdfs_test_abnormal")
    pool = normal + abnormal
    y = np.r_[np.zeros(len(normal), int), np.ones(len(abnormal), int)]
    return train, pool, y


def count_matrix(seqs):
    X = np.zeros((len(seqs), N_EVENTS), dtype=np.float32)
    for i, s in enumerate(seqs):
        np.add.at(X[i], np.minimum(s, N_EVENTS - 1), 1)
    return np.log1p(X)  # giảm ảnh hưởng của phiên rất dài


class PCAAnomaly:
    """PCA subspace detector (Xu et al.): điểm = SPE = ||x - x_hat||^2."""

    def __init__(self, var=0.95):
        self.var = var

    def fit(self, X):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-3
        self.pca = PCA(n_components=self.var, svd_solver="full").fit((X - self.mu) / self.sd)
        return self

    def score(self, X):
        Z = (X - self.mu) / self.sd
        return ((Z - self.pca.inverse_transform(self.pca.transform(Z))) ** 2).sum(1)


class NGramNextEvent:
    """Mô hình event kế tiếp kiểu DeepLog, bằng n-gram + backoff.

    Điểm của phiên = surprisal lớn nhất ``-log P(e_t | e_{t-h..t-1})`` trên
    toàn chuỗi (kể cả token kết thúc phiên, để bắt phiên bị cắt ngang).
    Nếu ngữ cảnh dài chưa từng thấy thì lùi về ngữ cảnh ngắn hơn và cộng
    phạt ``log(1/alpha)`` mỗi bậc lùi (stupid backoff).
    """

    END = -1

    def __init__(self, h=4, alpha=0.1):
        self.h, self.alpha = h, alpha

    def fit(self, seqs):
        self.counts = defaultdict(Counter)
        for s in seqs:
            s = list(s) + [self.END]
            for t in range(len(s)):
                for k in range(self.h + 1):
                    if t - k < 0:
                        break
                    self.counts[tuple(s[t - k:t])][s[t]] += 1
        self.vocab = len(self.counts[()]) + 1
        return self

    def _surprisal(self, ctx, e):
        penalty = 0.0
        for k in range(len(ctx), -1, -1):
            c = self.counts.get(tuple(ctx[len(ctx) - k:]))
            if c and c[e] > 0:
                return penalty - math.log(c[e] / sum(c.values()))
            penalty += -math.log(self.alpha)
        total = sum(self.counts[()].values())
        return penalty - math.log(1 / (total + self.vocab))

    def score_one(self, s):
        s = list(s) + [self.END]
        return max(self._surprisal(s[max(0, t - self.h):t], s[t]) for t in range(len(s)))

    def score(self, seqs):
        cache = {}
        return np.array([cache.setdefault(s, self.score_one(s)) if s not in cache else cache[s]
                         for s in seqs])


def run(data_dir: str, seed: int = 42) -> dict:
    train, pool, y = load(data_dir)
    idx = np.arange(len(pool))
    i_lab, i_eval = train_test_split(idx, test_size=0.5, stratify=y, random_state=seed)
    eval_seqs = [pool[i] for i in i_eval]
    y_eval = y[i_eval]
    X_eval = count_matrix(eval_seqs)

    tr_fit, tr_val = train_test_split(train, test_size=0.2, random_state=seed)
    X_fit, X_val = count_matrix(tr_fit), count_matrix(tr_val)
    results, scores = {}, {}

    def record(name, s, pred, secs):
        rep = soc_report(y_eval, pred, s)
        rep["train_seconds"] = secs
        results[name], scores[name] = rep, s

    # --- Không giám sát trên count vector ---
    for name, mk in {
        "PCA-SPE (unsupervised)": lambda: PCAAnomaly(0.95),
        "IsolationForest (unsupervised)": lambda: IsolationForest(n_estimators=300, random_state=seed,
                                                                  n_jobs=-1),
        "LOF (unsupervised)": lambda: LocalOutlierFactor(n_neighbors=20, novelty=True),
    }.items():
        m = mk()
        with Timer() as t:
            m.fit(X_fit)
        sc = m.score if isinstance(m, PCAAnomaly) else (lambda Z, m=m: -m.score_samples(Z))
        thr = threshold_for_fpr(sc(X_val), 0.01)
        s = sc(X_eval)
        record(name, s, (s > thr).astype(int), t.seconds)

    # --- Không giám sát trên chuỗi (DeepLog-style) ---
    ng = NGramNextEvent(h=4)
    with Timer() as t:
        ng.fit(tr_fit)
    thr = threshold_for_fpr(ng.score(tr_val), 0.01)
    s = ng.score(eval_seqs)
    record("N-gram next-event (unsupervised, DeepLog-style)", s, (s > thr).astype(int), t.seconds)

    # --- Có giám sát: dùng nửa 'label' của pool + hdfs_train ---
    X_lab = np.vstack([count_matrix([pool[i] for i in i_lab]), count_matrix(train)])
    y_lab = np.r_[y[i_lab], np.zeros(len(train), int)]
    for name, clf in {
        "LogisticRegression": LogisticRegression(max_iter=3000, class_weight="balanced"),
        "RandomForest": RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=seed,
                                               class_weight="balanced_subsample", min_samples_leaf=2),
    }.items():
        with Timer() as t:
            clf.fit(X_lab, y_lab)
        s = clf.predict_proba(X_eval)[:, 1]
        record(name, s, (s >= 0.5).astype(int), t.seconds)

    # Mức trùng lặp: bao nhiêu phiên bất thường ở eval có chuỗi y hệt trong tập có nhãn
    lab_abn = {pool[i] for i in i_lab if y[i] == 1}
    eval_abn = [s for s, lab in zip(eval_seqs, y_eval) if lab == 1]
    overlap = sum(s in lab_abn for s in eval_abn) / len(eval_abn)

    out = {
        "dataset": {"eval_anomalies_seen_verbatim_in_labelled_set": round(overlap, 4),
                    "train_normal_sessions": len(train), "labelled_sessions_for_supervised": int(len(y_lab)),
                    "eval_sessions": int(len(y_eval)), "eval_anomaly_ratio": round(float(y_eval.mean()), 4)},
        "models": results,
    }
    save_json(out, "log_anomaly_hdfs.json")
    plot_curves(y_eval, scores, "Log anomaly - HDFS (DeepLog benchmark split)", "log_anomaly_curves.png")
    return out
