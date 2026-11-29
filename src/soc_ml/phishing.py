"""Use case 3 - Phát hiện URL phishing.

Bối cảnh SOC: triage URL trong email bị người dùng báo cáo, log proxy/DNS.
Dataset Vrbančič et al. (2020) gồm 111 đặc trưng trích từ URL, domain,
thư mục, file, tham số và một số tra cứu bên ngoài (WHOIS, DNS, TLS...).

Thí nghiệm thêm một biến thể "lexical only" chỉ dùng đặc trưng tính được
từ chuỗi URL (không cần tra cứu mạng) - rẻ, nhanh, phù hợp chạy inline
trên proxy; đổi lại kém chính xác hơn.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .common import Timer, plot_curves, save_json
from .metrics import soc_report

LEXICAL_PREFIXES = ("qty_", "length_", "email_in_url", "server_client_domain", "tld_present",
                    "domain_in_ip")
# Đặc trưng cần tra cứu bên ngoài (DNS/WHOIS/TLS/search engine...)
EXTERNAL = ["time_response", "domain_spf", "asn_ip", "time_domain_activation",
            "time_domain_expiration", "qty_ip_resolved", "qty_nameservers", "qty_mx_servers",
            "ttl_hostname", "tls_ssl_certificate", "qty_redirects", "url_google_index",
            "domain_google_index", "url_shortened"]


def load(data_dir):
    df = pd.read_csv(f"{data_dir}/phishing_small.csv").drop_duplicates()
    y = df.pop("phishing").values
    return df, y


def run(data_dir: str, seed: int = 42) -> dict:
    X, y = load(data_dir)
    lexical = [c for c in X.columns if c.startswith(LEXICAL_PREFIXES) and c not in EXTERNAL]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=seed)

    def models():
        return {
            "LogisticRegression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
            "RandomForest": RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=seed),
            "LightGBM": LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=63,
                                       random_state=seed, verbose=-1),
        }

    results, scores, importances = {}, {}, {}
    for feat_name, cols in (("all", list(X.columns)), ("lexical-only", lexical)):
        for name, clf in models().items():
            key = f"{name} [{feat_name}]"
            with Timer() as t:
                clf.fit(Xtr[cols], ytr)
            s = clf.predict_proba(Xte[cols])[:, 1]
            rep = soc_report(yte, (s >= 0.5).astype(int), s)
            rep["train_seconds"] = t.seconds
            results[key], scores[key] = rep, s
            if name == "LightGBM":
                imp = pd.Series(clf.booster_.feature_importance("gain"), index=cols)
                importances[feat_name] = (imp / imp.sum()).sort_values(ascending=False).head(10).round(4).to_dict()

    out = {
        "dataset": {"rows_after_dedup": int(len(y)), "features_all": X.shape[1],
                    "features_lexical": len(lexical), "phishing_ratio": round(float(np.mean(y)), 4)},
        "models": results,
        "top_features_lightgbm_gain": importances,
    }
    save_json(out, "phishing_url.json")
    plot_curves(yte, scores, "Phishing URL detection", "phishing_curves.png")
    return out
