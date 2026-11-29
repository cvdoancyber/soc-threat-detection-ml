# SOC Threat Detection ML

Áp dụng các mô hình Machine Learning vào ba bài toán thường gặp trong Security Operations Center, trên dataset công khai, đánh giá bằng chỉ số vận hành SOC (FPR, recall ở ngân sách cảnh báo giả cố định, precision@k).

| Use case | Dataset | Mô hình |
|---|---|---|
| Phát hiện xâm nhập mạng (NIDS) | NSL-KDD | Logistic Regression, Random Forest, LightGBM, Isolation Forest |
| Bất thường trong log hệ thống | HDFS (bộ chia DeepLog) | PCA-SPE, Isolation Forest, LOF, n-gram next-event (kiểu DeepLog), LR, RF |
| Triage URL phishing | Vrbančič et al. 2020 | LR, Random Forest, LightGBM (đủ đặc trưng / chỉ lexical) |

Phân tích kết quả và đánh đổi: **[docs/DISCUSSION.md](docs/DISCUSSION.md)**. Bảng kết quả nhanh: [results/summary.md](results/summary.md).

## Chạy lại

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
./scripts/download_data.sh data        # khoảng 75 MB
python run_all.py --data data          # khoảng 2-3 phút trên CPU 4 nhân
python -m pytest                       # test cho các hàm metric
```

Chạy riêng một use case: `python run_all.py --data data --only nids|logs|phishing`.

## Cấu trúc

```
soc-threat-detection-ml/
├── run_all.py               # chạy thí nghiệm, in bảng markdown
├── scripts/download_data.sh # tải dataset công khai
├── src/soc_ml/
│   ├── metrics.py           # recall@FPR, precision@k, ngưỡng theo FPR
│   ├── nids.py              # use case 1
│   ├── log_anomaly.py       # use case 2
│   ├── phishing.py          # use case 3
│   └── common.py            # lưu JSON, vẽ ROC/PR
├── results/                 # JSON kết quả + hình
├── docs/DISCUSSION.md       # thảo luận
└── tests/
```

## Tác giả

ChuVanDoan
