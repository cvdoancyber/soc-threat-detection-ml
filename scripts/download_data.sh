#!/usr/bin/env bash
# Tải các dataset công khai dùng trong repo vào ./data
set -euo pipefail
DATA_DIR="${1:-data}"
mkdir -p "$DATA_DIR"
cd "$DATA_DIR"

fetch() { [ -s "$2" ] && echo "skip $2" || { echo "get  $2"; curl -fsSL -o "$2" "$1"; }; }

# 1) NSL-KDD (Tavallaee et al., 2009) - phát hiện xâm nhập mạng
fetch "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain%2B.txt" "KDDTrain+.txt"
fetch "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest%2B.txt"  "KDDTest+.txt"

# 2) HDFS log, đã parse thành chuỗi event theo block (bộ benchmark DeepLog, Du et al. CCS 2017; dữ liệu gốc Xu et al. SOSP 2009 / loghub)
mkdir -p hdfs_seq
for f in hdfs_train hdfs_test_normal hdfs_test_abnormal; do
  fetch "https://raw.githubusercontent.com/donglee-afar/logdeep/master/data/hdfs/$f" "hdfs_seq/$f"
done

# 3) Phishing URL dataset (Vrbančič et al., 2020, Data in Brief)
fetch "https://raw.githubusercontent.com/GregaVrbancic/Phishing-Dataset/master/dataset_small.csv" "phishing_small.csv"
