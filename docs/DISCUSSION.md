# Thảo luận: Áp dụng Machine Learning cho phân tích SOC

Tài liệu này tổng hợp kết quả thực nghiệm trong repo này, giải thích vì sao chọn các mô hình, kết quả nói lên điều gì và các đánh đổi khi đưa vào vận hành SOC thực tế. Toàn bộ số liệu dưới đây được tái tạo bằng `python run_all.py --data data` (seed 42), kết quả gốc nằm trong `results/*.json`.

## 1. Bài toán và cách chọn mô hình

Một SOC có ba nguồn việc lặp lại lớn mà ML giúp được nhiều nhất:

| Use case SOC | Nguồn dữ liệu thật | Dataset công khai dùng ở đây | Họ mô hình |
|---|---|---|---|
| Phát hiện xâm nhập mạng, ưu tiên cảnh báo NIDS | NetFlow, Zeek conn.log, firewall | NSL-KDD (Tavallaee et al., 2009) | Có giám sát: Logistic Regression, Random Forest, LightGBM. Không giám sát: Isolation Forest |
| Phát hiện bất thường trong log hệ thống | Syslog, log ứng dụng, Windows Event | HDFS, bộ chia của DeepLog (Du et al., CCS 2017) | Không giám sát: PCA-SPE (Xu et al., SOSP 2009), Isolation Forest, LOF, n-gram dự đoán event kế tiếp (ý tưởng DeepLog). Có giám sát: LR, RF |
| Triage URL phishing | Email người dùng báo cáo, proxy, DNS | Vrbančič et al. (2020), 111 đặc trưng URL | LR, RF, LightGBM, chạy với đủ đặc trưng và chỉ đặc trưng lexical |

Tiêu chí chọn mô hình: (1) chạy được trên CPU trong vài giây, vì SOC thường không có GPU sẵn cho pipeline detection; (2) có cách giải thích được cho analyst (feature importance, phần dư PCA, event "bất ngờ"); (3) bao phủ cả hai tình huống thực tế là **có nhãn** (từ ticket/incident cũ) và **không có nhãn** (phổ biến hơn nhiều).

## 2. Chỉ số đánh giá theo góc nhìn SOC

Accuracy gần như vô nghĩa với SOC vì dữ liệu mất cân bằng rất mạnh. Repo báo cáo thêm (xem `src/soc_ml/metrics.py`):

- **FPR**: tỉ lệ cảnh báo giả. Với 1 triệu sự kiện/ngày, FPR 1% nghĩa là 10.000 cảnh báo giả/ngày, vượt xa sức của một ca trực.
- **Recall@FPR=1%**: bắt được bao nhiêu tấn công nếu ngân sách cảnh báo giả bị khóa ở 1%. Đây là chỉ số nên dùng để so mô hình khi chọn ngưỡng.
- **Precision@k**: trong k cảnh báo điểm cao nhất (số analyst kịp xem trong ca), bao nhiêu là thật. Cách này biến mô hình thành **hàng đợi ưu tiên** thay vì bộ lọc nhị phân.
- **PR-AUC** ổn định hơn ROC-AUC khi lớp dương hiếm.

Với mô hình không giám sát, ngưỡng được đặt bằng cách lấy quantile điểm trên **dữ liệu bình thường đã giữ lại** (`threshold_for_fpr`), là thứ SOC luôn có, không cần nhãn tấn công.

## 3. Kết quả

### 3.1 NIDS trên NSL-KDD

Train 125.973 kết nối, test 22.544 (KDDTest+, 56,9% là tấn công, trong đó **3.750 dòng thuộc 17 loại tấn công không hề có trong tập train**).

| Mô hình | Precision | Recall | F1 | FPR | PR-AUC | Recall@FPR 1% | Recall tấn công đã biết | Recall tấn công mới |
|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0,915 | 0,621 | 0,740 | 7,7% | 0,861 | 0,373 | 0,713 | 0,396 |
| Random Forest | 0,969 | 0,625 | 0,760 | 2,7% | 0,965 | 0,454 | 0,769 | 0,277 |
| LightGBM | 0,967 | 0,632 | **0,764** | 2,9% | **0,966** | 0,433 | 0,763 | 0,314 |
| Isolation Forest (không giám sát) | **0,977** | 0,616 | 0,756 | **2,0%** | 0,954 | **0,538** | 0,627 | **0,590** |

Recall theo nhóm tấn công (ngưỡng mặc định):

| Mô hình | DoS | Probe | R2L | U2R |
|---|---|---|---|---|
| LightGBM | 0,84 | 0,70 | 0,06 | 0,24 |
| Isolation Forest | 0,75 | **0,91** | 0,05 | 0,16 |

![NIDS](../results/figures/nids_curves.png)

Nhận xét:

1. **Mô hình có giám sát giỏi bắt cái nó đã thấy, kém với cái mới.** LightGBM/RF đạt khoảng 0,77 recall trên loại tấn công đã biết nhưng chỉ 0,28 đến 0,31 trên loại mới. Isolation Forest, vốn chỉ học "thế nào là bình thường", bắt được 0,59 tấn công mới, gần gấp đôi. Đây là lập luận chính để SOC luôn chạy song song một lớp anomaly detection bên cạnh signature và mô hình có giám sát.
2. **R2L và U2R gần như vô hình** với mọi mô hình (recall dưới 0,25). Các tấn công này (đoán mật khẩu, leo thang đặc quyền) trông giống traffic hợp lệ ở tầng kết nối. Muốn bắt cần dữ liệu tầng host/ứng dụng (log xác thực, EDR), không phải thêm mô hình mạnh hơn trên cùng đặc trưng.
3. **Recall khoảng 0,62 ở ngưỡng 0,5 là con số dễ gây hiểu lầm**: ngưỡng 0,5 không được hiệu chỉnh cho phân phối test có nhiều tấn công mới. Khi dùng như hàng đợi ưu tiên thì precision@1000 của LightGBM/RF/IF đều khoảng 0,99, tức 1.000 cảnh báo đầu tiên analyst mở ra gần như đều là thật.
4. Logistic Regression thua rõ (FPR 7,7%), cho thấy quan hệ phi tuyến giữa các đặc trưng (vd `service` x `flag` x `count`) quan trọng.

### 3.2 Phát hiện bất thường trong log HDFS

Mô hình không giám sát chỉ thấy 4.855 phiên bình thường. Tập đánh giá là 285.102 phiên (2,95% bất thường), dùng chung cho mọi mô hình. Nửa còn lại của pool test (289.957 phiên có nhãn) chỉ dùng cho mô hình có giám sát.

| Mô hình | Precision | Recall | F1 | FPR | PR-AUC | Cảnh báo giả (FP) | Bỏ sót (FN) |
|---|---|---|---|---|---|---|---|
| PCA-SPE (không giám sát) | 0,762 | 0,927 | 0,836 | 0,88% | 0,966 | 2.438 | 617 |
| Isolation Forest (không giám sát) | 0,369 | 0,011 | 0,021 | 0,06% | 0,053 | 154 | 8.329 |
| LOF (không giám sát) | 0,778 | **0,969** | **0,863** | 0,84% | 0,942 | 2.326 | 258 |
| N-gram next-event (không giám sát, kiểu DeepLog) | 0,760 | 0,803 | 0,780 | 0,77% | 0,860 | 2.139 | 1.663 |
| Logistic Regression (có giám sát) | 0,958 | 0,999 | 0,978 | 0,13% | 0,992 | 369 | 9 |
| Random Forest (có giám sát) | **0,996** | **0,999** | **0,998** | **0,01%** | **0,999** | 32 | 6 |

![Logs](../results/figures/log_anomaly_curves.png)

Nhận xét:

1. **Không cần nhãn vẫn bắt được trên 90% phiên bất thường** với PCA-SPE và LOF, huấn luyện chưa tới 0,1 giây trên CPU. Điều kiện là log đã được parse thành template (Drain, Spell...) và gom đúng theo phiên. Bước parse và gom phiên quan trọng hơn chọn thuật toán.
2. **Isolation Forest thất bại hoàn toàn ở đây** (PR-AUC 0,05), trái ngược với NIDS. Lý do: bất thường trong HDFS chủ yếu là *thiếu* một event (vd thiếu bước xác nhận ghi block), tức tổ hợp đếm lạ chứ không phải giá trị cực đoan. IF cô lập điểm bằng cách cắt ngẫu nhiên từng trục nên nhạy với giá trị cực đoan, không nhạy với tổ hợp lạ. PCA-SPE (phần dư ngoài không gian con tương quan) và LOF (mật độ lân cận) thì nhạy. Bài học: **không có mô hình anomaly "mặc định"**, phải chọn theo hình dạng của bất thường.
3. **Mô hình có giám sát gần như hoàn hảo, nhưng con số này lạc quan quá mức.** 77% phiên bất thường trong tập đánh giá có chuỗi event *giống y hệt* một phiên trong tập có nhãn (`eval_anomalies_seen_verbatim_in_labelled_set = 0,77`). Mô hình chủ yếu đang "nhớ" các mẫu lỗi đã biết. Trong vận hành, kiểu lỗi/tấn công mới sẽ không có sẵn, giống bài học ở NSL-KDD.
4. Bản n-gram kiểu DeepLog kém PCA/LOF trên HDFS vì bất thường ở đây là phiên bị cắt ngang hoặc thiếu event, mà điểm "event bất ngờ nhất" bắt chưa tốt. Ưu điểm của nó là **chỉ ra đúng vị trí** event lạ trong chuỗi, rất có ích cho analyst khi điều tra. Bản LSTM thật của DeepLog sẽ tốt hơn nhưng cần GPU/PyTorch và phức tạp hơn khi vận hành.
5. FPR khoảng 0,8% của các mô hình không giám sát nghĩa là khoảng 2.300 phiên bị gắn cờ sai trên 285k phiên. Trong thực tế nên **gom cảnh báo theo template/host** trước khi đẩy lên analyst, hoặc dùng làm tín hiệu làm giàu (enrichment) cho rule thay vì cảnh báo độc lập.

### 3.3 Triage URL phishing

57.405 URL sau khi bỏ trùng (53% phishing). "lexical-only" chỉ dùng 93 đặc trưng tính được từ chính chuỗi URL, không cần tra cứu DNS/WHOIS/TLS.

| Mô hình | Đặc trưng | Precision | Recall | F1 | FPR | PR-AUC | Recall@FPR 1% |
|---|---|---|---|---|---|---|---|
| Logistic Regression | đầy đủ (111) | 0,893 | 0,915 | 0,904 | 12,4% | 0,963 | 0,552 |
| Random Forest | đầy đủ | 0,952 | 0,963 | 0,957 | 5,6% | 0,993 | 0,860 |
| LightGBM | đầy đủ | **0,960** | 0,961 | **0,960** | **4,6%** | **0,994** | **0,868** |
| Logistic Regression | lexical | 0,846 | 0,876 | 0,861 | 18,2% | 0,942 | 0,486 |
| Random Forest | lexical | 0,914 | 0,884 | 0,899 | 9,4% | 0,960 | 0,493 |
| LightGBM | lexical | 0,915 | 0,888 | 0,901 | 9,3% | 0,969 | 0,639 |

Đặc trưng quan trọng nhất của LightGBM (theo gain): `directory_length` (41%), `time_domain_activation` (16%, tuổi domain), `qty_slash_url`, `asn_ip`, `length_url`, `ttl_hostname`.

![Phishing](../results/figures/phishing_curves.png)

Nhận xét:

1. **Đặc trưng tra cứu ngoài (tuổi domain, ASN, TTL) đáng giá**: thêm chúng nâng recall@FPR 1% từ 0,64 lên 0,87. Đổi lại phải gọi WHOIS/DNS cho mỗi URL, chậm và có thể làm lộ việc điều tra với kẻ tấn công. Gợi ý kiến trúc hai tầng: mô hình lexical chạy inline trên proxy/mail gateway (rẻ, nhanh), chỉ URL có điểm trung bình trở lên mới được làm giàu bằng tra cứu ngoài và chấm lại bằng mô hình đầy đủ.
2. **Cẩn thận dataset bias**: `directory_length` chiếm 41% gain vì trong dataset, URL hợp lệ thường chỉ là trang chủ (không có đường dẫn) còn URL phishing thường có đường dẫn sâu. Trên traffic thật, người dùng truy cập rất nhiều URL hợp lệ có đường dẫn dài, nên FPR thực tế sẽ cao hơn con số ở đây. Bắt buộc phải đánh giá lại trên log proxy của chính tổ chức trước khi triển khai.
3. FPR 4,6% vẫn quá cao nếu dùng để **chặn tự động**. Mô hình phù hợp hơn cho việc **xếp hạng email bị báo cáo** trong hàng đợi triage: analyst xử lý các URL điểm cao trước.

## 4. Tổng hợp đánh đổi

| Tiêu chí | Có giám sát (RF, LightGBM) | Không giám sát (IF, LOF, PCA, n-gram) |
|---|---|---|
| Cần nhãn | Có, nhiều và sạch | Không, chỉ cần dữ liệu "bình thường" |
| Tấn công đã biết | Rất tốt | Tốt vừa |
| Tấn công/lỗi mới | Kém (NSL-KDD: 0,28 đến 0,31 recall) | Tốt hơn rõ (IF: 0,59) |
| Cảnh báo giả | Thấp | Cao hơn, phải gom/làm giàu |
| Giải thích | Feature importance, SHAP | Phần dư, event bất ngờ, khoảng cách lân cận |
| Rủi ro chính | Học thuộc dataset, drift khi traffic thay đổi | Chọn sai mô hình cho hình dạng bất thường (IF trên HDFS) |

Trong ba họ có giám sát, **LightGBM là lựa chọn mặc định hợp lý**: chính xác ngang hoặc hơn Random Forest, train nhanh hơn, xử lý dữ liệu dạng bảng tốt và dễ export. Logistic Regression chỉ nên dùng làm baseline hoặc khi yêu cầu giải thích tuyến tính là bắt buộc.

## 5. Khuyến nghị triển khai trong SOC

1. **Dùng ML để xếp hạng, không để thay rule.** Đưa điểm rủi ro vào SIEM/SOAR như một trường để sắp xếp hàng đợi; đo bằng precision@k theo năng lực ca trực.
2. **Kết hợp hai lớp**: mô hình có giám sát cho các mẫu tấn công đã biết, cộng anomaly detection để bắt cái mới; cảnh báo nào được cả hai lớp gắn cờ thì đẩy độ ưu tiên lên cao nhất.
3. **Đặt ngưỡng theo ngân sách cảnh báo** (vd FPR 0,1% đến 1%) trên dữ liệu bình thường gần nhất của chính tổ chức, và hiệu chỉnh lại định kỳ.
4. **Vòng phản hồi nhãn**: kết luận của analyst (true/false positive) phải được ghi về để train lại mô hình có giám sát; đây là nguồn nhãn rẻ nhất của SOC.
5. **Giám sát drift**: theo dõi phân phối điểm và tỉ lệ cảnh báo mỗi ngày; drift lớn thường là do thay đổi hạ tầng (thêm dịch vụ, đổi log format) chứ không phải tấn công.
6. **Đánh giá theo thời gian** (train trên quá khứ, test trên tương lai) thay vì chia ngẫu nhiên, để tránh lạc quan quá mức như kết quả có giám sát trên HDFS.

## 6. Giới hạn của thí nghiệm

- NSL-KDD dựa trên traffic mô phỏng năm 1998 và không đại diện cho mạng hiện đại (TLS, cloud, East-West traffic). Nên kiểm chứng lại trên CIC-IDS2017/2018 hoặc UNSW-NB15, hay tốt nhất là NetFlow của tổ chức.
- Dataset phishing có bias thu thập (xem 3.3), và đặc trưng ngoài được đo tại thời điểm thu thập.
- Chưa tinh chỉnh siêu tham số (dùng giá trị phổ biến), chưa chạy nhiều seed để có khoảng tin cậy.
- Chưa thử mô hình deep learning (LSTM DeepLog, autoencoder, Transformer cho log). Lý do: mục tiêu là các mô hình chạy CPU, dễ vận hành; đây là hướng mở rộng tiếp theo.

## Tài liệu tham khảo

- Tavallaee, M., Bagheri, E., Lu, W., Ghorbani, A. (2009). *A detailed analysis of the KDD CUP 99 data set.* IEEE CISDA.
- Xu, W., Huang, L., Fox, A., Patterson, D., Jordan, M. (2009). *Detecting large-scale system problems by mining console logs.* SOSP.
- Du, M., Li, F., Zheng, G., Srikumar, V. (2017). *DeepLog: Anomaly detection and diagnosis from system logs through deep learning.* ACM CCS.
- He, S., Zhu, J., He, P., Lyu, M. (2016). *Experience report: System log analysis for anomaly detection.* ISSRE (loglizer).
- Vrbančič, G., Fister, I., Podgorelec, V. (2020). *Datasets for phishing websites detection.* Data in Brief, 33.
- Liu, F. T., Ting, K. M., Zhou, Z.-H. (2008). *Isolation Forest.* ICDM.
- Breunig, M. et al. (2000). *LOF: Identifying density-based local outliers.* SIGMOD.
- Ke, G. et al. (2017). *LightGBM: A highly efficient gradient boosting decision tree.* NeurIPS.
