# EXP06 — Đối chiếu paper và yêu cầu đồ án

Audit đọc các nguồn có sẵn: `paper/TANGO.pdf` (19 trang), bản trích xuất đầy đủ
`data/paper_extracted.txt`, `clustering-paper.md`, `AGENTS.md`, `README.md`,
`configs/paper_protocol.json`, implementation `src/` và các notebook EXP01–EXP05.
Không dùng source thuật toán của tác giả để cài đặt EXP06. Bằng chứng thực thi
được ghi riêng trong result artifacts; audit phương pháp không thay cho kết quả.

## Phạm vi và nguồn tham chiếu

Table 1 gồm wdbc, heartEW, segmentation, semeion, semeionEW, ver2,
synthetic-control, waveform, CongressEW, mfeat-zer, ionosphereEW, banknote,
isolet1234, Leukemia, MNIST (AE), Umist (AE). **Wine và Optdigits không nằm
trong danh sách này**. EXP06 là đánh giá mở rộng, không tái lập trực tiếp
Figure 5/Table 2, và không suy diễn Optdigits là MNIST/mfeat-zer.

| Nguồn paper | Áp dụng vào EXP06 |
|---|---|
| Sections 4.1–4.2, Definitions 1–4, Equations (1)–(6) | Giữ Euclidean KNN, weighted SNN, normalized density, strict higher-density leader, rank weights và typicality. |
| Section 4.3, Algorithm 2 | Density-ascending propagation; phá cạnh khi child typicality ≥ leader typicality. |
| Section 4.4, Definition 5, Equation (7), Algorithm 3/A.2 | Density-weighted inter-sub-cluster similarity, descending Kruskal maximum bottleneck và normalized-cut spectral aggregation. Qualification về scale ở dưới. |
| Section 4.5 | Phân biệt complexity lý thuyết với chi phí thực tế của Python implementation; dense PBSim cần O(q²) memory. |
| Section 5.2 | Featurewise Min-Max, target number of clusters được cung cấp, ARI/NMI/ACC và optimal-hyperparameter benchmark. |
| Table 1, Figure 5/Table 2 | Xác nhận dataset mới và cách trình bày ba external metrics theo phần trăm; số liệu EXP06 lấy từ runs thật. |
| Appendix C.1 | Full k=2,…,100 bước 1 cho TANGO và KNN-SC. |
| Appendix C.2 | Best observed trong search space; giữ configurations không đủ modes và lý do. |
| Appendix C.4 | Timing gốc trên segmentation 154.401 pixels, similarity chạy 20 threads, Windows 11/i7-13700KF/32 GB. Không dùng làm speedup trực tiếp cho EXP06. |
| Appendix C.5 | Xu hướng ổn định theo k là quan sát trên sáu dataset của paper, không phải định lý bảo đảm trên Wine/Optdigits. |
| Appendix C.7.2 | Sparse surrounding region với extreme density discrepancy có thể giữ dependencies sai; chỉ liên hệ khi diagnostics hỗ trợ. |
| Section 6 | Automatic k là future work; Silhouette selection là đánh giá thực dụng bổ sung của EXP06. |

## Mapping với implementation dùng chung

| Thành phần | Module tái sử dụng | Hành vi được giữ |
|---|---|---|
| KNN/SNN | `src/similarity.py` | Nonself Euclidean KNN; OR directed membership; tổng weighted shared neighbors; raw A không normalize. |
| Density/leader/rank | `src/dependency.py` | Sum k similarities lớn nhất rồi chia maximum; leader strict density; one-based rank trong mọi positive-similarity neighbors; global max rank. |
| Typicality/modes | `src/typicality.py` | T=ρ+BᵀT bằng ascending density; không inverse; cut dùng toàn vector T chưa sửa. |
| PBSim | `src/path_similarity.py` | Strongest parallel cross edge; endpoint density product; descending Kruskal; disconnected pairs bằng 0, diagonal bằng 0. |
| Aggregation/labels | `src/model.py` | Spectral trên q sub-clusters, rồi propagate point labels; q<C báo lỗi, q=C dùng trực tiếp sub-clusters. |
| External metrics | `src/metrics.py` | ARI, arithmetic-mean NMI và rectangular Hungarian ACC; EXP06 bổ sung quy tắc ACC không match noise. |
| Paper baseline | `src/baselines.py` | KNN-SC có adapter thực thi; sklearn n_neighbors bao gồm self là quyết định implementation đã ghi nhận. |
| Provenance/storage | `src/experiment_store.py` | JSON an toàn, source/content hashing, environment metadata, lock và kiểm tra output hashes. |

Tie policy theo point index, seed 42, spectral ARPACK/K-means với n_init=20 và
NMI arithmetic là implementation decisions; paper không mô tả đủ để nhận chúng
trùng từng byte với phần mềm tác giả.

## Qualification về Definition 1 và Definition 5

Definition 1 là tổng nhiều contributions nên A và density-weighted cross C có
thể vượt 1. Definition 5 đặt intra-sub-cluster C=1 và gọi đây là maximum
connectivity; Appendix A.2 lại contract sub-clusters như các vertex. Khi cross
weight vượt 1, literal point-level max-min path có thể bị chặn bởi intra edge 1,
trong khi contracted path có thể vượt 1. Hai cách diễn đạt không luôn tương đương.

EXP06 giữ **default raw contracted Algorithm 3/Appendix A.2** đã dùng trước đó;
không âm thầm thay thành formulation chuẩn hóa của EXP05. Không sửa core hay
diễn giải kết quả EXP01–EXP05 là đã chạy với formulation khác. Xem phản ví dụ và
giải thích sâu hơn ở `docs/exp05_paper_audit.md` và `docs/implementation_notes.md`.
Lọc cross edges bằng sub-cluster membership, giữ cạnh có weight đúng 1; không
copy literal `C!=1` để xóa một cross edge hợp lệ.

## Thiết kế bổ sung của EXP06

Wine dùng sklearn Wine recognition tương ứng UCI (178×13, class counts
59/71/48). Full Optdigits ghép `.tra` (3.823) trước `.tes` (1.797), tổng 5.620×64.
Sample IDs giữ split/row; toàn bộ 64 features gốc đi qua featurewise Min-Max.
Không AE, PCA input, supervised feature selection, cân bằng lớp, xóa duplicates
hay thêm graph edges để tránh warning. Labels chỉ phục vụ mô tả/evaluation.

Minimum benchmark gồm TANGO, KNN-SC, K-means, DBSCAN và Agglomerative. Chín
specialized baselines khác trong `src/baselines.py` chưa có executable adapter
đã xác minh; không đặt tên thuật toán paper cho surrogate. Các standard baselines
dùng scikit-learn, được phân biệt với TANGO tự cài đặt. DBSCAN không bị ép C.

Protocol B chọn Silhouette với known C, không nhận pointwise ground truth;
lưu khóa B trước external evaluation. Protocol A chọn ARI rồi NMI, ACC và
thứ tự cố định, báo cả ba metrics từ cùng candidate. ARI selection/tie rule,
Silhouette sampling tối đa 2.000 observations với seed 42, DBSCAN coverage≥90%,
eps quantiles và two-stage repeated evaluation là quyết định nhóm, không phải
công thức của paper. Cùng eligibility cho DBSCAN ở cả protocols. ARI/NMI
giữ noise như một predicted group; ACC không match noise, denominator vẫn là n.

Stage 1 seed 42; Stage 2 khóa configurations và dùng seeds 42,123,2025,2026,3407
cho thuật toán stochastic. Không chọn seed tốt nhất, không chọn lại k từ repeated
metrics; deterministic algorithms không bị chạy lặp để tạo std giả. Variability
qua seeds trên cùng observations không phải uncertainty trên quần thể dữ liệu.

## Đối chiếu yêu cầu đồ án và giới hạn bằng chứng

`clustering-paper.md` yêu cầu implementation độc lập, thực nghiệm trên dataset
mới kèm phân tích, ít nhất ba clustering metrics, reproducibility, W&B và
report IEEE với captions. EXP06 cung cấp cấu trúc cho các yêu cầu này; fulfillment
thực tế phải đọc cùng execution records, completion counts và final artifacts.
Notebook dùng `.ipynb` + Colab theo cấu hình nền tảng của project; reusable code
vẫn là Python. Không xóa hoặc ghi đè kết quả EXP01–EXP05.

Không dùng hai dataset để tuyên bố statistical superiority bằng Friedman/Nemenyi.
Known C, oracle label-informed selection, finite grids, budget khác nhau giữa
baseline, natural clusters khác ground-truth classes, Silhouette geometry bias
và phần cứng/runtime là giới hạn cần giữ trong báo cáo. Không có execution evidence
thì ghi pending; local fresh-kernel Run All khác hosted Colab; offline W&B khác synced.

Nguồn dataset: [UCI Wine](https://archive.ics.uci.edu/dataset/109/wine),
[UCI Optdigits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits),
[sklearn load_wine](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_wine.html).

Nguồn baseline là scikit-learn, không phải implementation TANGO của tác giả:
[KMeans](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html),
[DBSCAN](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.DBSCAN.html),
[AgglomerativeClustering](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.AgglomerativeClustering.html),
[SpectralClustering](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.SpectralClustering.html)
cho KNN-SC. Các trang stable là tài liệu tham khảo; numerical package versions
thực sự được pin trong `requirements-colab.txt` và ghi lại trong từng environment.
