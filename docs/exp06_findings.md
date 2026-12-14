# EXP06 — Phân tích kết quả thực tế

Phân tích dựa trên full artifacts trong `results/exp06/full/`, không dùng smoke
làm benchmark. Đã chạy đủ 434 search configurations và 40 repeat runs:
448 completed, 26 invalid do q<C, không failed/pending. Verifier kiểm tra 474
checkpoint và tính lại internal metrics cho toàn bộ 448 completed partitions,
cùng external metrics, preprocessing, sampling, plan và selections.

## Kết quả TANGO và so sánh baseline — RQ1/RQ2

Bảng 1. Cấu hình TANGO đã khóa; mean của năm seeds, external metrics theo %.
SD hiển thị 0.00 ở độ chính xác hai chữ số cho cả bốn hàng; raw CSV giữ các
sai số floating point cỡ 10⁻¹⁶. A là oracle label-informed; B là label-free
hyperparameter selection với known cluster count. Đây không phải held-out test.

| Dataset | Protocol | k | ARI | NMI | ACC | Silhouette | Modes |
|---|---|---:|---:|---:|---:|---:|---:|
| Wine | A | 47 | 91.49 | 89.26 | 97.19 | 0.300955 | 3 |
| Wine | B | 56 | 88.37 | 86.50 | 96.07 | 0.301637 | 3 |
| Optdigits | A | 24 | 88.87 | 91.13 | 94.43 | 0.166569 | 95 |
| Optdigits | B | 73 | 83.22 | 88.12 | 88.90 | 0.167125 | 33 |

TANGO có chất lượng cao trên hai datasets ngoài Table1, nhưng không đứng đầu
mọi trường hợp. Trên Wine, Ward đạt ARI93.10/NMI90.86/ACC97.75, tốt hơn TANGO
ở cả A/B. TANGO và KNN-SC có cùng ba external metrics ở từng protocol; chỉ số
bằng nhau không tự chứng minh partitions giống nhau. K-means đạt mean
ARI86.26±0.82 qua năm seeds: một baseline đơn giản vẫn khá cạnh tranh.
Không có bằng chứng rằng Wine cần một thuật toán phức tạp để đạt kết quả tốt.

Trên Optdigits, TANGO tốt nhất trong năm phương pháp đã chạy theo cả ba
external metrics, cho cả A và B. Với A, KNN-SC k12 đạt ARI86.70/NMI91.11/
ACC92.37; TANGO hơn khoảng 2.17 ARI points và 2.06 ACC points, nhưng NMI
chỉ hơn khoảng 0.013 point. Chênh lệch NMI rất nhỏ, không nên diễn giải thành
một ưu thế thực tế lớn. Với B, TANGO hơn KNN-SC k100 khoảng 4.96 ARI points
trong repeated evaluation. Đây là so sánh mô tả trên hai datasets, không phải
bằng chứng statistical superiority phổ quát.

Wine DBSCAN đã chạy đủ 15 candidates nhưng không candidate nào đồng thời đạt
coverage≥90%, ít nhất hai non-noise clusters và Silhouette hợp lệ. Vì vậy không
có hàng selected score ở cả A/B; không gán score0 và không tự mở rộng grid sau
khi xem kết quả. Trên Optdigits, DBSCAN B chọn hai clusters, ARI khoảng0.01%,
dù coverage98.36%. Kết luận này chỉ áp dụng grid đã cố định, không chứng minh
DBSCAN luôn kém trên các datasets này.

## Đặc điểm dữ liệu và trường hợp không phù hợp — RQ3

Wine giữ đủ 13 chemical features có thang đo khác nhau; Min-Max tránh để
feature có trị số lớn áp đảo Euclidean distance chỉ do đơn vị đo. Đây là lý do
thiết kế, chưa phải ablation chứng minh normalization tạo mức cải thiện cụ thể.
Optdigits giữ đủ 64 pixel features, hai cột hằng0/39 và toàn5.620 rows. Không
dataset nào có duplicate feature vectors. EDA/PCA chỉ mô tả, không làm input
clustering hoặc thay grid. Không thể quy toàn bộ khác biệt chất lượng/runtime
cho n hoặc d vì phân phối, density, hình dạng và số lớp đều khác.

Optdigits cho thấy cụ thể sự trộn lớp8/9: tỷ lệ các cặp cross-class8–9 cùng
cluster là23.51% ở A và65.34% ở B. Đây là tỷ lệ cặp, không phải tỷ lệ ảnh sai.
Hungarian matching gán406/562 ảnh lớp9 đúng class-matched group ở A (72.24%),
nhưng chỉ139/562 ở B (24.73%). Những con số này mô tả disagreement giữa
partition và nhãn, không phải lỗi của một supervised classifier. Các ảnh
đại diện được chọn sau clustering trong figures07, không dùng để tune k.

Purity theo independent-majority labels của sub-clusters là97.74% ở A và
96.83% ở B, trong khi final Hungarian ACC là94.43%/88.90%. Purity là một upper
bound cho partition chỉ được gộp tiếp; không phải ACC đo bằng Hungarian và
không thể dùng như score baseline. Gap cho thấy mode partition và bước gộp
đều đáng khảo sát thêm, nhưng không tách riêng được lỗi của PBSim, spectral
aggregation hay một cơ chế density cụ thể. Không tự gán mọi failure cho C.7.2.

## Độ nhạy k — RQ4

Wine có73/99 k hợp lệ;26 k còn lại chỉ tìm được một hoặc hai modes cho C3.
Đặc biệt, tăng k không bảo đảm mode count giảm đơn điệu hoặc quality ổn định:
các k82/90 vẫn có partition cuối nhưng ARI thấp, trong khi nhiều k lân cận
invalid. Trong các k≥50 có score, ARI trải45.17–91.49%. Vùng35–55 nằm trong
2 percentage points của best ARI, nhưng điều đó không kéo dài đến toàn vùng
k lớn. Figure03 hiển thị invalids bằng gaps, không thay bằng score0.

Optdigits có99/99 k hợp lệ; ở k≥50, ARI vẫn dao động74.66–87.70%. Vùng32–39
nằm trong2 points của best observed ARI; một số k rời rạc khác cũng đạt mức
này. Không quan sát được bảo đảm ổn định khi k tăng trên toàn dãy. Đây là
đánh giá descriptive từ single-seed sweep, không có confidence bands hay
multi-seed sweep giả. C.5 là xu hướng thực nghiệm của paper, không phải định lý.

## Chọn hyperparameter không dùng pointwise labels — RQ5

B chọn k khác A trên cả hai datasets. ARI gap A−B là3.1170 points trên Wine
và5.6528 points trên Optdigits, giống nhau giữa selection stage và repeated
means ở độ chính xác hiện tại. Silhouette chỉ tăng khoảng0.000682 và0.000556
tương ứng. Tăng internal score nhỏ vẫn có thể đi cùng giảm external quality
đáng chú ý. Với Optdigits, Silhouette là estimated score từ cùng2.000 indices;
chưa đo uncertainty do thay sampling seed, nên không coi ranking gần nhau là
chắc chắn bền vững. Dù B vẫn cho TANGO chất lượng khá, nó chưa thay thế được
oracle và không chứng minh một phương pháp tự động chọn k mới.

B vẫn được cung cấp C cho TANGO/KNN-SC/K-means/Agglomerative. DBSCAN không
bị ép về C. Cần giữ đúng tên known-cluster-count protocol, tránh tuyên bố
pipeline hoàn toàn không có thông tin về cấu trúc lớp.

## Modes, compression và tính toán — RQ6

Wine A/B đều có q=C=3, nên final partition chính là mode-centered sub-clusters,
không cần spectral merging. Có hai original roots và một dependency bị cắt.
Điều này cũng giải thích vì sao thay seed không tạo variation ở Wine TANGO:
nhánh thực thi này không dùng stochastic spectral aggregation. SD0 không phải
bằng chứng ổn định trên mọi datasets hay mọi k.

Optdigits A có76 original roots cộng19 cuts thành95 modes; B có23 roots cộng10
cuts thành33 modes. Vertex reduction lần lượt98.31% và99.41%. B thu gọn mạnh
hơn nhưng external quality thấp hơn. Hai k đồng thời thay density/dependencies/
typicality/affinity, nên không thể kết luận compression tự gây giảm chất lượng.

Trên các completed TANGO fits dùng được cho timing, similarity chiếm khoảng
93.3% tổng model time ở Wine và97.5% ở Optdigits. Mean tương ứng khoảng0.267s
(73 Wine fits) và18.157s (97 Optdigits fits dùng được). Stage hiện có gộp KNN
với SNN; không tự tạo số đo riêng chưa instrument. Peak memory giữNA.

Hai Optdigits fits k87/88 đi qua gián đoạn tool host, wall times gốc10824.57s
và18454.50s. Chúng vẫn được giữ nguyên trong checkpoints, all_runs và raw time
totals; chỉ loại hai ID đã ghi ở `runtime_events.json` khỏi so sánh tốc độ và
stage averages. Quyết định annotation được ghi trước khi chọn hai protocols.
Không biến tổng timing của97 fits thành chi phí đầy đủ của99 fits. Các jobs
khác cũng chạy trên máy; đây không phải benchmark hardware được cô lập.
Không suy speedup so với C.4, không kiểm chứng complexity tiệm cận bằng hai n.

## Khả năng tái lập và giới hạn kết luận

Seeds42/123/2025/2026/3407 là repeated evaluation của cấu hình đã khóa, không
phải full multi-seed search. Stage1 observation seed42 được tái sử dụng một lần;
không chọn seed tốt nhất. Variability qua seeds không đại diện population
uncertainty. Ward/DBSCAN deterministic chỉ có một observation, SD=NA.

Implementation giữ raw contracted Algorithm3/A.2 và qualification về scale
so với literal Definition5; không đổi sang normalized EXP05. Known C, oracle
label use, unequal finite search budgets, hai datasets và việc ground-truth
classes có thể khác natural clusters đều giới hạn suy luận. Không dùng
Friedman/Nemenyi để tuyên bố ưu thế phổ quát. Local full results đã được kiểm
chứng; Google Colab execution và W&B sync/public visibility vẫn chưa xác minh.

Nguồn số liệu: `best_case_results.csv`, `label_free_results.csv`,
`repeated_results.csv`, `parameter_selection_gap.csv`, `class_analysis.csv`,
`class_mixing.csv`, `subcluster_quality.csv`, `tango_diagnostics.csv`,
`runtime_breakdown.csv`, `computational_efficiency.csv` và manifest/checkpoints
trong full output. Figures PNG300DPI/PDF có captions tại `figures/captions.json`.
