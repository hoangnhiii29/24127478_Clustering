# Điều tra sai lệch EXP02 Stage A

Đã chạy ngày 13/12/2026 (Asia/Saigon), sau khi nhận thấy sai lệch ở tham số
Table 2 và trước khi diễn giải kết quả grid search. Đây là **supplementary
diagnostics**, không thay thế các kết quả reproduction đã cố định. Source trong
`src/` và `experiments/`, dữ liệu, labels và kết quả Stage A được giữ nguyên.
Không đọc, tải hoặc chạy source TANGO của tác giả.

Lệnh thực sự đã chạy:

```powershell
.\.venv\Scripts\python.exe -m scripts.diagnose_reproduction_discrepancies
```

Evidence ở `results/reproduction_diagnostics/stage_a_001/`: 48 hàng kết quả
spectral, bốn NPZ chứa affinities/predictions, một phép hoán vị CongressEW,
invariants, JSON summary, environment và manifest chứa SHA256. Fingerprint
implementation trùng EXP02 Stage A. Muốn chạy lại mà giữ nguyên evidence cũ:

```powershell
.\.venv\Scripts\python.exe -m scripts.diagnose_reproduction_discrepancies --output results/reproduction_diagnostics/stage_a_002
```

## Kết quả đã xác minh

| Dataset | k | Paper ARI (%) | Main ARI (%) | Signed difference (pp) | NJW diagnostic ARI (%) |
|---|---:|---:|---:|---:|---:|
| ionosphereEW | 15 | 49.15 | 4.4608 | -44.6892 | 0.2931 |
| CongressEW | 9 | 69.54 | 33.0827 | -36.4573 | 63.5413 |
| waveform | 50 | 39.77 | 23.4705 | -16.2995 | 23.4705 |
| ver2 | 13 | 42.85 | 25.3343 | -17.5157 | 25.3343 |

Main là `SpectralClustering(affinity="precomputed", eigen_solver="arpack",
assign_labels="kmeans", n_init=20, random_state=42)`. NJW là phép dò phụ:
lấy các eigenvectors lớn nhất của normalized adjacency
`D^(-1/2) W D^(-1/2)`, chuẩn hóa từng hàng về norm 1 rồi chạy K-means với
cùng số chiều, n_init và seed. Đây là một cách cài spectral có căn cứ trong
literature mà paper trích dẫn, **không phải** bằng chứng tác giả dùng đúng cách
này. Không chọn cách cho điểm cao hơn để thay main.

**Data/preprocessing:** cả bốn file khớp SHA256 đã tải; ground-truth labels
giống nguyên cột cuối của data asset. Tính lại MinMaxScaler từ raw asset cho
delta lớn nhất bằng 0 trên cả bốn dataset. Shapes và số lớp khớp Table 1.
Kiểm tra này xác nhận loader nhất quán với các assets đang có, không chứng minh
rằng tác giả không có bước preprocessing chưa công bố hay assets phiên bản cũ.

**Các công thức đã kiểm tra:** A hữu hạn, không âm, đối xứng chính xác và
diagonal bằng 0. Density dùng sort độc lập thay cho top-k partition sai khác
tối đa `4.45e-16`; leader/rank được tính lại bằng Python sorting từ A và rho
cho 0 mismatch; dependency weights cho delta 0. Dependencies tăng density
nghiêm ngặt; residual `T - B.T @ T - rho` lớn nhất `1.20e-13` trên waveform.
Điều kiện giữ/cắt typicality và ánh xạ roots/sub-labels đều đạt. Leader/rank
reference dùng rho đã fit, nên đây không phải một full pipeline implementation
độc lập thứ hai. Kết quả này không tìm thấy lỗi trong các công thức đã kiểm tra,
nhưng không đủ chứng minh tương đương phần mềm của tác giả.

**Random spectral seeds:** với affinity cố định, chạy đủ seeds `0, 1, 2, 42`.
ARI giữa partition của mỗi seed và seed 42 bằng **1.0** trên cả bốn dataset.
Do đó thay đổi giữa bốn seeds này không giải thích sai lệch quan sát được.
Không suy rộng sang mọi seed hoặc mọi dataset.

## Ties và thứ tự mẫu

| Dataset | Duplicate observations | Exact tie ở k-th boundary | Points thuộc density tie | Leader-similarity tied rows |
|---|---:|---:|---:|---:|
| ionosphereEW | 46 | 219/351 | 64 | 52 |
| CongressEW | 93 | 393/435 | 102 | 175 |
| waveform | 0 | 0/5000 | 0 | 0 |
| ver2 | 0 | 0/310 | 0 | 0 |

Chỉ đếm exact floating-point ties, không gộp các giá trị gần bằng nhau bằng
epsilon. Một phép hoán vị mẫu CongressEW được xác định trước với
`np.random.default_rng(0)`, giữ nguyên k=9 và spectral seed=42, rồi trả labels
về thứ tự gốc. Kết quả ARI=51.0066%, NMI=45.5920%, ACC=85.7471%; số modes
đổi từ 41 thành 42. ARI giữa hai partition trước/sau hoán vị bằng 0.635502.

Đây là bằng chứng **order sensitivity** của implementation trong trường hợp
nhiều ties. Nó không cô lập duy nhất tie-breaking: thứ tự cộng floating point
cũng có thể tác động. Không thay thứ tự main dataset hoặc chọn permutation tốt
hơn. Paper không công bố đầy đủ tie policy nên đây là một nguyên nhân khả dĩ
đối với các EW datasets, chưa phải kết luận về khác biệt với implementation gốc.
Không có exact ties trên waveform/ver2, vì vậy không dùng giải thích này cho
mọi dataset.

## Definition 5 và contraction

Tính oracle point-level max–min Floyd–Warshall trên graph có các cạnh A>0:
cạnh trong cùng sub-cluster đặt C=1, cạnh liên cụm đặt Aij*rhoi*rhoj; sau đó
lấy affinity giữa đúng modes. Không thêm chuẩn hóa hoặc clipping.

| Dataset | Pairs of modes có affinity khác | Max absolute affinity delta |
|---|---:|---:|
| ionosphereEW | 300 | 2.355455 |
| CongressEW | 47 | 4.145088 |

Hai affinity thực sự khác nhau, xác nhận ambiguity đã ghi trong paper. Tuy
nhiên **partition không đổi** giữa literal Definition 5 và contraction trên cả
hai dataset trong những spectral probes này. Vì vậy sự khác biệt đó chưa giải
thích được sai lệch ARI ở hai trường hợp đã kiểm tra. Không chạy oracle n²/n³
trên waveform 5.000 mẫu và không giả định kết quả này đúng cho dataset khác.

## Kết luận cho bước tiếp theo

Chưa xác định được một lỗi code hoặc một nguyên nhân đơn lẻ giải thích toàn bộ
sai lệch Stage A. Spectral routine ảnh hưởng mạnh đến CongressEW, nhưng NJW
làm ionosphereEW kém hơn và không đổi waveform/ver2. Thứ tự mẫu cũng ảnh hưởng
CongressEW. Seed trong bốn giá trị đã thử và preprocessing được kiểm tra không
giải thích các sai lệch này; ambiguity của path similarity tạo affinity khác
nhưng không đổi hai partitions đã thử.

Có thể tiếp tục grid **như một partial reproduction với protocol đã công bố**,
giữ nguyên công thức/seed/dữ liệu và mọi failure. Grid giúp mô tả độ nhạy của
implementation hiện tại; nó không khắc phục hay hợp thức hóa sai lệch của
reported-parameter reproduction. Không tuyên bố đã tái lập chính xác Table 2,
không chọn các diagnostic scores để thay main, và không suy ra TANGO vượt các
baseline chưa được chạy. Kiểm chứng độc lập với phần mềm tác giả, nếu thực hiện
sau này, phải có scope/evidence riêng và không nhập code gốc vào implementation.
