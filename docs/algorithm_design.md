# Thiết kế thuật toán TANGO

Tài liệu này giải thích implementation độc lập từ bài báo *TANGO: Clustering with Typicality-Aware Nonlocal Mode-Seeking and Graph-Cut Optimization*, ICML 2025. Nguồn chính là [PDF trong repository](../paper/TANGO.pdf), đặc biệt Section 3–4 và Appendix A. Không sử dụng implementation TANGO có sẵn làm thành phần của chương trình.

## Bài toán và ký hiệu

Input là dữ liệu số thực hữu hạn $X\in\mathbb{R}^{n\times d}$, số láng giềng $k$ và số cụm cuối $c$. Output là vector `labels_` có n phần tử. Dữ liệu phải có ít nhất một feature và $2\le k<n$ ở cấp model. Các hàm KNN/similarity riêng cho phép $k=1$ để kiểm tra trường hợp suy biến. Preprocessing nằm ngoài model; nhãn thật chỉ dùng để đánh giá.

| Ký hiệu | Ý nghĩa | Biểu diễn |
|---|---|---|
| $n,d,k$ | Số mẫu, số feature, số láng giềng | Số nguyên |
| $N_k(i)$ | KNN không chứa chính i | `knn_indices_`, shape `(n,k)` |
| $A$ | Weighted shared-neighbor similarity | CSR, shape `(n,n)` |
| $\rho_i$ | Density chuẩn hóa | `rho_`, shape `(n,)` |
| $B_{ij}$ | Trọng số dependency i → j | `leaders_`, `weights_`; B có thể dựng thành CSR |
| $T_i$ | Typicality | `typicality_`, shape `(n,)` |
| $r(i)$ | Mode đại diện sau khi cắt dependency | `roots_` |
| $q$ | Số modes/sub-clusters, do dữ liệu quyết định | `n_modes_` |
| $m$ | Số cạnh vô hướng có trọng số dương trong A | `A.nnz // 2`, $m\le nk$ |
| $s$ | Số cạnh giữa các sub-clusters sau khi co graph | $s\le m$ |
| PBSim | Maximum bottleneck similarity giữa sub-clusters | Dense `(q,q)` |

`k`, `c` và `q` có vai trò khác nhau: k điều khiển local structure, c là số cụm yêu cầu, q xuất hiện sau typicality-aware mode seeking. TANGO chỉ gộp sub-clusters, nên không thể đạt c nếu q<c.

## Pipeline ba giai đoạn

```text
X → KNN → weighted SNN A → density rho → leader/rank/weight
  → typicality T → cắt dependency → modes và sub-clusters
  → contracted graph → Kruskal PBSim → spectral clustering → labels
```

Figure 2 phân biệt Local Structure Exploration, Global Structure Exploration và Global Similarity Exploration. [model.py](../src/model.py) điều phối ba giai đoạn; các module chuyên trách làm từng phép tính.

## 1. Similarity: dữ liệu gần nhau như thế nào?

**Làm gì?** Xây graph similarity thưa từ KNN Euclidean và shared nearest neighbors. **Tại sao cần?** Euclidean distance riêng lẻ có thể phản ánh kém cấu trúc manifold; shared neighbors đưa thêm cấu trúc lân cận vào similarity. **Cài đặt thế nào?** [similarity.py](../src/similarity.py) giữ KNN indices/distances và tính từng cặp vô hướng đủ điều kiện.

Theo Definition 1, $SNN_k(i,j)=N_k(i)\cap N_k(j)$. Chỉ xét cặp nếu $i\in N_k(j)$ **hoặc** $j\in N_k(i)$:

$$
A_{ij}=\sum_{p\in SNN_k(i,j)}
\exp\left[-\left(\frac{d(p,i)+d(p,j)}{2d_{max}}\right)^2\right].
$$

$d_{max}$ là maximum distance trên **tất cả quan hệ KNN**; không phải maximum pairwise distance của X. Khoảng cách từ shared neighbor p đến i và j đã có trong KNN, nên không cần tính lại theo feature.

`find_knn` loại self theo index; điểm khác trùng tọa độ vẫn được giữ. Kết quả được sắp theo `(distance,index)`. Radius query tại khoảng cách láng giềng thứ k thu thập cả các tie ở biên, rồi chọn đúng k phần tử. `build_similarity(..., return_details=True)` trả `SimilarityResult(A, indices, distances, d_max)`, giúp kiểm tra trung gian mà không chạy lại KNN.

Mỗi cặp đủ điều kiện được đưa vào set đúng một lần; shared indices được sắp trước khi cộng để có thứ tự cộng ổn định. Mỗi trọng số được ghi đối xứng vào CSR; đường chéo bằng 0. A có thể lớn hơn 1 vì là **tổng** các exponential terms.

## 2. Density, leader, rank và dependency: tạo các cây hướng về vùng dày

**Làm gì?** Tóm tắt local density và cho mỗi điểm tối đa một leader có density cao hơn. **Tại sao cần?** Dependency tạo cấu trúc để truyền thông tin từ từng điểm lên các đại diện của nó. **Cài đặt thế nào?** [dependency.py](../src/dependency.py) xử lý từng hàng sparse, không tạo dense A hoặc dense B.

Definition 2, Eq. (3):

$$
u_i=\sum_{p\in L(i)}A_{ip},\qquad
\rho_i=\frac{u_i}{\max_j u_j},
$$

trong đó L(i) chứa k similarity lớn nhất của hàng i, không nhất thiết là k Euclidean neighbors. `compute_density` dùng `numpy.partition` khi hàng có hơn k phần tử dương. Phần tử thiếu xem là 0. Nếu mọi u_i đều 0, hàm báo lỗi vì công thức không xác định.

Definition 3, Eq. (4):

$$
H(i)=\{j:\rho_j>\rho_i,\ A_{ij}>0\},\qquad
leader(i)=\arg\max_{j\in H(i)}A_{ij}.
$$

Nếu H(i) rỗng, `leaders[i]=-1`. Strict inequality loại cạnh giữa hai điểm bằng density; do density tăng nghiêm ngặt trên mỗi cạnh, không thể có directed cycle.

Definition 4, Eq. (5): sắp **toàn bộ** hàng similarity dương giảm dần, tie theo index tăng dần; rank(i) là vị trí một-based của leader trong danh sách đó. Ví dụ similarity `[0.95,0.87,0.81,0.65]`, hai điểm đầu có density thấp hơn i còn điểm thứ ba là ứng viên cao hơn tốt nhất: rank=3.

Eq. (6):

$$
B_{i,leader(i)}=\exp\left[-\left(\frac{rank(i)}{\max_t rank(t)}\right)^2\right].
$$

`build_dependency` trả `leaders,ranks,weights`. Điểm không có leader có rank=0 và weight=0. Nếu không tồn tại leader, không thực hiện phép chia cho max rank. Khi có leader, trọng số nằm trong $[e^{-1},1)$, không phải similarity gốc. `build_dependency_matrix` dựng B dạng CSR khi cần kiểm tra phương trình hoặc visualization.

## 3. Typicality: tích lũy thông tin toàn cục trên dependency forest

**Làm gì?** Mỗi điểm nhận density của mình và contribution từ tất cả descendants. **Tại sao cần?** Hai điểm có local density tương tự có thể đại diện những attraction basins khác nhau về kích thước; typicality thể hiện ảnh hưởng này. **Cài đặt thế nào?** [typicality.py](../src/typicality.py) dùng một lượt propagation sau khi sắp density.

Eq. (1) và (2):

$$
T_i=\rho_i+\sum_j B_{ji}T_j,\qquad T=B^T T+\rho.
$$

`compute_typicality(rho, leaders, weights)` khởi tạo `T=rho.copy()`, duyệt i theo density tăng, rồi cộng `weights[i]*T[i]` vào leader nếu có. Khi i truyền contribution, mọi descendants của i đã được xử lý. Không cập nhật rho, không chuẩn hóa T, không chạy iterative PageRank.

Theorem 1 và Appendix A.1: khi sắp density tăng, B là strictly upper triangular, nên $I-B^T$ lower triangular có diagonal bằng 1. Hệ có nghiệm duy nhất. Thực tế B nilpotent, nên khai triển Neumann trong Remark 2 là tổng hữu hạn không quá n số hạng:

$$T=\sum_{\ell=0}^{n-1}(B^T)^\ell\rho.$$

Theorem 2: propagation là O(n) **sau** khi có density order. Việc tạo order vẫn tốn O(n log n). Closed form $T=(I-B^T)^{-1}\rho$ dùng giải thích; implementation chính không nghịch đảo ma trận. Tests nhỏ đối chiếu bằng linear solve và residual $T-(B^TT+\rho)$.

## 4. Typicality-aware mode seeking: chọn đại diện cho sub-clusters

**Làm gì?** Cắt dependency từ điểm có typicality không nhỏ hơn leader, rồi gán mỗi điểm vào root còn lại. **Tại sao cần?** Điểm đại diện basin lớn không nên bị ép vào đại diện có typicality thấp hơn chỉ vì density cao hơn. **Cài đặt thế nào?** `find_modes` dùng T đã tính một lần, giữ `leaders` gốc và tạo `parents` riêng.

Algorithm 2 giữ cạnh nếu $T_i<T_{leader(i)}$; cắt nếu $T_i\ge T_{leader(i)}$. Mọi điểm không có parent là mode. Không tạo ngưỡng, không chọn top-q typicality, không tính lại T sau từng lần cắt.

Duyệt density giảm để root của parent có sẵn trước child. `roots[i]` là index mode đại diện; `modes` chứa indices các modes; `sub_labels[i]` ánh xạ root sang nhãn liên tục 0..q−1. Mỗi sub-cluster có đúng một mode và các cạnh còn lại hướng về typicality lớn hơn.

## 5. Path-based similarity: kết nối toàn cục giữa sub-clusters

**Làm gì?** Đo mức kết nối tốt nhất giữa hai sub-clusters qua toàn graph. **Tại sao cần?** Hai modes có thể không kề nhau nhưng thuộc cùng manifold qua một đường đi mạnh. **Cài đặt thế nào?** [path_similarity.py](../src/path_similarity.py) co sub-clusters thành vertices, rồi dùng Kruskal giảm dần và Disjoint Set Union (DSU).

Definition 5, Eq. (7):

$$
PBSim(r_i,r_j)=\max_{P:r_i\leadsto r_j}\min_{(p,t)\in P} C(p,t),
$$

với $C(p,t)=1$ cho cạnh nội sub-cluster, ngược lại $C(p,t)=A_{pt}\rho_p\rho_t$. Đây là widest path/maximum bottleneck, không phải shortest path hoặc tổng trọng số.

Theo contracted procedure của Algorithm 3 và Appendix A.2, mỗi cạnh liên sub-cluster giữ nguyên $A_{ij}\rho_i\rho_j$. Chỉ duyệt upper triangle của A. Các cạnh song song giữa cùng hai vertices có thể gộp bằng maximum: cạnh yếu hơn không thể cải thiện bottleneck của bất kỳ đường đi nào khi đã có cạnh mạnh hơn cùng endpoints.

`build_intercluster_edges` tạo cạnh; `kruskal_path_similarity(edges,q)` sắp cạnh theo weight giảm dần. Nếu cạnh nối hai DSU components khác nhau, weight đó là ngưỡng đầu tiên khiến mọi cặp vertices ở hai components kết nối; điền weight đối xứng cho các cặp này rồi union. DSU dùng path compression, union by size và component members. Mỗi cặp được điền tối đa một lần. Graph không liên thông để PBSim=0 giữa components; diagonal=0 theo Algorithm 3.

Ví dụ cạnh 0–1=0.8, 1–2=0.6, 0–2=0.3 cho PBSim02=0.6. Tests sử dụng max-min Floyd–Warshall độc lập làm oracle trên graph nhỏ.

**Giới hạn diễn giải:** co graph giữ nguyên inter-cluster weights là lựa chọn mặc định bám Algorithm 3/Appendix A.2. Khi weights có thể >1, kết quả không luôn bằng cách hiểu literal Definition 5 với intra-cluster weight=1. Phân tích và phản ví dụ nằm trong [implementation_notes.md](implementation_notes.md); implementation không clip hoặc normalize A để che khác biệt.

## 6. Spectral aggregation và nhãn cuối

**Làm gì?** Gộp q sub-clusters thành c cụm yêu cầu. **Tại sao cần?** Modes phản ánh các basin ban đầu; graph cut xem xét toàn partition thay cho gộp greedy. **Cài đặt thế nào?** `TANGO.fit` truyền PBSim vào `sklearn.cluster.SpectralClustering` bằng `affinity="precomputed"`.

Section 4.4 dùng Normalized Cut: spectral embedding từ normalized Laplacian, sau đó K-means trên embedding. Helper `aggregate_subclusters` giữ trách nhiệm này riêng khỏi orchestration. `eigen_solver="arpack"`, `n_init=20`, `random_state=42` mặc định là lựa chọn implementation; paper không mô tả đủ cấu hình solver/initialization để xác nhận tương đồng tuyệt đối.

Các trường hợp: q<c báo lỗi; q=c dùng một nhãn cho mỗi sub-cluster; c=1 gán tất cả về 0. Khi 1<c<q và PBSim toàn 0, báo lỗi vì không có cấu trúc affinity để xác định cách gộp. Graph không liên thông được cảnh báo; không thêm cạnh hoặc epsilon nhân tạo. Nhãn mẫu lấy đúng bằng `mode_labels_[sub_labels_]`. Không cung cấp out-of-sample `predict`.

## 7. Đánh giá tách biệt khỏi thuật toán

[metrics.py](../src/metrics.py) cung cấp `clustering_accuracy` và `evaluate_clustering`. ARI dùng adjusted Rand index và có thể âm; NMI dùng `average_method="arithmetic"`; ACC tạo contingency table và tìm matching một-một tối ưu bằng Hungarian assignment. Matching có thể là rectangular khi số predicted clusters khác số classes. Hàm trả float nguyên bản; chỉ nhân 100 lúc hiển thị phần trăm. Ground truth không đi vào fit.

## Mapping từ paper đến code

| Paper component | Formula/Algorithm | Python function | Source file |
|---|---|---|---|
| KNN, weighted SNN similarity | Definition 1 | `find_knn`, `build_similarity` | `src/similarity.py` |
| Normalized top-k similarity density | Definition 2, Eq. (3) | `compute_density` | `src/dependency.py` |
| Density-ascending leader | Definition 3, Eq. (4) | `build_dependency` | `src/dependency.py` |
| Full similarity-neighbor rank | Definition 4, Eq. (5) | `build_dependency` | `src/dependency.py` |
| Rank-based dependency B | Eq. (6) | `build_dependency`, `build_dependency_matrix` | `src/dependency.py` |
| Scalar typicality | Eq. (1) | `compute_typicality` | `src/typicality.py` |
| Vector typicality system | Eq. (2), Theorem 1–2 | `compute_typicality` | `src/typicality.py` |
| Detect modes by typicality | Algorithm 2, Section 4.3 | `compute_typicality`, `find_modes` | `src/typicality.py` |
| Density-weighted contracted edges | Definition 5, Eq. (7) | `build_intercluster_edges` | `src/path_similarity.py` |
| Maximum bottleneck connectivity | Theorem 3, Appendix A.2 | `kruskal_path_similarity`, `compute_path_similarity` | `src/path_similarity.py` |
| Normalized-cut aggregation | Section 4.4, Algorithm 3 line 12 | `aggregate_subclusters` | `src/model.py` |
| Final assignment | Algorithm 3 lines 13–15 | `TANGO.fit`, `TANGO.fit_predict` | `src/model.py` |
| Full orchestration | Algorithm 3 | `TANGO` | `src/model.py` |

## Độ phức tạp của implementation thực tế

Đặt $\delta_i$ là số phần tử dương trong hàng i; $\sum_i\delta_i=2m$. Chi phí validation sparse O(n+m) bao gồm copy CSR, canonicalization và kiểm tra symmetry; sparse sorting còn phụ thuộc dữ liệu đầu vào, graph do core tạo đã canonical. Bảng nêu work chính, không bỏ qua bước sort.

| Bước | Thời gian | Bộ nhớ bổ sung chính |
|---|---|---|
| KNN KD-tree + radius tie queries | Phụ thuộc d/phân bố; worst case O(n²d), cộng sort candidates ở tie-heavy rows | O(nd+nk), transient O(n) candidates mỗi row |
| KNN candidate pairs | O(nk log(nk)) do sort pairs | O(nk) |
| Weighted SNN | O(nk² log k) worst case vì sort shared indices; hash intersection riêng O(nk²) | O(nk) retained; O(k) mỗi pair |
| CSR construction | O(nk) entries, canonicalization/sort phụ thuộc thứ tự | O(n+m) |
| Density top-k | O(n+m), dùng partition | O(n+max δi), cộng sparse validation copy |
| Leader/rank | O(n+Σ δi log δi) | O(n+max δi), cộng sparse validation copy |
| Dependency weights | O(n) | O(n) |
| Density order | O(n log n) | O(n) |
| Typicality propagation | O(n) sau sort | O(n) |
| Break dependency | O(n) | O(n) |
| Root assignment | O(n) sau descending order; nếu tạo order riêng thêm O(n log n) | O(n) |
| Inter-cluster edges | O(n+m+s log s), bao gồm sort các endpoint pairs sau aggregation | O(n+m+s), gồm sparse validation/upper-triangle copies |
| Kruskal edge sort / DSU | O(s log s+s α(q)+q log q) ngoài điền matrix | O(s+q) |
| PBSim allocation/fill | O(q²) | O(q²) |
| Spectral clustering | Dense eigendecomposition lý thuyết O(q³); iterative eigensolver phụ thuộc số vectors, iterations và convergence; K-means phụ thuộc q,c,n_init | Tối thiểu O(q²) cho dense affinity; solver-dependent workspace |
| Final assignment | O(n) | O(n) |

Với KNN boundary ties ở mọi row, sorting candidates có thể thêm O(n² log n); upper bound thận trọng cho tìm KNN deterministic là O(n²(d+log n)), không tuyên bố luôn O(n log n). Đối với graph sparse do thuật toán tạo, m≤nk. Không có dense n×n distance hoặc point-affinity matrix trong core; PBSim là dense q×q, nên q gần n vẫn gây bộ nhớ bậc hai.

Section 4.5 phân tích similarity O(dn log n+nk²d), typicality gồm sort O(n log n), path stage O(nk log(nk)) dưới giả định q≪n, spectral O(q³+n). Appendix A.2 ghi rõ path cost O(|E|log|E|+|V|²). Không được bỏ q² khỏi bound tổng quát. Implementation tận dụng KNN distances đã có, nhưng sort shared indices để reproducibility thêm log k ở worst case. Vì vậy không khẳng định implementation đạt nguyên bound rút gọn O(nk²d) của paper trong mọi chế độ.

Bottlenecks tiềm năng: KNN trong nhiều chiều hoặc nhiều ties, vòng lặp Python trên shared neighbors, copy sparse validation, PBSim khi q lớn, spectral decomposition. Hướng tối ưu sau khi correctness được xác nhận: reuse validated graph, giảm sort trùng lặp, compiled/parallel SNN loops, maximum spanning forest representation hoặc cách dùng PBSim tiết kiệm hơn. Mỗi thay đổi cần giữ nguyên objective và đối chiếu oracle.
