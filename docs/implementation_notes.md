# Ghi chú triển khai và tính độc lập

Tài liệu phân biệt điều paper quy định với lựa chọn cần thêm để chương trình chạy rõ ràng, có thể kiểm tra. Đọc kèm [algorithm_design.md](algorithm_design.md) và [results_and_limitations.md](results_and_limitations.md). Kết quả số thực nghiệm chỉ nằm trong báo cáo và artifacts của lần chạy thực tế.

## Specified by the paper

- Definition 1: weighted shared-neighbor similarity, OR KNN membership, global KNN maximum distance. Không normalize A; tổng similarity có thể >1.
- Definition 2: density bằng tổng k similarity lớn nhất chia maximum raw density.
- Definition 3–4: strict higher-density leader, similarity argmax, rank trên toàn bộ neighbor list theo similarity.
- Eq. (6): dependency weight dùng rank chia global maximum rank. Mỗi điểm tối đa một leader.
- Eq. (1)–(2), Algorithm 2: typicality tích lũy trên dependency gốc theo density tăng; giữ cạnh chỉ khi leader có typicality cao hơn. Điểm không leader là mode.
- Algorithm 3, Appendix A.2: contracted sub-cluster graph, density-weighted inter-cluster edges, Kruskal maximum bottleneck connectivity, spectral aggregation với số cụm chỉ định.
- Section 5.2: min-max normalization cho dữ liệu thực nghiệm; số cụm thật dùng làm target, không dùng nhãn thật để fit; tìm k trong 2..100 ở benchmark. Chạy k=86 cho WDBC là sanity check tại tham số Table 2, không thực hiện lại grid search.

## Implementation decision

### Dữ liệu và representation

Core nhận finite real numeric 2D arrays, chuyển sang float64 để tính; không sửa X đầu vào và không tự scaling. Boolean/complex/text/NaN/infinity bị từ chối. Tham số số nguyên từ chối boolean; model dùng 2≤k<n, các hàm KNN riêng dùng 1≤k<n. `n_clusters` là số nguyên dương không lớn hơn n.

A lưu CSR, shape `(n,n)`, diagonal=0, symmetric và nonnegative. Không giữ dense point-pair distances. KNN distances và indices shape `(n,k)` được lưu lại để debugging. Dependencies lưu ba vector `leaders,ranks,weights` O(n); chỉ dựng B dạng CSR khi cần. Helpers validation copy CSR để tránh sửa graph người gọi; điều này thêm transient O(n+m) bộ nhớ, vẫn không densify.

`leaders=-1`, `ranks=0`, `weights=0` biểu diễn không có leader. `parents` sau pruning tách khỏi `leaders` gốc. `roots` chứa sample index của mode; `sub_labels` là index liên tục của sub-cluster. `mode_labels[sub_labels]` là phép gán cuối cùng.

### Ties và số học

- KNN dùng Euclidean KD-tree; self bị loại theo index. Duplicate coordinates của điểm khác vẫn hợp lệ.
- Mỗi row radius-query tại khoảng cách thứ k (radius mở rộng bằng `nextafter` để không bỏ tie do biên floating point), thu thập tất cả boundary candidates rồi sort `(distance,index)` và lấy đúng k. Đây không phải policy được paper quy định. Thứ tự index nên phụ thuộc sample ordering nếu dữ liệu có ties.
- Similarity ties xếp theo neighbor index tăng dần. Leader và rank dùng cùng một order. Đây là total order cần thiết để có rank một-based; paper không mô tả cách xử lý ties.
- Shared-neighbor indices và candidate pairs được sort trước khi cộng. Điều này giúp ổn định thứ tự summation và thêm chi phí sort được ghi trong phân tích complexity.
- Density dùng strict `>` đúng paper, không thêm epsilon hay relative tolerance để gộp densities gần nhau. Typicality cutting dùng `>=` đúng Algorithm 2. Khác biệt rất nhỏ float có thể đổi topology ở các điểm gần tie.
- Kiểm tra symmetry sparse có absolute tolerance 1e-12; tolerance này dùng kiểm tra input, không biến đổi threshold của thuật toán. Mathematical residual tests dùng `allclose` phù hợp rounding.
- `d_max=0` báo ValueError vì Definition 1 chia 0; không tự thay bằng sigma/epsilon. Duplicates một phần vẫn được hỗ trợ nếu tồn tại positive KNN distance. Toàn bộ raw density bằng 0 cũng báo lỗi; các điểm isolated riêng lẻ được rho=0 nếu maximum chung dương.
- Với graph do người gọi cung cấp, raw-density sum bị overflow sẽ báo lỗi rõ;
  PBSim complex bị từ chối trước khi chuyển float để không mất phần ảo.
  Feature hữu hạn nhưng Euclidean distances bị overflow cũng báo lỗi, kèm yêu
  cầu rescale bên ngoài model; không âm thầm tạo graph sai.

### Graph và spectral clustering

Mỗi cạnh A vô hướng chỉ duyệt một lần từ upper triangle. Cạnh liên sub-cluster được xác định từ **quan hệ labels khác nhau**, không từ kiểm tra numeric `C != 1`. Parallel edges có thể gộp maximum vì cạnh yếu hơn cùng endpoints không giúp tăng bottleneck.

PBSim được khởi tạo 0, diagonal=0; components không kết nối giữ similarity=0. Kruskal sort weights giảm dần; ties không thay đổi max-min connectivity. DSU tự cài find, path compression, union by size và member lists. Oracle tests dùng max-min Floyd–Warshall độc lập; oracle không được dùng làm core.

Spectral dùng `affinity="precomputed"`, `eigen_solver="arpack"`, `assign_labels="kmeans"`, `n_init=20`, random seed mặc định 42. Những tham số này là lựa chọn implementation. Spectral embedding dùng normalized Laplacian của scikit-learn; không fit trực tiếp X hoặc tái tính RBF affinity từ PBSim.

- c=1: gán tất cả nhãn 0 sau khi đã tính các stages trước.
- q<c: báo lỗi, vì chỉ gộp sub-clusters không thể tạo thêm modes; không đổi k/c tự động.
- q=c: mỗi sub-cluster thành một cluster, không cần eigendecomposition.
- 1<c<q và PBSim toàn 0: báo lỗi vì không có affinity quyết định cách gộp.
- Graph không liên thông: ghi warning, chuyển graph thực vào spectral khi có affinity; không thêm fake edges. Partition của các components có thể không xác định duy nhất khi target không khớp số components, và cần đọc warnings trong artifacts.

Không có `predict(X_new)` vì TANGO hiện là transductive clustering; chưa có thiết kế gán out-of-sample được paper xác định.

### Metrics và reproducibility

ARI/NMI dùng scikit-learn; NMI normalization chọn arithmetic. ACC dùng contingency matrix và Hungarian matching một-một; hỗ trợ rectangular matrix khi số cụm khác số lớp. Giá trị trả về giữ thang raw; ARI có thể âm.

Synthetic generation và spectral K-means dùng random_state=42. Các kết quả cần lưu Python/package versions, config, stage timings, warnings và trạng thái execution. Seed cố định không bảo đảm cùng kết quả tuyệt đối giữa OS/BLAS/library versions. Floating-point summation, eigensolver và K-means đều có thể dẫn đến khác biệt quanh các trường hợp gần tie. Runtime cũng phụ thuộc tải máy; không diễn giải một lần đo như benchmark hiệu năng chính thức.

Notebook dùng Jupyter `.ipynb` và Google Colab theo quyết định đã được giảng viên
xác nhận trong `AGENTS.md`. Không cần GPU. Debug sanity-check ban đầu không có
W&B; các thực nghiệm EXP01–EXP05 giữ tích hợp W&B offline/online trong runner và
hướng dẫn notebook. Chỉ báo Colab đã chạy khi thật sự chạy trên Colab; local
clean execution không thay thế chứng cứ đó. Xem [hướng dẫn Colab](google_colab_setup_guide.md).

## Unresolved ambiguity

### Intra-cluster C=1 và trọng số liên cụm lớn hơn 1

Definition 1 cộng các exponential terms nên A không bị chặn bởi 1. Bởi rho≤1, tích Aij·rhoi·rhoj **vẫn có thể lớn hơn 1**. Tuy nhiên Definition 5 gọi intra-sub-cluster C=1 là maximum possible similarity. Điều kiện đủ để contraction giữ nguyên literal widest-path giữa modes là mọi inter-cluster edge weight≤1 và các sub-clusters có đường nội bộ nối mode đến endpoints. Forest dependencies bảo đảm tính connected nội bộ, nhưng paper không đưa normalization bảo đảm weight≤1.

Phản ví dụ: graph gốc có ba vertices 0—1—2, sub-clusters `{0,1}` và `{2}`, modes 0 và 2. Intra edge C01=1 và inter edge C12=2. Literal Definition 5 cho mode path 0→1→2 bottleneck min(1,2)=1. Contracted graph chỉ có một inter edge=2, nên Kruskal trả 2. Vì vậy không thể tuyên bố hai cách luôn tương đương.

Implementation mặc định giữ nguyên density-weighted inter-cluster weights và làm theo **contracted procedure** Algorithm 3 / Appendix A.2 như yêu cầu nhiệm vụ. Không clip C, không normalize A, không thêm cạnh khác. Test cases cho weights bằng 1 và >1 cùng phản ví dụ giúp diễn giải rõ lựa chọn này. Đây là ambiguity giữa các phần paper; chưa xác nhận tác giả intended literal hay contracted behavior bằng reference code.

### Dòng `C != 1` trong Algorithm 3

Dòng này có thể loại bỏ nhầm cạnh liên cụm thật sự có weight đúng bằng 1 nếu được hiểu theo numeric value. Appendix A.2 định nghĩa E bằng endpoints **thuộc hai sub-clusters khác nhau**. Implementation dùng quan hệ labels để giữ đầy đủ inter edges, kể cả weight=1; đây là cách đọc có căn cứ từ định nghĩa contracted graph.

### Chi tiết paper chưa xác định đủ

Paper không nêu tie-breaking, duplicate handling, all-zero graph strategy, exact spectral initialization/solver configuration, NMI normalization method hay out-of-sample prediction. Table 2 là best tuned result trên dataset của tác giả; sklearn WDBC cùng tên không chứng minh dataset ordering/preprocessing/versions giống hoàn toàn. Không suy diễn sai lệch chỉ có một nguyên nhân nếu chưa cô lập từng stage.

Theorem 3 dạng rút gọn dựa q≪n; Appendix A.2 thực tế có O(q²). Khi q≈n, dense PBSim và spectral aggregation có thể lấn át graph construction. KNN KD-tree có thể suy giảm về brute-force-like behavior trong nhiều chiều; deterministic radius ties có worst-case nhiều candidates. Không tuyên bố universal O(n log n) cho KNN hoặc O(n) cho toàn bộ typicality stage có sorting.

## Hạn chế của phương pháp và phạm vi hiện tại

Appendix C.7.2 nêu trường hợp low-density points nằm quanh high-density groups với density discrepancy rất lớn: typicality của chúng không vượt leader nên dependency sai có thể không bị cắt. Giai đoạn aggregation chỉ gộp sub-clusters, không tách lại một sub-cluster đã trộn sai các nhóm.

Các trường hợp khác cần quan sát: k quá nhỏ cho SNN rỗng; data có ties/equal densities tạo nhiều roots; q<c; disconnected graphs; q lớn gây O(q²) memory; high-dimensional KNN; outliers hoặc low-density bridges. Đây không phải lý do tự đổi công thức hoặc tối ưu k dựa vào nhãn ở model.

Hiện chỉ triển khai core, module/integration validation, synthetic smoke tests, WDBC sanity check và debug notebook. Không phải full reproduction của 16 datasets; synthetic datasets tự tạo không được gọi là tái hiện chính xác Figure 4. Chưa thực hiện main benchmark, baselines, formal ablation, new-dataset study, image segmentation, AE, W&B experiments hoặc báo cáo IEEE hoàn chỉnh.

## Quy trình independent implementation

1. Đọc local PDF, công thức, pseudocode, Appendix A và yêu cầu đồ án.
2. Tự chuyển định nghĩa thành các module Python; viết tests từ tính tay, invariants và oracle max-min độc lập.
3. Chạy module tests theo stages, full tests, synthetic validation, WDBC và local notebook execution; ghi actual results và warnings.
4. Ghi cấu hình và trạng thái implementation trước mọi bước tham khảo reference code. Không tự commit/push hoặc đổi Git history.

Mã nguồn chính thức chỉ được dùng trong giai đoạn verification riêng sau khi independent implementation hoàn thành và có bản ghi trạng thái. Không được copy, dịch, đổi tên để tái sử dụng, import hoặc đưa reference source vào `src/`. Nếu verification được thực hiện sau này, mọi chỉnh sửa phải có lý do độc lập từ paper/toán học, kèm ghi nhận sự khác biệt và evidence; không sửa chỉ để ép metric trùng.

## Verified against reference

**Chưa thực hiện đối chiếu hoặc chạy implementation chính thức.** Không truy cập source code TANGO của tác giả hoặc implementation bên thứ ba trong quá trình cài đặt độc lập. Đối chiếu công thức/pseudocode trong PDF và so sánh metrics WDBC với Table 2 không đồng nghĩa source-level hoặc output-level reference verification. Vì vậy chưa tuyên bố tương đương implementation của tác giả.

## Lộ trình đọc code để chuẩn bị vấn đáp

| Thứ tự / file | Vai trò và hàm chính | Paper cần đọc lại | Câu hỏi tự kiểm tra |
|---|---|---|---|
| 1. `src/utils.py` | Validation data, sparse A, leaders/vectors | Input assumptions; Def. 1–3 | Vì sao finite, symmetry, zero diagonal cần thiết? Validation copy tốn bao nhiêu? |
| 2. `src/similarity.py` | `find_knn`, `build_similarity` | Definition 1, Figure 2 | Vì sao OR? d_max lấy từ đâu? Duplicate khác self thế nào? A có thể >1 vì sao? |
| 3. `src/dependency.py` | `compute_density`, `build_dependency`, `build_dependency_matrix` | Def. 2–4, Eq. (3)–(6) | Top-k similarity khác KNN thế nào? Vì sao rank không chỉ tính trong higher-density set? Vì sao không có cycle? |
| 4. `src/typicality.py` | `compute_typicality`, `find_modes` | Eq. (1)–(2), Theorems 1–2, Algorithm 2 | Vì sao density order đủ để giải hệ? T có thể >1 không? Vì sao cắt khi bằng nhau? Có tính lại T sau cắt không? |
| 5. `src/path_similarity.py` | Edge construction, DSU, Kruskal/PBSim | Def. 5, Eq. (7), Algorithm 3, Appendix A.2 | Tại sao maximum parallel edge đủ? Weight lúc DSU merge là widest-path value thế nào? Contraction khác literal ở đâu? |
| 6. `src/model.py` | `TANGO.fit`, `fit_predict`, `aggregate_subclusters` | Section 4.4, Algorithm 3 | Spectral fit vào X hay PBSim? q<c xử lý vì sao? Nhãn modes truyền về điểm thế nào? |
| 7. `src/metrics.py` | `clustering_accuracy`, `evaluate_clustering` | Section 5.2 | Vì sao không dùng classification accuracy? Hungarian tối ưu objective nào? NMI normalization nào? |
| 8. `tests/` | Hand calculations, residual, max-min oracle, integration | Công thức tương ứng | Expected values được kiểm chứng độc lập thế nào? Test nào bắt được lỗi đổi OR thành AND hoặc rank sai? |
| 9. `scripts/validate_tango.py`, `scripts/validate_wdbc.py` | Actual smoke tests và paper comparison | Section 5.2, Table 2, C.7.2 | Config nào cố định trước? Ground truth đi vào bước nào? Sai lệch có những nguyên nhân khả dĩ nào? |
| 10. `notebooks/00_algorithm_debug.ipynb` | Quan sát toàn pipeline, mathematical invariants, figures | Figure 2 và ba stages | Chỉ từ plots có chứng minh correctness không? Sub-clusters khác final clusters thế nào? Local execution khác Colab evidence thế nào? |

Nên tự tính chain typicality `[0.2,0.4,0.6,0.9]` với weights `[0.8,0.7,0.5,0]` để nhận `[0.2,0.56,0.992,1.396]`, rồi giải thích từng contribution. Sau đó tự tính widest-path graph ba đỉnh trước khi đọc Kruskal loops.
