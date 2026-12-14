# Kết quả thực nghiệm và giới hạn diễn giải

Tài liệu hiện hành ngày 15/12/2026 (Asia/Saigon). Các counts dưới đây mô tả historical artifacts đã có; không phải fits mới khi tổ chức repository. Thuật toán, configs, seeds, metrics, manifests, producer identities và W&B records được bảo toàn.

## Phạm vi và kết quả lưu

| Study / scope | Records thực tế | Diễn giải |
|---|---|---|
| EXP01 full | 536 completed | Approximate synthetic Figure 4 reconstruction trên 4 retrieved DS assets |
| EXP02 reported | 32 completed, 144 unavailable | 16 datasets × 11 methods; chỉ TANGO/KNN-SC có executable adapters |
| EXP02 grid | 2.919 completed, 190 failed, 58 invalid, 145 unavailable | 3.312 records; failed q<K được giữ; unavailable gồm missing methods và một resource case |
| EXP03 full | 586 completed, 7 failed, 19 unavailable | 612 records; TANGO sensitivity, không chứng minh ưu thế trước 3 methods vắng mặt |
| EXP04 full | 32 completed | 8 datasets × 4 variants; controlled interpretation của Appendix C.6 |
| EXP05 Core | 610 completed | 450 dependency-weighting + 160 density-weighting configurations |
| EXP05 Extended | 998 completed, 2 insufficient_subclusters | Multi-k/noise sensitivity; seed cohort riêng, không pool với Core |
| EXP06 full | 448 completed, 26 invalid | 434 search + 40 repeat records; Wine/full Optdigits |

Đồ án chọn core scope EXP01/02, bổ sung EXP03/04, custom ablation EXP05A/B và new-data evaluation EXP06. Việc chấp nhận mức baseline coverage vẫn cần được làm rõ trong bản nộp; không tuyên bố giảng viên đã phê duyệt phạm vi này. Đề bài không buộc tái hiện mọi appendix hoặc full original benchmark khi chọn core scope.

[Bảng và hình công khai](../results/submission/README.md) là các bản sao byte-exact được chọn từ runs. [Source map](../results/submission/source_map.json) ghi đường dẫn gốc, SHA256, manifest và producer fingerprint; ngày xuất chỉ là packaging metadata, không phải producer-time execution evidence. Dùng complete [bundles](../reports/release_preparation/ARTIFACT_BUNDLE_INDEX.json) để strict-review records/predictions. Có [387 dòng đối chiếu paper](../reports/paper_fidelity_verification/NUMERICAL_COMPARISON.csv).

## Provenance và execution evidence

Registry [historical_runs.json](../references/historical_runs.json) có 16 anchors, bao gồm đúng ba full EXP02-grid/EXP03/EXP04 manifest hashes đã được người dùng phê duyệt có điều kiện sau revalidation. Không yêu cầu phê duyệt lại và không chỉnh manifest để đạt validation.

| Producer | Source revision | Family |
|---|---|---|
| `a87b075f9dec265cc5bbf24e9a3b4b1b49779c9633866ca5ae2dc9d8ec4de583` | `3812d7c5c44db356dee0f35e1315f5a9242739fb` | EXP01–04 |
| `87980623f2c72f4a60777ce566f743cc49d84c79017bd4791d2246727e881572` | `345da7d7c2800e675144cea7ab362cb17e19d239` | EXP05 |
| `81851d96125c2946b6c5f6cb22340f3664eb3b6bc04794ed57676c254bb27465` | `92af1b89dfb277e3a2635f56bc674653fbbd573b` | EXP06 |

Current checkout là reader/runner hiện tại; producer trees chỉ dùng để kiểm bytes, không được import thay source hiện hành. Historical review yêu cầu independently trusted manifest, exact producer inventory, config/data identities và artifact hash chain. EXP06 bind canonical records qua `record_checksum` trong manifest-hashed `all_runs.csv`, rồi bind prediction bytes; record self-checksum đơn lẻ không đủ.

Hash-chain validation không chứng minh toàn bộ historical execution chronology. Các full anchors mới không biến partial reproduction thành exact full-paper reproduction. Old reports được giữ nguyên local như snapshots; chúng có thể mô tả trạng thái trước approval.

Đã có evidence fresh local kernel artifact review từ các đợt trước, bao gồm ba full EXP02/03/04 reviews sau approval. Đây không phải fresh full fits và **không phải Google Colab execution**. Hosted Colab và public W&B chưa được xác minh. Nhánh pending/withheld chạy exit 0 không được tính là scientific review thành công. Local regression evidence của từng đợt giữ nguyên scope/counts gốc; không dùng số test lịch sử làm kết quả của bộ test công khai đã thu gọn.

## Mathematical formulation và repeatability

Production giữ raw weighted SNN và contracted Algorithm 3/Appendix A.2. Literal Definition 5 đặt intra-subcluster edge C=1, trong khi raw inter weight `A(i,j) rho_i rho_j` có thể >1. Contraction có thể bỏ intra-unit bottleneck: modes 0/2, edge C01=1 và C12=2 cho literal PBSim=1, contracted=2. Vì vậy không khẳng định universal equivalence với literal point-path formulation. Legitimate inter edges bằng 1 được giữ theo endpoint inequality của appendix; không clip/normalize production để làm giống paper scores. Xem [implementation decisions](implementation_notes.md).

EXP05 dùng custom global-max-normalized aggregation chung giữa các arms, giữ upstream raw A/rho/leader. Không gộp kết quả đó thành raw Full-TANGO result. Positive scaling invariance trong exact arithmetic không bảo đảm cùng floating-point partitions ở eigenspace suy biến.

WDBC k=2, seed=42 có 414 modes và 367 connected components. Các independent processes cùng source đã cho partitions khác dù PBSim và ARPACK starting vector giống nhau. Đây là numerical repeatability limitation, chưa chứng minh regression do source change. Fixed seeds không bảo đảm bitwise equality giữa processes/platforms. Giữ mọi kết quả, không chọn seed/partition có score tốt hơn; spectral solver và thread policy không đổi.

Diagnostic hosted nếu thực hiện: dùng đúng hai fresh current-source WDBC/k2 workers, timeout 60 giây mỗi worker, một numerical thread và output mới; `scripts/diagnose_exp02_04_spectral.py --worker --source ... --prefix ...` hỗ trợ tuyến này. Không gọi coordinator không tham số vì nó nhắm tới evidence lịch sử. Memory preflight không phải hard process RSS cap. Diagnostic hosted này chưa được thực hiện.

## Coverage, terminal states và paper references

Chín original baselines chưa có validated adapters: LDP-SC, DCDP-ASC, LDP-MST, NDP-Kmeans, DEMOS, CPF, QKSPP, DPC-DBFN, USPEC. Không có surrogate được gắn tên các methods đó. EXP06 bổ sung sklearn K-means, DBSCAN và Agglomerative. Xem [dataset/baseline provenance](dataset_and_baseline_provenance.md).

Không biến q<K/insufficient_subclusters thành score bằng artificial edges hoặc forced splitting. Resource-limited, invalid hyperparameters và unavailable implementations có ý nghĩa khác nhau; giữ nguyên status/error gốc. Winner tables chỉ phản ánh eligible completed pool. EXP03 default checkpoint còn 297 completed/302 pending/1 saved running/12 unavailable; EXP04 default smoke có 4 records. Chúng khác các latest full scopes ở bảng trên; saved running không chứng minh writer còn sống.

Paper Table 2 và Figure 5 bất đồng ở banknote/TANGO: ARI/NMI/ACC lần lượt 96,53/93,59/99,13% và 96,24/93,17/99,05%. Table 2 là primary comparator theo convention đã ghi; giữ riêng cả hai [reference tables](../references/paper_discrepancies.md). DPC-DBFN/wdbc k198 và KNN-SC/ver2 k190 nằm ngoài written grid 2…100; USPEC/Leukemia representatives70 với n72 chưa được giải thích bằng written multiples-of-100 rule. Không sửa references cho khớp.

Signed/absolute deviations dùng percentage points; relative deviation là `abs(reproduced-paper)/abs(paper)*100`. Missing/zero reference denominator là undefined. ARI có thể âm. Custom studies không nhận fabricated paper comparator. Các khác biệt ARI lớn như CongressEW, ionosphereEW, waveform và ver2 vẫn được giữ; unspecified tie/order/solver conventions hoặc search settings là hypotheses, không phải nguyên nhân đã chứng minh cho từng gap.

Reference-only Friedman/Nemenyi calculations không phải reproduced 11-method significance: inferred missing-worst policy cho Friedman96,366221, p≈2,90068e-16. Paper q=1,96 cho CD≈2,2983; standard studentized-range/√2 convention cho ≈3,7742 (11 methods/16 datasets). Rank gaps tới QKSPP/USPEC/LDP-SC không vượt CD chuẩn này. Complete-case sensitivity dùng 14 datasets cho Friedman86,265843 và CD≈4,0348. Không suy ra reproduced significance khi thiếu baseline coverage.

## Giới hạn theo thực nghiệm

- EXP01: exact retrieved DS assets và k20/30/70/30; quantile grids, reasonable-count window [C,2C], DS3 noise-as-category và correspondence toàn Figure 4 có adopted interpretations. Giữ NA khi QS/DPC không eligible.
- EXP04: TANGO-b dùng uncut strict-density forest và các variants dùng chung Table 2 k. Đây là controlled reconstruction, không chứng minh đúng mọi original settings.
- EXP05: rank/similarity controls không match mọi path-product distribution; overlap/covariance/bridge semantics giới hạn causal claims. Không có Holm-adjusted p<.05. Core seeds100–109 và Extended110–119 là cohorts riêng; algorithm seeds không phải independent datasets. Outcome-selected example panels là descriptive.
- EXP06: chỉ hai datasets, known C, finite/unequal grids, sampled Silhouette. Protocol B khóa selection trước external scoring; A là oracle selection theo ARI/NMI/ACC. Repeated seeds42/123/2025/2026/3407 không chọn lại k hoặc best seed và không thay thế independent datasets. Hai interruption-affected runtime observations giữ raw times và annotations; không claim cross-hardware speedup.

Chi tiết kết quả: [EXP05 findings](exp05_findings.md), [EXP06 findings](exp06_findings.md), các frozen configs và complete raw bundles.

## Yêu cầu nộp bài còn mở

`Report.pdf` IEEE10–15 trang, thông tin sinh viên/phân công, actual public Colab/W&B links và public artifact URLs còn thiếu. Báo cáo cần trình bày đầy đủ Phần A, công thức/captions, ít nhất năm related references và nội dung thực nghiệm với boundaries trên.

Author-code result comparison chưa thực hiện. [Author repository](https://github.com/SWJTU-ML/TANGO_code) được paper record liên kết. Quy trình cần freeze independent state trước, pin immutable author revision trong môi trường riêng, chạy unchanged original bằng interface của nó trên bounded representative cases với cùng data/preprocessing nơi được hỗ trợ, rồi xuất predictions/config/environment receipts để common rescoring. Không copy/translate/modify/import author algorithm vào project này; không dùng labels của tác giả làm input/expected outputs cho independent model. Giữ failures và environment differences. Historical/current equivalence và paper-number comparison không thay thế yêu cầu này.
