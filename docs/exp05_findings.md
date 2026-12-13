# EXP05: kết quả thực nghiệm và diễn giải khoa học

## Phạm vi bằng chứng đã hoàn tất

Báo cáo này được viết sau khi toàn bộ **610/610 cấu hình Core** có trạng thái
`completed`: EXP05A gồm 450 cấu hình, EXP05B gồm 160 cấu hình. Không có run Core
`failed`, `pending` hoặc `insufficient_subclusters`. Kiểm tra độc lập xác nhận
610 bộ invariants và 170 nhóm paired settings hợp lệ trong
[verification/core.json](../results/exp05_custom_ablation/verification/core.json).
W&B đã tạo hai run offline; trạng thái là `offline_not_synced`, chưa có URL công khai.

- Protocol: `EXP05-v1`; configuration SHA256
  `d4ad0528adc8199d10c27d9b0ec4a7bebab6e1ba97691cd19b67e2884d976e8a`.
- Source/package SHA256:
  `87980623f2c72f4a60777ce566f743cc49d84c79017bd4791d2246727e881572`.
- 10 independent dataset seeds 100–109; spectral seed 42; bootstrap seed 90210;
  shared k=20 và K=2; 200 core observations mỗi class, cộng nuisance hoặc
  legitimate corridor points theo cấu hình.
- Synthetic geometry được giữ nguyên, không feature-wise scaling hoặc
  normalization theo ground truth. Nhãn và masks chỉ tham gia evaluation.
- Smoke dùng seeds 7–8 và kích thước nhỏ hơn, chỉ là kiểm tra thực thi.
  Hai trường hợp q<K trong smoke không được xem là failure rate của Core.

Đây là các custom ablations, không phải TANGO-a/b/c trong Appendix C.6 và không
phải tuyên bố đóng góp mới trên toàn lĩnh vực. Phân tích công thức và điểm mơ hồ
của paper nằm trong [paper audit](exp05_paper_audit.md). Core là main study;
Extended được trình bày riêng ở cuối để không trộn protocols hoặc seed cohorts.

## Phương pháp và thống kê

EXP05A thay đúng dependency weighting, giữ chung raw SNN A, rho, leaders và
ranks. Rank dùng Equation (6). Similarity dùng A_ij/max(A) trên initial leader
edges; Uniform-Matched dùng mean Rank weight của cùng graph; Uniform dùng 1.
Similarity-Scale-Matched là sensitivity check tùy thiết kế, ánh xạ tuyến tính
SNN edge similarity vào khoảng min/max Rank weights. Nó khớp range, **không
khớp mean hoặc toàn bộ distribution**. Typicality và mọi kết quả downstream được
tính lại tự nhiên cho từng strategy.

EXP05B dùng lại toàn bộ rank-based upstream, Typicality, modes và sub-clusters.
Chỉ inter-sub-cluster C thay từ A_agg*rho_i*rho_j sang A_agg. Hai arms dùng cùng
s=max(1,max(A)), A_agg=A/s tại aggregation; raw A ở upstream giữ nguyên.
Intra-sub-cluster edges có connectivity 1. Descending Kruskal tính max-min
PBSim, với zero diagonal và không tạo inter edges mới. Đây là normalized
experimental formulation được ghi rõ; default raw contracted TANGO vẫn được
bảo toàn, không âm thầm đổi baseline.

ARI là primary metric; NMI và Hungarian ACC là secondary metrics. Nuisance
bridge/noise points vẫn tham gia clustering, nhưng scores chỉ dùng core labels;
legitimate corridor points có nhãn và được đánh giá đầy đủ. FalseMergeRate là
FP/(FP+TN), FalseSplitRate là FN/(TP+FN), tính từ contingency table. Purity hay
ACC_upper là majority-assignment ceiling của indivisible sub-clusters, không
phải final Hungarian ACC.

Mean/SD/median và percentile bootstrap 95% CI dùng dataset seed làm experimental
unit. Paired comparisons dùng baseline trừ alternative trên cùng realization;
nếu có nhiều spectral seeds, chúng được ghép cặp và tổng hợp trong dataset seed.
CI của mean score hoặc paired difference không được thay cho hypothesis test.
Exact two-sided sign-flip permutation và Holm correction áp dụng trên tất cả
setting×comparison×metric tests **trong từng study**: 108 tests cho A, 24 cho B.
Không có Holm-adjusted p<.05: minimum là .84375 cho A và 1 cho B.

Với 10 independent pairs, minimum exact two-sided p là 2/2^10=.001953125.
Holm trên 108 A tests vì thế không thể đạt .05 ngay cả với hiệu ứng hoàn toàn
cùng chiều; đây là giới hạn power của protocol đã freeze, không phải bằng
chứng các strategies tương đương. CI bootstrap không hiệu chỉnh simultaneous
coverage; có CI không chứa 0 nhưng permutation/Holm vẫn không significant.

## EXP05A: hiệu suất theo setting

Mỗi ô là mean ARI trên đủ 10/10 runs; không có lựa chọn best k hoặc best seed.
NMI, ACC, SD và CI đầy đủ ở
[summary_results.csv](../results/exp05_custom_ablation/core/EXP05A/summary_results.csv).

| Family | Density ratio | Rank | Similarity | Uniform-Matched | Uniform | Similarity-Scale-Matched |
|---|---:|---:|---:|---:|---:|---:|
| Gaussian | 1 | .96449 | .95621 | .96449 | .96449 | .95621 |
| Gaussian | 2 | .96833 | .96833 | .96833 | .96833 | .96833 |
| Gaussian | 4 | .96540 | .96540 | .96540 | .96540 | .96540 |
| Gaussian | 8 | .94940 | .94940 | .94940 | .94940 | .94940 |
| Gaussian | 16 | .95021 | .95021 | .95021 | .95021 | .95021 |
| Gaussian | 32 | .94727 | .94727 | .94727 | .94727 | .94727 |
| Surrounding | 8 | .22751 | .21871 | .12631 | .12631 | .20592 |
| Surrounding | 32 | .54043 | .50074 | .50465 | .50465 | .49665 |
| Surrounding | 64 | .59591 | .63367 | .56884 | .56884 | .66979 |

Ở Gaussian ratios 2–32, final ARI/NMI/ACC giống nhau trong sai số số học giữa
tất cả strategies trên từng paired realization (NMI lệch tối đa 2.22e-16),
mặc dù Typicality và số modes khác nhau. Vì vậy
không có bằng chứng Rank giữ hiệu suất tốt hơn khi tăng contrast trong nhóm này.
Tại ratio 32, Rank đạt NMI=.91824, ACC=.98650; các controls đạt cùng scores.

Surrounding cho thấy kết quả phụ thuộc setting: Rank tốt hơn các constant
controls ở ratio 8 (paired ARI difference .10120, bootstrap CI [.04885,.15653]
so với Uniform-Matched), nhưng Holm p=.84375. Ở ratio 64, Similarity và
Similarity-Scale-Matched có mean cao hơn Rank lần lượt .03776 và .07388;
CI của Rank trừ scale-matched là [-.17118,.00394], Holm p=1. Đây là kết quả
âm đối với giả định Rank luôn tốt hơn, nhưng chưa xác nhận ưu thế population
của alternative. Không strategy nào khắc phục hoàn toàn surrounding limitation.

Các giá trị pooled chỉ có ý nghĩa mô tả chín settings có trọng số ngang nhau:
Rank ARI/NMI/ACC=.78988/.76935/.93381; Similarity=.78777/.76721/.93169;
Uniform-Matched và Uniform=.77166/.75650/.92389;
scale-matched=.78991/.76808/.93278. Không dùng chênh lệch pooled để suy luận
statistical significance hoặc đánh giá chung cho mọi geometry.

### Cơ chế dependency và Typicality

Rank giảm association mô tả giữa edge weight và estimated local density trong
các dữ liệu đã chạy. Tại Gaussian ratio 32, mean Spearman(weight, rho_source)
là -.12989 cho Rank và .55492 cho Similarity; với rho_leader là -.15998 và
.37070. Tại surrounding ratio 64, tương ứng source association là -.10639
và .70020. Đây là tương quan mô tả trong từng graph, không dùng edges làm
independent replicates và không chứng minh đã loại bỏ mọi density bias.

Tại Gaussian ratio 32, mean weights theo hai ground-truth classes là
.98157/.98234 cho Rank, .85501/.80244 cho Similarity. Mean raw Typicality theo
class là 4.15791/3.67571 cho Rank, 2.98338/2.47410 cho Similarity.
Similarity tạo trung bình 26.6 modes, Rank 15.8 và Uniform 10.9 initial roots.
Raw Typicality được dùng nguyên vẹn trong Algorithm 2; normalization để vẽ
không được đưa ngược vào clustering.

Mức attenuation khác nhau là confound có thật: mean Rank weight khoảng .982
đến .988 trong các settings; Similarity khoảng .779 đến .829. Range matching
không khớp mean, nên chưa thể tách hoàn toàn weight scale khỏi thứ tự/rank
information. Uniform-Matched kiểm soát mean nhưng không kiểm soát distribution
hay path products. Constant control có cùng mean vẫn có thể giữ nguyên nhiều
trees hơn Rank.

Uniform phá **0 edges trên cả 90/90 Core runs** và modes đúng bằng initial
roots, phù hợp hệ quả T_leader>T_source của B=1. Uniform-Matched cũng không
phá cạnh ở 87/90 runs, nhưng đây là quan sát của các datasets này, không phải
định lý cho mọi constant c<1. Không run nào được sửa threshold, k hoặc K để cứu
feasibility. Power-law tail claim của Appendix B không được gán cho Uniform.

Surrounding ratio 64 thực sự có cross-class dependencies: trung bình 26 initial
edges/run. Rank giữ lại 97.74%, Similarity 93.87%, scale-matched 94.56%.
ACC_upper trước aggregation lần lượt .91250, .93350 và .93200. Điều này chỉ ra
cả upstream mixing lẫn downstream aggregation còn hạn chế; density weighting
không thể chia lại mixed sub-cluster đã tạo. Đây là dataset inspired by
Appendix C.7.2, không phải exact Figure 12 reproduction.

## EXP05B: bridge và legitimate connectivity

Hai variants đều có đủ 80/80 valid runs. Bảng sau dùng mean trên 10 seeds/setting.

| Family | Corridor/bridge ratio | Density ARI | NoDensity ARI | Density NMI/ACC | NoDensity NMI/ACC |
|---|---:|---:|---:|---:|---:|
| Bridge | 0 | 1 | 1 | 1 / 1 | 1 / 1 |
| Bridge | .01 | 1 | 1 | 1 / 1 | 1 / 1 |
| Bridge | .025 | 1 | 1 | 1 / 1 | 1 / 1 |
| Bridge | .05 | 1 | 1 | 1 / 1 | 1 / 1 |
| Bridge | .10 | .97390 | .94073 | .96987 / .99300 | .93032 / .98400 |
| Bridge | .20 | .62403 | .85807 | .62973 / .87350 | .84599 / .96025 |
| Legitimate | .05 | .77508 | .77603 | .80346 / .92524 | .80415 / .92571 |
| Legitimate | .10 | 1 | 1 | 1 / 1 | 1 / 1 |

Bridge 10% có paired ARI difference Density-NoDensity=.03317, CI
[-.04871,.12724], Holm p=1. Bridge 20% cho chiều ngược lại: difference=-.23404,
CI [-.46848,-.00721], exact permutation p=.125 và Holm p=1. CI không chứa 0 ở
setting sau **không đủ để tuyên bố statistical significance** theo analysis
plan. Pooled mô tả: Density ARI/NMI/ACC=.92163/.92538/.97397;
NoDensity=.94685/.94756/.98375.

Ở bridge 10%, mean FalseMergeRate giảm từ .03200 xuống .01400 và
FalseSplitRate từ .02726 xuống .01210 khi dùng Density. Ở bridge 20%, Density
tăng FalseMergeRate lên .25300 so với .07950, và FalseSplitRate lên .12292 so
với .06241. Legitimate 5% có FalseSplitRate=.07535 ở cả hai variants, không có
bằng chứng density weighting tăng false splitting trong Core legitimate group.

### Cơ chế trực tiếp và những điều không suy ra được

Đúng theo công thức, density multiplier làm giảm inter-edge weights khi
rho_i*rho_j<1. Mean endpoint product trên inter edges là .55398 ở bridge 20%
và .63497 ở legitimate 5%. PBSim trên pure sub-clusters cũng thay đổi:

| Setting | Cross PBSim Density / NoDensity | Within PBSim Density / NoDensity |
|---|---:|---:|
| Bridge 5% | .11718 / .43253 | .41179 / .70773 |
| Bridge 10% | .24680 / .57781 | .40508 / .70506 |
| Bridge 20% | .30145 / .57725 | .36325 / .69914 |
| Legitimate 5% | 0 / 0 | .23075 / .42908 |
| Legitimate 10% | 0 / 0 | .26380 / .55468 |

Pure sub-cluster coverage là 99.375% ở bridge 5%/10% và 91.047% ở bridge 20%;
nuisance-only sub-clusters không được gán nhãn thật giả. Majority-label
sensitivity và point coverage được lưu trong diagnostics. Các mean PBSim
này là unweighted sub-cluster-pair summaries, không phải independent samples
cho hypothesis test.

Lower cross PBSim không bảo đảm partition tốt hơn: Density giảm cả within
connectivity. Bridge 20% minh họa trực tiếp giới hạn này. Với legitimate
corridors, within connectivity yếu đi nhưng Core không cho thấy tăng splitting.
Tất cả B sub-clusters có ACC_upper=1 trên evaluation mask, nên errors B trong
các runs này nằm ở aggregation/graph structure, không do mixed labeled
sub-clusters. Điều này không có nghĩa upstream luôn hoàn hảo ở dataset khác.

Không được gọi mọi bridge trong experiment là low-density theo TANGO estimator.
Mean bridge rho/core rho lần lượt là .63369/.79426 ở 1%, .67836/.79891 ở 2.5%,
.70952/.79802 ở 5%, nhưng **.81446/.79159 ở 10% và .85832/.75589 ở 20%**.
Vì vậy failure ở 20% không phải bằng chứng riêng rằng endpoint weighting không
xử lý được một low-density bridge như giả định ban đầu. Đây là density-estimator
mismatch và geometry-dependent aggregation effect cần được báo cáo.

Core-core cross-edge affinity ratio bằng 0 trong các B settings vì đánh giá
chỉ xét hai endpoints có nhãn; các đường nối qua unlabeled bridge vẫn có thể
tạo cross PBSim dương. Không đánh đồng ratio này với không có cross-path
connectivity. Representative maximum spanning forests lưu endpoint densities
và bridge membership, dùng deterministic tie-breaking; không giả định path tối
ưu duy nhất. Density tác động trực tiếp lên **hai endpoints của inter edge**,
không nhân density của mọi intermediate point trên một path. Points đã nằm
chung sub-cluster có internal connectivity 1.

## Kết luận theo từng research question

| RQ | Kết luận dựa trên Core |
|---|---|
| RQ1: giảm density bias? | Association weight-rho thấp hơn về trị tuyệt đối cho Rank trong các settings đã chạy; chưa chứng minh giảm toàn bộ bias hoặc cải thiện clustering nhờ riêng rank information. |
| RQ2: ổn định hơn khi contrast tăng? | Không được hỗ trợ bởi Gaussian final scores: mọi strategy trùng nhau ở ratios 2–32; surrounding không có thứ tự ưu thế nhất quán. |
| RQ3: tốt hơn mean-matched constant? | Có descriptive advantage ở surrounding, rõ nhất ratio 8; chưa có Holm-significant evidence và Gaussian phần lớn bằng nhau. |
| RQ4: attenuation ảnh hưởng thế nào? | Thay đổi raw Typicality, margins và số cuts/modes; B=1 không có cut đúng định lý. Khác biệt upstream thường bị aggregation hấp thụ thành cùng final scores. |
| RQ5: khắc phục limitation? | Không strategy nào khắc phục hoàn toàn surrounding case; Similarity/range-matched có mean tốt hơn Rank ở ratio 64 nhưng uncertainty còn lớn. |
| RQ6: phân biệt affinity tốt hơn? | Density giảm cross PBSim, đồng thời giảm within PBSim. Chưa có bằng chứng tách biệt tốt hơn trong mọi setting. |
| RQ7: giảm false merging do bridge? | Có lợi mô tả ở 10%, có hại ở 20%, neutral ở 0–5%; các bridge 10–20% không thấp rho hơn core trung bình. |
| RQ8: background noise robustness? | Core không chứa background noise. Extended bên dưới cho thấy hướng hiệu ứng thay đổi theo k, không có corrected significant advantage; không suy ra robustness từ bridge-only runs. |
| RQ9: làm yếu legitimate low-density connections? | Within PBSim giảm trực tiếp, nhưng chưa thấy tăng false splitting giữa hai variants trong Core legitimate settings. |
| RQ10: bottleneck và final W? | C và PBSim thay đổi với cùng upstream; thay đổi bottleneck có thể giúp, trung tính hoặc làm xấu partition. Không có bảo đảm monotonic improvement. |

## Trạng thái các hypotheses

Các nhãn sau nói về phạm vi dữ liệu này, không phải chứng minh hoặc bác bỏ
khẳng định phổ quát.

| Hypothesis | Trạng thái | Căn cứ và giới hạn |
|---|---|---|
| H1: Rank giảm dependence của weight vào local density | Hypothesis partially supported | Descriptive correlations và class-wise weights hỗ trợ cơ chế; chưa tách hoàn toàn scale/distribution effects. |
| H2: Rank có performance ổn định tốt hơn khi imbalance tăng | Hypothesis not supported | Gaussian scores bằng controls ở ratios 2–32; surrounding thay đổi thứ tự. |
| H3: Similarity gây khác biệt Typicality giữa vùng dày/thưa | Hypothesis partially supported | Weight và raw Typicality theo class khác nhau; association không đủ chứng minh causal density bias trong final scores. |
| H4: Rank tốt hơn Uniform-Matched sau kiểm soát mean | Insufficient evidence | Một số descriptive gains và bootstrap CI tích cực, nhưng không test nào qua Holm. |
| H5: Rank không giải quyết mọi extreme discrepancy | Hypothesis partially supported | Surrounding còn lỗi và cross dependencies giữ lại; geometry inspired, có overlap, không exact paper dataset. |
| H6: Density làm giảm weights ở low-density endpoints | Hypothesis supported | Công thức và actual edge diagnostics xác nhận attenuation; đây là direct mechanism, không bảo đảm final quality. |
| H7: NoDensity dễ false merging hơn khi có bridge | Hypothesis not supported | Direction thay đổi; Density tệ hơn ở 20%, uncertainty cao, bridge density giả định không đúng ở các mức lớn. |
| H8: Density có thể làm yếu legitimate connectivity | Hypothesis partially supported | Within PBSim yếu đi; tăng false splitting chưa được hỗ trợ bởi Core. |
| H9: hiệu quả phụ thuộc upstream sub-cluster quality | Insufficient evidence | ACC_upper ceiling được kiểm tra, nhưng toàn bộ B Core có labeled purity=1; không có controlled manipulation của quality để suy luận interaction. |
| H10: Density không cải thiện mọi trường hợp | Hypothesis supported | Nhiều ties và negative sample result ở bridge 20%; không suy ra ưu thế chung của NoDensity. |

## Hạn chế và nội dung nên đưa vào báo cáo chính

Synthetic data không đại diện mọi real-world distribution. Gaussian theoretical
peak ratio là sigma_low^2/sigma_high^2, còn estimated rho contrast nhỏ hơn nhiều:
tại ratio 32, mean class-density ratio theo TANGO chỉ khoảng 1.06808. SNN rho
không phải calibrated probability density; không được thay peak-density ratio
bằng giá trị này hoặc ngược lại. Gaussian separation/(sum sigmas) được giữ ở
2.5, nhưng absolute separation và class-specific overlap vẫn thay đổi. Annulus
outer radius thay đổi cùng ratio; Gaussian tails overlap annulus. Khó khăn
surrounding không chỉ do một density mechanism.

Core chỉ có k=20, K biết trước, một spectral seed và 10 dataset realizations
mỗi setting. Range matching không khớp mean/distribution và Uniform-Matched
không khớp path products. Mixed/nuisance-only sub-clusters ảnh hưởng coverage.
Trong Core mọi run feasible; điều này không phủ nhận mathematical q<K trên
inputs khác, đã xuất hiện trong smoke và được xử lý có status riêng. CI ở n=10
và Holm với nhiều tests có power hạn chế. Không có real-world validation trong
các số liệu Core trình bày ở đây.

Ba findings phù hợp nhất cho IEEE report: (1) Rank giảm association weight-rho
nhưng không tạo ưu thế final score trên Gaussian controlled settings; (2)
Uniform xác nhận vai trò attenuation trong mode formation, trong khi downstream
aggregation có thể xóa khác biệt final scores; (3) density weighting giảm cả
cross và legitimate within connectivity, có negative result ở bridge 20%, và
bridge density theo estimator phải được kiểm chứng thay vì giả định.

Figures nên ưu tiên:
[A2 performance](../results/exp05_custom_ablation/core/EXP05A/figures/A2_performance.pdf),
[A3 weights](../results/exp05_custom_ablation/core/EXP05A/figures/A3_weights.pdf),
[A9 limitation](../results/exp05_custom_ablation/core/EXP05A/figures/A9_limitation.pdf),
[B2 performance](../results/exp05_custom_ablation/core/EXP05B/figures/B2_performance.pdf),
[B5 affinity](../results/exp05_custom_ablation/core/EXP05B/figures/B5_affinities.pdf)
và [B8 pair errors](../results/exp05_custom_ablation/core/EXP05B/figures/B8_errors.pdf).
Tất cả được tạo từ artifacts thực nghiệm, không sao chép figures từ paper.

## Extended: multi-k, non-convex geometry và background noise

Extended được hoàn tất sau Core với protocol riêng `EXP05-extended-v1`, seeds
110–119, shared k∈{10,20,30,50} và source/package hash giống Core. Configuration
SHA256 là `9c6d7f48d31323ccb7c999c739f2709b5506d0fa627c88075a14fdb7f8fd5fb0`.
Toàn bộ **1,000 cấu hình đã đạt terminal status**: EXP05A 598 completed và hai
`insufficient_subclusters` trên 600 scheduled; EXP05B 400/400 completed. Không
có implementation failure. Hai infeasible runs là surrounding ratio 64,
k=50, seed 112 của Uniform và Uniform-Matched: q=1<K=2. Final ARI/NMI/ACC
được để missing, không giả lập bằng 0 hoặc thay k/K. Thành công 9/10 ở hai
variant-setting đó; các mean score tương ứng chỉ điều kiện trên chín valid runs.

Các k values dùng cùng realizations trong cohort Extended, nên không được xem
40 k×seed observations như 40 independent datasets. Core và Extended dùng
seeds khác nhau: không so mean k=20 của hai cohort như một controlled change.
Moons ratio 4 là nominal sampling ratio (200 và 50 samples trên hai arcs),
không phải Gaussian peak-density ratio 4. SNN/density/leader rules giữ nguyên.

| Extended family | k | Rank ARI | Similarity ARI | Scale-Matched ARI | Uniform/Uniform-Matched ARI |
|---|---:|---:|---:|---:|---:|
| Gaussian ratio 16 | 10 | .94579 | .94579 | .94579 | .94579 |
| Gaussian ratio 16 | 20 | .95861 | .95861 | .95861 | .95861 |
| Gaussian ratio 16 | 30 | .95472 | .95472 | .95472 | .95472 |
| Gaussian ratio 16 | 50 | .94029 | .94029 | .94597 | .94029 |
| Moons sampling ratio 4 | 10 | .92416 | 1 | 1 | .92416 |
| Moons sampling ratio 4 | 20 | .89554 | .99447 | .99447 | .67452 |
| Moons sampling ratio 4 | 30 | .61728 | .90047 | .90047 | .00908 |
| Moons sampling ratio 4 | 50 | .45814 | .67410 | .60412 | .06206 |
| Surrounding ratio 64 | 10 | .57064 | .50760 | .52744 | .51616 |
| Surrounding ratio 64 | 20 | .67252 | .71449 | .71449 | .64896 |
| Surrounding ratio 64 | 30 | .69793 | .70523 | .70523 | .63693 |
| Surrounding ratio 64 | 50 | .55551 | .64761 | .64173 | .06258 (9/10 valid) |

Moons k=30 cho Rank-Similarity mean difference=-.28320, bootstrap CI
[-.56724,-.09235], permutation p=.25 và Holm p=1. Tại k=50, difference=-.21596,
CI [-.46580,-.01582], permutation p=.125 và Holm p=1. Không dùng CI để tuyên
bố significance trái analysis plan. Holm trên 144 A tests có minimum .5625;
không test nào qua .05. Extended củng cố kết luận mô tả rằng final behavior
phụ thuộc geometry/k và Rank không luôn thắng, nhưng không xác nhận universal
superiority của Similarity.

EXP05B Extended giữ bridge ratio=.10 và thêm background-noise/core ratios
.05,.10,.20,.30, cùng labeled legitimate ratio=.10. Nuisance vẫn tham gia
clustering và chỉ core/legitimate points được tính external metrics.

| Noise ratio | k=10 Density / NoDensity ARI | k=20 | k=30 | k=50 |
|---|---:|---:|---:|---:|
| .05 | .56157 / .55116 | .77549 / .88648 | .99800 / .74214 | 1 / 1 |
| .10 | .57683 / .62372 | .67832 / .87016 | .99700 / .83792 | 1 / 1 |
| .20 | .58655 / .65419 | .70576 / .88188 | .97363 / .82902 | 1 / .99900 |
| .30 | .57279 / .68880 | .55710 / .84563 | .79700 / .80403 | 1 / .95742 |

Legitimate ratio .10 đạt ARI/NMI/ACC=1 ở cả hai variants cho mọi k trong cohort
này. Noise effect direction thay đổi: k=20 có mean NoDensity cao hơn ở cả bốn
noise levels; k=30 có mean Density cao hơn ở ba mức đầu; k=50 phần lớn gần
trần scores. Chẳng hạn noise .05/k=30 có paired difference=.25587, CI
[.07758,.47005], permutation p=.125 và Holm p=1. Tất cả 60 B tests có Holm p=1.
Không đủ bằng chứng ưu thế noise robustness sau correction; không chọn best k
để đại diện một variant. Trong 400 B records có 18 records chứa mixed labeled
sub-clusters, với minimum ACC_upper=.995; quality chưa được manipulated độc
lập nên H9 vẫn là **Insufficient evidence** cho một causal interaction claim.

RQ8 hiện có dữ liệu Extended nhưng kết luận là không có dominance nhất quán
theo k và chưa có corrected statistical evidence. Các trạng thái hypotheses
dựa trên Core ở trên không được nâng cấp chỉ vì đã mở rộng phạm vi. Các bảng
NMI/ACC, SD, CI, failure counts và mechanism diagnostics đầy đủ nằm trong
[Extended A summary](../results/exp05_custom_ablation/extended/EXP05A/summary_results.csv)
và [Extended B summary](../results/exp05_custom_ablation/extended/EXP05B/summary_results.csv).
Real-world validation, các geometry khác như spirals, và quantile-matched
sensitivity không được chạy; không trình bày như đã hoàn tất. Hai W&B Extended
runs cũng offline và chưa sync.
