# Chuyển notebook thực nghiệm sang Jupyter và Google Colab

Ngày cập nhật: 14/12/2026 (Asia/Saigon).

Giảng viên đã chính thức chấp thuận Jupyter Notebook + Google Colab vì nền tảng cũ
đang waitlist và không đáp ứng thời hạn đồ án. Quyết định trong `AGENTS.md`
ưu tiên hơn yêu cầu nền tảng của `clustering-paper.md`; các yêu cầu khoa học,
liêm chính học thuật, reproducibility và W&B được giữ nguyên.

## Kiểm kê và phạm vi

| File notebook cũ | File notebook hiện hành | Runner Python giữ nguyên |
| --- | --- | --- |
| `notebooks/01_synthetic_datasets.py` | [01_synthetic_datasets.ipynb](../notebooks/01_synthetic_datasets.ipynb) | `experiments.exp01_synthetic` |
| `notebooks/02_real_world_benchmark.py` | [02_real_world_benchmark.ipynb](../notebooks/02_real_world_benchmark.ipynb) | `experiments.exp02_benchmark` |
| `notebooks/03_parameter_sensitivity.py` | [03_parameter_sensitivity.ipynb](../notebooks/03_parameter_sensitivity.ipynb) | `experiments.exp03_sensitivity` |
| `notebooks/04_original_ablation.py` | [04_original_ablation.ipynb](../notebooks/04_original_ablation.ipynb) | `experiments.exp04_ablation` |
| `notebooks/05a_dependency_weighting.py` | [05a_dependency_weighting.ipynb](../notebooks/05a_dependency_weighting.ipynb) | `experiments.exp05_ablation --study A` |
| `notebooks/05b_density_weighting.py` | [05b_density_weighting.ipynb](../notebooks/05b_density_weighting.ipynb) | `experiments.exp05_ablation --study B` |
| `notebooks/00_algorithm_debug.ipynb` | [00_algorithm_debug.ipynb](../notebooks/00_algorithm_debug.ipynb) | Debug pipeline import từ `src/` |

Sáu file `.py` đầu là notebook của nền tảng cũ, không phải module thuật toán.
`src/*.py`, `experiments/*.py`, scripts chạy/kiểm tra và configs tiếp tục là
Python/JSON; không chuyển thành notebook. Các notebook mới dùng Markdown Cell
cho mục tiêu, công thức, protocol, đánh giá và diễn giải; Code Cell thực hiện
thiết lập môi trường, cấu hình, import, xác minh artifacts và trình bày kết quả.

## Các bất biến khoa học

Không đổi công thức hoặc stages TANGO, cách tạo/chọn dữ liệu, hyperparameters,
random seeds, preprocessing, chọn configuration, ARI, NMI arithmetic hay ACC
Hungarian. Default core và cách diễn giải normalized aggregation riêng của
EXP05 được giữ nguyên. Các trạng thái pending, invalid, unavailable, failed và
insufficient_subclusters vẫn được báo đúng; không thay score thiếu bằng số 0
hoặc score trong paper. Kết quả/checkpoints và W&B offline đã có được giữ lại.

EXP01–EXP04 tiếp tục dùng các runner độc lập và loader xác minh provenance;
Run All mặc định xem artifacts. EXP05 tiếp tục dùng loader xác minh nguồn,
config và hash; smoke là chế độ riêng, dùng output riêng và W&B offline.
W&B online/sync cần tài khoản và project/entity thật. Không lưu API key trong
notebook hay Git; không có public URL được tự tạo trong đợt chuyển đổi.

## Thiết lập Colab và chạy độc lập

1. Mở một file `.ipynb` trong Google Colab và đưa toàn bộ checkout vào runtime,
   qua upload hoặc clone từ URL thật của nhóm. Giữ `src/`, `experiments/`,
   `scripts/`, `configs/`, `references/` và các artifacts muốn xem cùng checkout.
2. Đặt `TANGO_PROJECT_ROOT` tới checkout hoặc chuyển cwd về project root.
   Mỗi notebook tìm root từ cấu hình/ancestors; không phụ thuộc đường dẫn Windows
   hay state đã chạy ở notebook khác.
3. Dùng `requirements-colab.txt` cho Linux. Khởi động lại runtime sau cài đặt
   nếu cần, rồi **Run All** từ đầu. Không dùng Windows freeze có `pywinpty`.
4. Đọc configuration và output provenance trước khi diễn giải kết quả. Thiếu
   artifacts thì notebook hiển thị pending. Dùng runner/mode được tài liệu hóa
   để tạo smoke hoặc full output mới, không ghi đè scope khoa học đã có.

Phiên bản thư viện số khác có thể làm fingerprint không khớp; giữ output cũ và
chạy vào thư mục mới theo cấu hình đã đóng băng. Không nới kiểm tra hash để làm
kết quả cũ có vẻ hợp lệ. Colab không cần GPU hoặc mount Drive.

## Kiểm tra chuyển đổi và bằng chứng

File notebook cũ chỉ được xóa sau khi đã đối chiếu logic và kiểm tra thực thi
notebook thay thế. Cần phân biệt schema/compile, fresh-kernel Run All, smoke
thực sự chạy thuật toán và hosted execution. Fresh-kernel validation lưu
executed `.ipynb`, logs và hash; không diễn giải các HTML/session logs của nền
tảng cũ thành kiểm tra notebook Jupyter mới.

```powershell
.\.venv\Scripts\python.exe -m scripts.validate_reproduction_notebooks
.\.venv\Scripts\python.exe -m scripts.validate_exp05_notebooks
.\.venv\Scripts\python.exe scripts\execute_debug_notebook.py --runs 2
```

Đã hoàn tất kiểm tra trước khi xóa sáu file notebook `.py`:

| Phạm vi | Kết quả | Evidence |
| --- | --- | --- |
| EXP01–EXP04, thiếu artifacts | 4/4 Run All thành công, hiển thị thiếu/invalid đúng | `results/notebook_platform_migration/reproduction_missing/validation.json` |
| EXP01–EXP04, chạy smoke thật | 4/4 Run All thành công, W&B offline | `results/notebook_platform_migration/reproduction_smoke/validation.json` |
| EXP05, Core thật | 2/2 Run All thành công, xác minh 450 A + 160 B records | `results/exp05_custom_ablation/jupyter_notebook_validation/validation.json` |
| EXP05, thiếu artifacts | 2/2 Run All thành công | `results/exp05_custom_ablation/missing_artifact_jupyter_validation/validation.json` |
| EXP05, chạy smoke thật | 2/2 Run All thành công, W&B offline; A: 18 completed + 2 infeasible, B: 8 completed | `results/exp05_custom_ablation/smoke_jupyter_validation_workspace/validation.json` |
| Debug | Hai kernel sạch, cùng metrics/invariants; 15 code cells gốc giống hệt | `results/validation/notebook_validation.json`, `results/notebook_platform_migration/debug_equivalence.json` |
| Test suite hiện có | 227 passed, 8 warnings về graph không liên thông | `results/notebook_platform_migration/test_summary.json` |

Đối chiếu AST/UI chứng minh 16 trường hợp EXP01–EXP04 giữ nguyên chọn run,
loader/experiment identity, bảng, hình và việc giữ lại kết quả có provenance sai.
Đối chiếu EXP05 giữ nguyên manifest, toàn bộ records, summary/mechanism/statistics,
figure selection và report paths trên Core và trường hợp thiếu artifacts.
Evidence: `results/notebook_platform_migration/equivalence.json` và
`results/notebook_migration/exp05_equivalence.json`. SHA256 của **29 file nguồn
và config khoa học** giống hệt trước chuyển đổi; không sửa `src/`, `experiments/`
hoặc configs trong đợt này.

Sáu file cũ đã được lưu đúng byte trong
`results/notebook_platform_migration/legacy_notebooks.zip`; việc xóa chỉ diễn ra
sau mọi gate tương đương/thực thi, ghi tại `results/notebook_platform_migration/removal.json`.
Các validators lưu executed `.ipynb`, HTML, logs và hash của notebook nguồn hiện hành.
Sau đó các session cache và log/export riêng của nền tảng cũ đã được dọn;
script đối chiếu một lần cũng được loại khỏi workflow hiện hành. Archive và
hai bộ kết quả đối chiếu nêu trên tiếp tục được giữ làm bằng chứng.
Xem [hồ sơ dọn nền tảng cũ](platform_cleanup.md) để biết phạm vi và kiểm tra cuối.
Nhánh smoke EXP05 dùng các thư mục W&B data/cache/config trong workspace theo
hướng dẫn có sẵn; xử lý lỗi tạo file tạm trên Windows không thay đổi tracking,
runner hoặc tính toán khoa học. Chẩn đoán lần chạy ban đầu được giữ tại
`results/notebook_migration/wandb_initial_hang.json`.

**Chưa chạy trực tiếp trên Google Colab** trong phiên này; không có link hosted
đã xác minh. Cả bảy notebook có bootstrap độc lập và dependency Linux được pin;
14 pin khớp môi trường local đã kiểm tra. Trên Colab vẫn cần đưa toàn bộ checkout
vào runtime và thiết lập môi trường trước Run All. [Hướng dẫn EXP01–EXP04](reproduction_execution.md)
và [hướng dẫn EXP05](exp05_reproducibility.md) là lệnh chạy hiện hành.
`results/` được ignore theo quy tắc có sẵn; cần giữ bộ evidence/artifacts kèm bản nộp.

## Tiếp tục kế hoạch

Sau khi kiểm tra chuyển đổi, tiếp tục đúng checkpoints và phạm vi còn dở theo
[continuation status](continuation_status.md) và [delivery record EXP05](exp05_delivery.md).
Việc thay giao diện notebook không tự làm kết quả thiếu baseline thành
FULL_REPRODUCTION và không thay đổi thiết kế thực nghiệm.

EXP02 hiện có vẫn chạy với nguồn cũ đã import. Các checkpoint EXP01–EXP04 có
fingerprint trước phần mở rộng EXP05; không thể resume chúng bằng nguồn mới.
Đã xác minh và khôi phục đúng **19 file** từ Git revision
`3812d7c5c44db356dee0f35e1315f5a9242739fb` vào snapshot riêng trong
`results/frozen_reproduction/a87b075f9dec265cc5bbf24e9a3b4b1b49779c9633866ca5ae2dc9d8ec4de583/`.
EXP03 trong snapshot đã validate thành công 612 configurations/1224 artifacts
và Run All notebook thành công với outputs thật.
Supervisor mới đã khởi chạy ẩn, đang chờ wrapper/lock cũ; sau đó tiếp tục grid,
kiểm tra predictions, bốn notebook Jupyter, W&B offline và báo cáo đúng nguồn.
Theo dõi state trong [continuation status](continuation_status.md); không nới
fingerprint, không dừng process cũ và không chạy trùng output.
