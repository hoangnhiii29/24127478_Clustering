# Google Colab: setup, artifact review và fresh execution

Hướng dẫn cho bảy experimental notebooks và debug notebook. Chưa có verified hosted Colab execution hoặc public W&B URLs. Local fresh-kernel review, hosted artifact review và hosted fresh scientific execution là ba loại evidence khác nhau.

## Chuẩn bị source và artifacts

Source cần được review, commit và push bởi người dùng. Lấy **SHA đầy đủ 40 ký tự của commit thực sự đã push**; HEAD cũ không đại diện uncommitted changes. Mỗi notebook phải đi cùng `src/`, `experiments/`, `scripts/`, `configs/`, `references/` và `requirements-colab.txt` từ cùng checkout. Không cần cài Marimo hoặc dùng Molab.

Historical review cần [bundle index](../reports/release_preparation/ARTIFACT_BUNDLE_INDEX.json), SHA256 và một URL HTTPS thực tế. Hiện tám local bundles chưa upload, `download_url=null`; cần người dùng publish trước khi runtime sạch tải được. Không coi thao tác chuẩn bị bundle là hosted execution.

| Notebook | Bundle ID | Scope |
|---|---|---|
| 01 | `exp01_full` | 536 historical records |
| 02 | `exp02_reported` hoặc `exp02_grid` | Fixed published settings hoặc supported-method grid |
| 03 | `exp03_full` | Latest full sensitivity scope |
| 04 | `exp04_full` | 32 controlled ablation records |
| 05a / 05b | `exp05_core` hoặc `exp05_extended` | Hai seed cohorts/scopes riêng |
| 06 | `exp06_full` | Wine/full Optdigits |
| 00 debug | Không dùng bundle | Supplementary demonstration, output mới |

EXP03/04 notebook defaults vẫn là checkpoint/smoke cũ. Overrides dưới đây chọn full scopes có trong bundles, không đổi defaults hoặc khoa học.

## Mở notebook và đặt cấu hình trước setup

Mở Google Colab, **File → Open notebook → GitHub**, chọn notebook tại commit đã chốt. CPU đủ cho workflow hiện tại; không cần GPU. Có thể lưu bản notebook làm việc vào Drive để giữ outputs.

Thêm cell đầu, trước shared setup hiện có:

```python
import os
os.environ['TANGO_SOURCE_REF'] = input('Official Git SHA 40 ký tự đã push: ').strip()
os.environ['TANGO_REPO_URL'] = 'https://github.com/hoangnhiii29/24127478_Clustering.git'
os.environ['TANGO_PROJECT_ROOT'] = '/content/TANGO_Project'
os.environ['TANGO_WORKFLOW_MODE'] = 'historical_review'
os.environ['TANGO_PREPARE_DATA'] = '1'  # EXP01–04; đặt '0' cho EXP05/06/debug.
BUNDLE_ID = 'exp02_grid'              # Chọn đúng ID theo bảng.
```

Workflow/fresh/resume phải được đặt **trước shared setup**, vì setup lưu biến `WORKFLOW_MODE`. Sau khi đổi workflow, restart session và Run All từ đầu.

Chạy setup cell sẵn có: nó clone nếu chưa có checkout, kiểm immutable source pin, cài `requirements-colab.txt`, kiểm Python >=3.11/pinned package versions và import roots. Không dùng Windows `requirements.txt` trên Colab. Nếu numerical packages đã được import bằng phiên bản khác, restart runtime rồi Run All. Nếu dependency pin không cài được trên runtime thực tế, giữ lỗi và environment; không tự đổi pins rồi gọi đó là cùng experiment.

```python
import subprocess, sys
print(subprocess.check_output(['git', '-C', str(project_root), 'rev-parse', 'HEAD'], text=True).strip())
import src.model
print(src.model.__file__)
subprocess.run([sys.executable, '-m', 'pip', 'check'], check=True)
```

Import phải từ checkout hiện tại. Không import producer snapshot hoặc author implementation vào production.

## Dữ liệu

EXP01–04: shared setup chạy `scripts.prepare_datasets` khi `TANGO_PREPARE_DATA=1`; helper chỉ tải author-provided data assets tại fixed revision, kiểm blob/checksums. Không tải thuật toán tác giả.

EXP05 fresh sinh synthetic data từ configs; saved arrays có trong bundle review. EXP06 review dùng saved Wine/full Optdigits NPZ trong bundle. Fresh EXP06 dùng Wine178×13 và full Optdigits5620×64; không thay bằng sklearn digits1797 mẫu. Nguồn/checksums nằm trong [dataset provenance](dataset_and_baseline_provenance.md).

## Tải và strict-review historical bundle

Thêm cell sau shared setup, trước experiment configuration/loading. Mỗi bundle giải nén vào một root mới; không merge hoặc overwrite canonical runs:

```python
import hashlib, json
from pathlib import Path
from src.provenance import review_run

if WORKFLOW_MODE == 'historical_review':
    index_path = project_root / 'reports/release_preparation/ARTIFACT_BUNDLE_INDEX.json'
    index = json.loads(index_path.read_text(encoding='utf-8'))
    selected = [b for b in index['bundles'] if b['bundle_id'] == BUNDLE_ID]
    if len(selected) != 1:
        raise ValueError('Chọn đúng một bundle ID từ index')
    item = selected[0]
    asset_root = Path('/content/tango_artifacts') / BUNDLE_ID
    if not asset_root.exists():
        url = item.get('download_url') or input('Direct HTTPS URL thật của bundle đã publish: ').strip()
        subprocess.run([sys.executable, '-m', 'scripts.fetch_artifact_bundle',
                        '--url', url, '--sha256', item['sha256'],
                        '--destination', str(asset_root)], cwd=project_root, check=True)
    run_directory = asset_root / item['run_root_relative']
    producer_directory = asset_root / item['source_root_relative']
    if hashlib.sha256((run_directory / 'manifest.json').read_bytes()).hexdigest() != item['manifest_sha256']:
        raise ValueError('Manifest không khớp release index')
    verified = review_run(run_directory, producer_directory, project_root)
    assert verified['valid'], verified
    os.environ['TANGO_HISTORICAL_SOURCE'] = str(producer_directory)
    os.environ['TANGO_RUN_DIR'] = str(run_directory)
    os.environ['TANGO_EXP05_OUTPUT'] = str(run_directory)
    os.environ['TANGO_EXP06_OUTPUT_DIR'] = str(run_directory)
    os.environ['TANGO_EXP06_MODE'] = 'load_results'
    os.environ['TANGO_REVIEW_SCOPE'] = 'full'
    os.environ['TANGO_BENCHMARK_STAGE'] = 'grid' if BUNDLE_ID == 'exp02_grid' else 'reported'
    os.environ['TANGO_EXP06_USE_DRIVE'] = '0'
    print(BUNDLE_ID, verified)
```

Nếu root tồn tại từ Run All trước, vẫn strict-review lại; sai/missing files phải fail. Dùng root mới để tải lại, không sửa hashes/manifests. Bundle đã mang exact producer bytes; không cần checkout/import historical implementation. Với archive local đã tải, `scripts.fetch_artifact_bundle.extract_verified(path, sha256, new_destination)` dùng cùng integrity/safe-extraction checks.

Restart session → Run All. Chỉ ghi scientific review thành công khi scope đúng, provenance valid, bảng có actual rows và hình render. Pending/withheld branch exit0 không đủ. Lưu executed notebook/log cùng source/data/bundle identity và loại thao tác. Xem [scope/terminal accounting](results_and_limitations.md).

Debug không dùng bundle: đặt `TANGO_PREPARE_DATA=0`, output `TANGO_DEBUG_OUTPUT` mới, rồi Run All. Debug tạo offline W&B record của demonstration, không phải paper reproduction.

## Fresh smoke và full

Dùng session/bản notebook riêng. Trong **cell đầu trước shared setup**, bỏ review overrides và chọn output mới:

```python
import os, time
for key in ('TANGO_RUN_DIR', 'TANGO_HISTORICAL_SOURCE', 'TANGO_EXP05_OUTPUT',
            'TANGO_EXP06_OUTPUT_DIR', 'TANGO_EXPERIMENT_OUTPUT'):
    os.environ.pop(key, None)
os.environ['TANGO_WORKFLOW_MODE'] = 'fresh'
os.environ['TANGO_WANDB_MODE'] = 'offline'
os.environ['TANGO_EXP06_WANDB_MODE'] = 'offline'
os.environ['WANDB_MODE'] = 'offline'
tag = str(time.time_ns())
```

| Notebook | Smoke selector | Output |
|---|---|---|
| 01–04 | `TANGO_EXECUTION_MODE='smoke'`; EXP02 stage `'reported'`/`'grid'` rõ ràng | `TANGO_EXPERIMENT_OUTPUT='/content/fresh_exp02_'+tag` (đổi tên theo study) |
| 05a/b | `TANGO_EXECUTION_SCOPE='smoke'` | `TANGO_EXPERIMENT_OUTPUT` mới cho mỗi study |
| 06 | `TANGO_EXP06_MODE='smoke'` | `TANGO_EXP06_OUTPUT_DIR='/content/fresh_exp06_'+tag` |

Giữ setup source pin, data preparation và frozen config. Không dùng historical output làm fresh destination. Smoke chỉ kiểm pipeline. Full execution là lựa chọn riêng: EXP01–04 dùng execution mode `full`, EXP05 dùng scope `core`/`extended`, EXP06 mode `full`. Không tự chạy lại full grids để hoàn tất cleanup; quadratic affinities/resource limits vẫn tồn tại.

## Lưu và compatible resume

`/content` là tạm thời; notebook save không tự lưu toàn filesystem. Trước job dài có thể mount Drive và chọn fresh output trên đó. Giữ manifest, configurations, predictions/arrays, tables/figures, actual environment/config/data/source identities và W&B offline directories.

Để resume, đặt `TANGO_WORKFLOW_MODE='resume'` trong cell đầu trước setup, dùng đúng output path đã lưu và cùng source/config/data/numerical environment. EXP06 giữ `TANGO_EXP06_MODE='smoke'` hoặc `'full'` của run gốc; không đặt mode EXP06 thành `resume`. EXP01–04/EXP05 dùng explicit `TANGO_EXPERIMENT_OUTPUT`. Giữ stage/scope gốc. Nếu identity mismatch, bảo toàn run cũ và tạo output mới; không sửa fingerprint để nối Windows historical run trên Linux.

## W&B và bằng chứng public

Offline là lựa chọn khi chưa xác thực. Không xóa offline runs. Sau khi bạn chọn đúng runs và cho phép công khai, dùng authentication của mình rồi sync từng actual `offline-run-*` directory. Không ghi key trong code/output/Git. Chỉ điền project/run URL sau khi kiểm public visibility.

Bundles giữ tracking receipts nhưng loại raw `wandb/` và tracking caches. Muốn sync historical runs cần original offline directories còn local; extracted bundle không thay thế chúng. Fresh Colab tạo records mới. EXP05 có thể đặt tracking ngoài scientific output trong `results/exp05_custom_ablation/wandb_local`.

Lưu/share bản notebook thực sự đã execute; ghi rõ hosted artifact review hay fresh smoke/full. Chưa có bằng chứng đó thì giữ trạng thái chưa xác minh. Author-code comparison, `Report.pdf`, thông tin sinh viên và các public links còn được liệt kê trong [submission limitations](results_and_limitations.md).
