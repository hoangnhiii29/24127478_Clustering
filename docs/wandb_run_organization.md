# Sắp xếp existing W&B runs

Utility: `scripts/organize_wandb_runs.py`. Chỉ bảo trì metadata của project
`nhnhi2436-faculty-of-it-university-of-science-vnuhcm/tango_reproduction`.
Trạng thái hiện tại: apply đã dừng sau pilot `000nbee1` do API description đổi
cùng tên. Không chạy apply/rollback theo các ví dụ dưới đây khi chưa có policy
mới được review và phê duyệt; guard hiện tại vẫn nghiêm ngặt.
Không import scientific modules, không chạy notebook/clustering, không tạo,
xóa, merge, duplicate hay upload lại runs. Mọi lệnh dưới đây chạy từ Git root
với Python trong `.venv` đã có W&B. Không đưa API key vào lệnh hay file.

## Audit nguồn và nguyên nhân tên hex

- `src/experiment_store.py:84`: `stable_digest` dùng SHA256 của canonical JSON.
- `experiments/common.py:322`: `config_id` bind experiment, scope, stage,
  computation identity và execution settings. Computation bind dataset checksum,
  preprocessing, algorithm, variant, parameters, seed, implementation và thread limit.
- `src/experiment_store.py:235`: tracker EXP01–04 đặt
  `name=record["config_id"][:16]`. Không truyền `id`; W&B cấp run ID riêng.
  Vì thế chuỗi hex là display name của configuration fingerprint, không phải
  W&B run ID. Không thay đổi cả hai loại fingerprint hay run ID.
- Config remote của tracker này có experiment/dataset/algorithm/variant/
  parameters/seed/implementation_version/dataset_checksum/environment; **không
  có scope, stage hay full config_id**. Summary có ARI/NMI/ACC/runtime, số modes/
  clusters, execution_status và lỗi nếu có. Tracking receipt local bind full
  config_id với W&B `id`, mode, directory và URL.
- `experiments/exp05_ablation.py:93`: một run cho mỗi study trong invocation;
  config chứa toàn protocol, source_hash, config_hash và environment. Group
  EXP05A/B phân biệt study; `protocol.scope` phân biệt smoke/core/extended.
  Mỗi run bao gồm nhiều datasets, strategies và seeds trong các tables/history.
- `scripts/log_exp05_wandb.py`: supplemental export có study/scope và verified
  manifest hashes; không thay thế tracking gốc. Hai export của cùng study/scope
  là hai records riêng, không được merge hoặc xóa.
- `experiments/exp06_new_datasets.py:313`: một run cho batch các records chưa có
  trong ledger. `id=stable_digest(pending_record_signatures)[:16]`; display name
  là `EXP06-<mode>-<identity>`. Config chứa experiment_id/mode/source_version/
  frozen config. Batch có thể chứa nhiều datasets/methods/seeds, không được
  gán tên như một configuration riêng.
- `scripts/log_reproduction_wandb.py`: exporter legacy tạo một run cho cả
  manifest; tên theo output directory, config chứa execution_mode/stage/seed/
  manifest hash, table chứa nhiều configurations. Không nhầm với tracker từng row.
- DEBUG trong `notebooks/00_algorithm_debug.ipynb` và builder tương ứng tạo một
  diagnostic run, tên `algorithm-debug`, group DEBUG; config có dataset,
  parameters, seed, checksum, source_identity và numerical_environment.
- `src/wandb_tracking.py` giữ offline fallback; `src/notebook_controls.py` và
  `scripts/notebook_control_cells.py` quản lý fresh/resume/historical_review,
  scope/stage/session receipts. `wandb.init` tập trung trong wrapper và các
  exporters. Logging dùng `run.log`, kết thúc qua context manager; không yêu cầu
  có lời gọi `wandb.log()` hoặc `wandb.finish()` cấp module.

Resume và provenance đọc manifest/checkpoint/config_id/implementation hashes,
không lookup theo remote display name. EXP06 dùng ledger signatures và batch ID.
Đổi display name giữ các identity này. Resume tương lai có thể tạo thêm tracking
records hoặc đặt lại tên từ code hiện hành; utility không sửa runners để thay
đổi hành vi đó. Historical review không sinh fresh W&B evidence.

Đã đọc AGENTS.md, clustering-paper.md, configs/paper_protocol.json, configs EXP05/
EXP06, references/historical_runs.json, baseline/dataset manifests, notebooks,
tracking modules, receipts, docs/google_colab_setup_guide.md,
docs/results_and_limitations.md và các tài liệu reproducibility EXP05/EXP06.
Giới hạn khoa học trong các tài liệu đó vẫn có hiệu lực; W&B `finished` chỉ mô tả
tracking process, không bảo đảm mọi configuration bên trong completed.

## Bằng chứng và quy tắc tên

Không phân loại dựa trên tên hex, đường dẫn output, thời gian, dataset hay seed.
Thứ tự bằng chứng: config/group remote; receipts khớp immutable run ID và
scientific identity; explicit CLI `--mode`/`--stage` trong file
`wandb-metadata.json` của đúng run. File producer được đọc vào RAM qua public
`Run.files()`/`File.url`; chỉ giữ các trường cần thiết và SHA256, không lưu raw
args, signed URLs, credentials hay toàn bộ file. Cache cho phép tiếp tục đọc khi
bị gián đoạn. Cache cũ được chấp nhận khi scientific config digest vẫn khớp;
trước khi apply vẫn cần audit fresh và dừng mọi experiment writers.

DEBUG chỉ suy ra smoke khi đối chiếu đúng notebook bytes trong Git và hash của
controls mà producer đã ghi. Không lấy defaults hiện tại để gán cho producer
không xác minh được. `--mode resume` không tự chứng minh original scope.
`workflow` fresh/historical_review không được tự thêm nếu không có receipt.
Linux, `/content` và việc dùng requirements-colab không chứng minh Google Colab;
tag colab chỉ đề xuất nếu có SDK-recorded Colab notebook URL.

| Tracking unit | Mẫu tên |
|---|---|
| EXP01/03/04 configuration | `<EXP>_<scope>_<dataset>_<method-or-variant>_<parameters>_seed<seed>` |
| EXP02 configuration | `EXP02_<scope>_<reported-or-grid>_<dataset>_<method>_<parameters>_seed<seed>` |
| EXP05A study | `EXP05A_<smoke-core-extended>_DependencyWeight_study` |
| EXP05B study | `EXP05B_<smoke-core-extended>_DensityWeight_study` |
| EXP06 batch | `EXP06_<scope>_batch_<immutable-run-id>` |
| DEBUG diagnostic | `DEBUG_smoke_<dataset>_TANGO_<verified-parameters>_seed<seed>` |
| Legacy manifest export | `<EXP>_<scope>_<stage-if-EXP02>_manifest` |

Dataset/method fields trong CSV giữ giá trị gốc. Display tokens thay separator
không hợp lệ bằng `-`; `Quick Shift` hiển thị `QuickShift`, `TANGO (typicality)`
hiển thị `TANGO-Typicality`, các TANGO-a/b/c giữ riêng. Parameters được sort keys;
seed chỉ xuất hiện khi có trong config. DEBUG chỉ đưa k/K/n/noise vào tên, giữ
đầy đủ parameters trong CSV để tránh lặp dataset, seed và display settings.
Tên dài được rút gọn và dùng run ID;
parameters đầy đủ vẫn có trong mapping. Collision dùng `_id<full-run-id>` cho
mọi member, deterministic qua các lần audit. Không đổi tên khi thiếu hoặc xung
đột experiment/scope/stage/identity. Group/job type/tags hiện có được giữ nguyên.

## Inventory và dry-run

```powershell
.\.venv\Scripts\python.exe -m scripts.organize_wandb_runs dry-run --entity nhnhi2436-faculty-of-it-university-of-science-vnuhcm --project tango_reproduction
```

Đây cũng là default mode khi bỏ `dry-run`. `inventory` xuất cùng bundle chỉ đọc
để xem proposal ngay. API paginator được tiêu thụ hết và kiểm count/duplicate IDs.
API auth dùng thông tin đăng nhập có sẵn; không gọi login, tạo key hoặc ghi key.
SDK local 0.31.3 dùng endpoint CoreWeave mặc định; không ép endpoint W&B legacy.

Để bổ sung producer evidence cho snapshot đã đọc (remote chỉ đọc file metadata):

```powershell
.\.venv\Scripts\python.exe -m scripts.organize_wandb_runs dry-run --entity nhnhi2436-faculty-of-it-university-of-science-vnuhcm --project tango_reproduction --from-inventory reports/wandb_organization/<audit>/remote_inventory.json --read-execution-metadata --execution-cache reports/wandb_organization/producer_metadata_cache --output reports/wandb_organization/<new-audit>
```

`--from-inventory` không liên hệ W&B trừ khi thêm `--read-execution-metadata`.
`--execution-cache` không kèm flag đó chỉ đọc evidence cache local đã có.
Snapshot tái dùng phải được đọc là bằng chứng tại thời điểm snapshot gốc, không
phải kiểm tra trạng thái mới. Bundle có backup, inventory JSON/CSV, mapping,
unresolved/skipped/collision reports, local_evidence, approval manifest và index.
`final_run_index.csv` trong dry-run là index **current/proposed**, chưa áp dụng.
Các file reports được `.gitignore` hiện có loại trừ; không tự commit/push.

## Apply, verify và rollback sau khi được phê duyệt

**Chưa chạy các bước này trong đợt dry-run.** Người dùng phải duyệt chính xác
mapping và approval manifest SHA256; không thêm tags vào cùng approval đổi tên.
CLI yêu cầu entity/project chính xác, SHA256, `--allow-mutations` và
`--sessions-stopped`. Flag cuối là xác nhận của operator rằng mọi notebook và
experiment writers đã dừng; inventory `finished` không chứng minh session khác
đang offline cũng đã dừng.

```powershell
# Chỉ sau approval: chạy pilot 3 runs.
.\.venv\Scripts\python.exe -m scripts.organize_wandb_runs apply --entity nhnhi2436-faculty-of-it-university-of-science-vnuhcm --project tango_reproduction --audit <approved-audit> --approved-manifest-sha256 <approved-digest> --output <operation-directory> --allow-mutations --sessions-stopped
# Tiếp tục cùng journal sau pilot đã verified.
.\.venv\Scripts\python.exe -m scripts.organize_wandb_runs apply --entity nhnhi2436-faculty-of-it-university-of-science-vnuhcm --project tango_reproduction --audit <approved-audit> --approved-manifest-sha256 <approved-digest> --output <operation-directory> --allow-mutations --sessions-stopped --continue-after-pilot
# Read-only verification.
.\.venv\Scripts\python.exe -m scripts.organize_wandb_runs verify --entity nhnhi2436-faculty-of-it-university-of-science-vnuhcm --project tango_reproduction --audit <approved-audit> --approved-manifest-sha256 <approved-digest> --output <operation-directory>
# Rollback chỉ những run có prepared entries từ apply của đúng operation.
.\.venv\Scripts\python.exe -m scripts.organize_wandb_runs rollback --entity nhnhi2436-faculty-of-it-university-of-science-vnuhcm --project tango_reproduction --audit <approved-audit> --approved-manifest-sha256 <approved-digest> --output <operation-directory> --allow-mutations --sessions-stopped
```

Rollback cũng pilot trước rồi dùng `--continue-after-pilot` nếu cần. Giữ nguyên
audit và operation directory. Muốn resume sau lỗi, chạy lại cùng lệnh/journal;
không xóa prepared entries. Target name không có journal chứng minh nguồn gốc
sẽ bị skip. API write không được retry mù; đọc lại để xử lý trường hợp mất response.
Reads có bounded exponential backoff. Authentication/permission errors dừng.

Public `Run.update()` của SDK 0.31.3 còn truyền config/group/tags/notes/description
và gọi summary.update(), dù utility chỉ gán `run.name`. Utility giữ nguyên các
giá trị này, kiểm hashes và reread trước/sau; nếu có sai lệch sẽ dừng ngay.
Không dùng GraphQL mutation riêng, monkeypatch SDK hay undocumented workaround.
Remote pilot đã thử một run và dừng vì description mismatch. Chưa có pilot ba
runs thành công; không coi đường apply là đã được kiểm chứng trên server.

Run set/IDs/URLs/config/summary/provenance/display metadata được đối chiếu toàn
project. Mỗi run có write còn được hash unsampled default history, artifact
references và file checksums trước/sau. Không download mọi artifact payload hoặc
system-event histories; không tuyên bố bảo toàn byte-level cho các phần chưa so.
Public API không có atomic compare-and-swap: external writers vẫn có thể gây race.
Journal fsync lưu prepared/result và lỗi; reports mới nằm trong timestamp folder,
không ghi đè audit trước. Nếu có lỗi giữa chừng, phần còn lại ghi not_processed.
Apply còn so khớp file hashes của scientific/setup source để phát hiện cả các
thay đổi chưa commit sau audit.

## Workspace cho giảng viên

Giữ group hiện hành. Tạo views trên giao diện W&B bằng filter group và tên sau
approval: DEBUG/smoke; EXP01; EXP02 reported; EXP02 grid; EXP03; EXP04;
EXP05A core/extended; EXP05B core/extended; EXP06. Nếu không có run đủ bằng chứng
cho một view, để trống và ghi rõ chưa xác minh, không bổ sung dữ liệu giả.
Tách smoke khỏi full/core/extended. Tách failed/invalid theo execution_status hoặc
status trong table, không chỉ theo W&B state finished. Official scope không tự
động đồng nghĩa thành công hoặc exact paper reproduction.

EXP01–04 có thể dùng config.dataset/algorithm/variant/parameters.k và scalar
ARI/NMI/ACC/runtime_seconds làm bảng/comparison/sensitivity plots. EXP05 phải
đọc per-configuration tables: summary scalar thường chỉ là row cuối, không phải
study mean. EXP06 dùng configurations table và selections/protocol A/B, không
gán một batch cho một dataset. Không tự tính hoặc upload metrics mới để lấp gap.

Không tự sửa workspace qua API trong task này. Dùng giao diện để chọn columns,
filters, grouping và lưu views. Tags đề xuất trong CSV cần approval riêng; không
chuyển chúng thành scientific config. Các group/job type không bị sửa, kể cả
khi SDK có khả năng truyền chúng qua update.

Tài liệu API đối chiếu:
[Public API guide](https://docs.wandb.ai/models/track/public-api-guide),
[Run identifiers](https://github.com/wandb/docs/blob/main/models/runs/run-identifiers.mdx).
Implementation cụ thể cũng đã kiểm tra trực tiếp từ SDK 0.31.3 local.

## Bổ sung 17/12/2026: khôi phục scope EXP03 và fallback tường minh

`--producer-evidence` nhận các ZIP/JSON gốc đã tải từ Drive. Utility đọc vào RAM,
không giải nén ra filesystem, không import code producer, không mở tracking
binaries để sửa hay sync. SHA256 của từng input được lưu để đối chiếu nguyên trạng.
Không truy cập trực tiếp Google Drive hoặc xác minh danh tính Google account.

Scope recovery yêu cầu chuỗi:

1. W&B run ID khớp tracking receipt gốc; receipt bind full config_id và URL.
2. Config ID nằm trong active manifest; checkpoint và tracking.json có hash khớp
   artifact_hashes. Toàn bộ artifact references của manifest được checksum qua ZIP.
3. Tính lại computation_id/config_id theo serialization producer đã ghi, sử dụng
   scope **được khai báo trong manifest/checkpoint**, không dự đoán từ tên hex.
4. Remote config, summary metrics và execution_status khớp checkpoint.
5. Producer-metadata bytes trong archive có SHA256 khớp file đã đọc độc lập từ
   W&B; chỉ `--mode resume` không đủ để suy ra scope.
6. Các session receipts fresh/resume cùng association có explicit scope, pinned
   source revision và frozen-config hashes nhất quán. Source bytes được đọc từ
   Git objects, không chạy source và không sử dụng current defaults để gán scope.

Một kết quả có cùng dataset/k/seed nhưng khác immutable run ID không được join.
Smoke bundle là negative control; kích thước grid và tên directory không quyết
định scope. Nhiều nguồn producer mâu thuẫn khiến scientific scope còn unresolved.

Ví dụ tạo bundle mới từ inventory vừa đọc, dùng cache producer metadata đã có:

```powershell
.\.venv\Scripts\python.exe -m scripts.organize_wandb_runs dry-run --entity nhnhi2436-faculty-of-it-university-of-science-vnuhcm --project tango_reproduction --from-inventory <fresh-inventory>/remote_inventory.json --execution-cache reports/wandb_organization/producer_metadata_cache --previous-audit reports/wandb_organization/20261216_review_final --producer-evidence <original-json-or-zip> <other-original-files> --allow-exp03-scope-unknown --output reports/wandb_organization/<new-version>
```

`--allow-exp03-scope-unknown` là opt-in cho display name, không tạo scientific
scope mới. Khi scope vẫn chưa thể xác minh, tên dùng
`EXP03_scope-unknown_<dataset>_<method>_<verified-parameters>_seed<seed>`; khi không
đủ metadata chi tiết, dùng `EXP03_scope-unknown_resume_<full-run-id>` nếu workflow
resume đã được xác minh. Không giả seed/parameters. Collision thêm `_id<full-ID>`.
Không thêm scope-unknown vào config, tags hoặc grouping; không đổi execution_status.

Các cột tách riêng:

- `scope`: chỉ giá trị khoa học đã xác minh; để trống khi chưa biết.
- `display_name_resolution`: `verified_scope`, `scope_unknown_fallback` hoặc unresolved.
- `scope_provenance_status`: verified producer chain/metadata, unresolved hoặc conflicting evidence.
- `scope_dependent_selection`: fallback luôn `excluded_scope_unknown`; scope đã xác
  minh vẫn chịu các scientific selection rules có sẵn, không tự nhận official success.

`unresolved_runs.csv` bao gồm cả fallback có thể đổi tên nhưng scientific scope
còn unresolved. `cannot_rename_runs.csv` chỉ chứa các trường hợp chưa thể đổi tên
an toàn. Dry-run không được trình bày cosmetic resolution như scientific resolution.

Bundle mới có per-run evidence mapping, EXP03 scope report, input hashes, fallback
report, separate issues và comparison với mapping trước. Các file provenance
được seal cùng mapping/backup trong approval_manifest; loader kiểm tất cả hashes.
1.205 tên đề xuất trước được so sánh, mọi khác biệt phải xuất hiện trong comparison.
Các bundle cũ không được ghi đè. `LATEST_APPROVAL_CANDIDATE.json` chỉ định bundle
mới đang chờ approval; maintenance write gate từ chối candidate đã bị supersede.
Đây không phải approval tự động. Vẫn phải được người dùng duyệt mapping mới trước
pilot ba runs; không đổi group/job type/tags.

Session `evidence_kind=session_setup_only` chỉ xác nhận setup. Các receipts được
cung cấp ghi pip_check_exit=1; không sửa môi trường trong task này. Không có đầy
đủ executed notebook hay signed producer-time chronology, vì vậy không tuyên bố
đã kiểm chứng toàn bộ hosted Run All hoặc mọi khía cạnh scientific provenance.
EXP02 Grid tracking gap và bảy failed scientific configuration records được báo
cáo riêng; không sửa trạng thái hay upload/rerun để lấp gaps.

## Điều tra name/description sau pilot dừng

SDK đang cài được xác minh là 0.31.3. `Run.name` đọc/ghi raw `displayName`;
`run.display_name` truy cập cùng attribute qua snake-to-camel. `description` và
`notes` đi qua `Attrs.__getattr__` tới raw fields riêng, không được name setter
tính lại. Config/summary deserialization không viết lại description. Public
`Run.update()` gửi description/display_name/config/notes/tags/group/jobType rồi
gọi summary.update(); đây không phải field-mask/name-only operation.

Offline probes dùng đúng SDK và RecordingService không có network I/O: sau
`run.name = new`, description vẫn old/independent/null/empty như ban đầu. Fake
request giữ đúng giá trị đó; update response bị bỏ qua, không normalize lại
object. SDK cài local và upstream tag v0.31.3 có AST các methods liên quan khớp;
raw byte hashes khác nhau được báo cáo riêng, không giả định byte-identical.

Inventory mới có 1.220 descriptions bằng current names, gồm 1.219 bằng original
names và một pilot bằng tên mới. Không thấy null/empty/independent descriptions
trong project; notes đều null. Equality chỉ là quan sát, không chứng minh alias
hay user-authorship. Backend schema introspection không mô tả các trường này
là aliases, không đánh dấu description deprecated. Schema không chứng minh
storage independence; semantics backend/core transport vẫn chưa đủ xác minh.

Do đó **chưa chấp nhận Option B** cho phép description tự theo tên. Không có
global ignore rule. `same_protected`, `change_name` và các maintenance gates giữ
nguyên source logic. Helper `assess_presentation_transition` chỉ tạo diagnostics:
pin exact run ID, before/after snapshot hashes, name/description values, phân
biệt missing/null/empty, và phát hiện notes/concurrent changes. Ngay cả exact
proposal match cũng không tạo approval hoặc cho phép mutation/rollback.

Tài liệu chính thức phân biệt project run name và workspace-only Display name:
[run identifiers](https://github.com/wandb/docs/blob/main/models/runs/run-identifiers.mdx).
Chỉ UI được tài liệu đó hướng dẫn cho workspace overrides. Public
wandb-workspaces RunSettings được inspect có color/disabled, chưa tìm thấy
documented bulk name override trong interface đã đọc. Package không được cài
thêm; feature hiện tại của tenant và việc grader thấy đúng shared view chưa
được kiểm chứng. Không sửa workspace state trong investigation.

Khuyến nghị hiện tại: dừng bulk project rename; dùng external run index hoặc
xem xét workspace-only override sau approval riêng và kiểm UI/viewer access.
Không đề nghị global rename pilot mới khi description semantics còn unresolved.

Recovery draft cho riêng `000nbee1` phải đối chiếu current halted snapshot và
journal, giữ original backup, và nêu rõ exact transitions cho cả name và
description về `bc77e773d71f80f9`. Không được áp dụng như exception generic hoặc
coi pilot là untouched. Public name update có thể không khôi phục description
như mong muốn; recovery route chưa được coi là verified/operational. Không chạy
rollback khi chưa có explicit approval và review phần kiểm tra riêng.

Bundle investigation mới nằm ở
`reports/wandb_organization/20261217_name_description_investigation_v1/`.
Approved/apply bundles và journal trước được giữ nguyên. Không đăng ký candidate
global-apply mới vì chưa có policy thay đổi description đủ bằng chứng an toàn.

## Option F: đề xuất riêng cho hai trường presentation

Phần điều tra ở trên ghi quyết định tại thời điểm pilot dừng. Yêu cầu Option F
mới cho phép **chuẩn bị** chính sách chuyển đổi có chủ đích cho `displayName`
và `description`. Equality quan sát được không chứng minh hai trường là aliases.
Chưa được apply, rollback hoặc sửa workspace trong bước chuẩn bị này.

Mặc định vẫn là strict name-only: `same_protected`, `change_name` và `maintenance`
giữ nguyên. Option F dùng loader, guard, manifest và đường thực thi riêng; phải
có `--option-f` cùng SHA256 chính xác của manifest mới. Manifest cũ không được
dùng cho Option F; manifest Option F không được strict loader chấp nhận.

Điều kiện mỗi run:

- Original description là chuỗi không rỗng, bằng **chính xác original name** trong
  backup trước pilot. Missing, null, empty, independent hoặc conflicting đều bị loại.
- Run chưa sửa phải khớp toàn bộ original snapshot, description và notes; run ID
  cùng storage ID được pin. Trạng thái W&B phải `finished`; scientific
  `execution_status` được giữ nguyên, kể cả các configuration có kết quả failed.
- Display name mới bằng đúng tên scientific đã duyệt. Description quan sát sau
  update chỉ được bằng original description hoặc proposed display name.
- Notes, group/job type/tags, config, summary và mọi trường protected còn lại phải
  khớp chính xác. Kiểm history không sampling, artifact references và file checksums
  trước/sau từng update. Giá trị khác làm dừng, không tự rollback hoặc blind retry.

Lệnh ghi tương lai chỉ dùng supported Public API: `run.name = target; run.update()`.
Không set description/notes và không monkey-patch SDK. SDK có thể truyền lại nhiều
trường trong request, vì vậy readback kiểm giá trị của toàn bộ protected snapshot.
Journal ghi `retained_original` hoặc `changed_to_proposed_name` theo thực tế; trường
hợp thứ hai là một thay đổi được đề xuất có chủ đích, không phải unchanged.

`000nbee1` giữ baseline `bc77e773d71f80f9`; current name/description đã là
`EXP03_full_CongressEW_TANGO_k36_seed42`. Candidate ghi rõ trạng thái này và đối
chiếu halted snapshot, original prepared journal, history/artifact/file proofs.
Trong preparation, nó **chưa verified theo Option F**. Chỉ sau approval mới và
fresh checks mới ghi `reconciled_verified` vào **journal mới**. Không ghi vào journal
cũ, không mutate/rollback để lặp pilot, không tính nó vào ba pilot mới.

Chuẩn bị bundle chỉ đọc từ inventory đầy đủ đã tải bằng Public API:

```powershell
.\.venv\Scripts\python.exe scripts/organize_wandb_runs.py plan-option-f `
  --entity nhnhi2436-faculty-of-it-university-of-science-vnuhcm --project tango_reproduction `
  --option-f --output <NEW_REVIEW_DIRECTORY> --original-audit <ORIGINAL_APPROVED_AUDIT> `
  --halted-operation <HALTED_OPERATION> --from-inventory <CURRENT_INVENTORY_JSON> `
  --pilot-reconciliation-input <READ_ONLY_PILOT_INPUT_JSON> --test-results <PASSED_TEST_RESULTS_JSON>
```

Không dùng `--allow-mutations` khi planning. Bundle có transition mapping CSV/JSON
đủ mọi run, typed presence/value phân biệt missing/null/empty; original backup,
journal và evidence được tham chiếu bằng hashes. Current inventory không thay
baseline cũ. Manifest mới seal policy, mapping, original references, reconciliation,
eligibility/exclusions, tests, source revision/bytes, SDK version, pilot plan và
recovery limitations. Tests dùng API giả lập, không tạo remote test runs.

Sau **approval riêng**, người thực thi xác nhận writers đã dừng, kiểm manifest,
source bytes và evidence hashes; reconcile pilot cũ; rồi gọi đường apply riêng
với `--option-f --audit <NEW_CANDIDATE> --approved-manifest-sha256 <NEW_SHA256>`
cùng `--allow-mutations --sessions-stopped --output <NEW_OPERATION_DIRECTORY>`.
Mặc định chỉ ba run mới được pin trong `controlled_pilot_plan.json`; chạy lại
không tự bắt đầu run thứ tư. `--continue-after-pilot` yêu cầu đủ ba success records
và fresh fingerprint checks, sau đó tối đa 100 writes mỗi lần; có thể giảm bằng
`--option-f-batch-size`. `verify --option-f` chỉ đọc remote, xuất báo cáo local
dựa trên journal của operation Option F đã được approve.

Forward approval không cho phép rollback. `rollback --option-f` bị từ chối;
reverse transition cần review và approval riêng cho cả name/description. Không
có atomic compare-and-swap, nên vẫn cần writers dừng. Fingerprints không chứng
minh toàn bộ artifact payload bytes, system-event history hay hosted Run All.
EXP02 Grid gap, bảy failed scientific configurations và giới hạn chứng cứ Colab
được giữ nguyên ở audit trước; không rerun hoặc upload để giải quyết trong task này.

## Revised executable: bounded SDK initialization retry

The latest maintenance revision preserves `option-f-exact-description-transition-v1`,
the strict name-only default, every approved name, and the original metadata backup.
It adds retry handling around Public API construction, where SDK 0.31.3 can wrap
service/transport timeouts in `AuthenticationError` before the existing read retries.

Initialization defaults are five attempts, a 5-second exponential backoff ceiling
multiplied by two, a 60-second maximum wait, a 300-second total retry scheduling
budget, and the existing 15-second API request timeout. Equal jitter chooses a wait
between half and all of each backoff ceiling. No new attempt or wait starts after
the budget; a late successful client is cleaned up rather than used. Supported
synchronous SDK startup/shutdown may overrun the scheduling deadline while returning
safely. This is not a hard process-killing wall-clock timeout. Cleanup time counts
against the budget and cleanup failure stops further attempts.

Only identified transient causes are retried: supported 408/429/500/502/503/504
responses, timeouts, temporary connection errors, and recognized SDK busy,
deadline/cancellation or unavailable-service failures. Confirmed rejection anywhere
in the cause chain wins over a timeout. Unknown authentication failures and confirmed
401/403/permission/credential rejection halt. Supported Retry-After is honored; a wait
beyond the cap/budget halts instead of retrying early. Exception messages, response
bodies, credentials and authentication headers are never included in diagnostics.

Each attempt constructs a fresh supported Public API client. Failed attempts call
public `wandb.teardown()` before any next attempt, including on exhaustion or user
interruption. Maintenance refuses an active `wandb.run`, so cleanup cannot finish or
upload an active scientific run. It does not kill service processes, alter credentials,
change endpoints, modify the SDK or retry mutations through this wrapper.

Settings are configurable with `--sdk-init-attempts`, `--sdk-init-initial-backoff`,
`--sdk-init-multiplier`, `--sdk-init-max-backoff`, `--sdk-init-total-budget`, and
`--sdk-init-request-timeout`. Revised Option F execution requires the exact settings
sealed in `retry_settings.json`; changing them requires a reviewed candidate.

Prepare a source revision offline, using the archived prior executable and passing
mocked maintenance tests. This does not initialize W&B:

```powershell
.\.venv\Scripts\python.exe -B scripts/organize_wandb_runs.py plan-option-f-retry `
  --entity nhnhi2436-faculty-of-it-university-of-science-vnuhcm --project tango_reproduction `
  --option-f --previous-audit <PREVIOUS_OPTION_F_REVIEW> --previous-manifest-sha256 <PREVIOUS_SHA256> `
  --halted-operation <AUTHORITATIVE_OPTION_F_OPERATION> --previous-utility <ARCHIVED_PREVIOUS_UTILITY> `
  --test-results <PASSED_MAINTENANCE_RESULTS_JSON> --output <NEW_VERSIONED_REVIEW>
```

The new bundle keeps the original policy, transition mapping, planning inventory,
backup references and pilot plan byte-identical. The original planning inventory is
historical evidence; `resume_checkpoint.json` separately pins the authoritative
operation identity, journal prefix, processed IDs, pending IDs and original proofs.
Historical source approval is validated against archived prior bytes. Current source,
SDK, tests and documentation must match the new manifest. The old hash cannot approve
new executable bytes. The mutable latest-candidate pointer is updated only after the
new candidate validates; its previous bytes are saved in the new bundle.

After explicit approval of the new exact manifest, run `verify --option-f` against the
same authoritative operation directory and new audit/hash. Then use `apply --option-f
--continue-after-pilot --option-f-batch-size 100` with the existing mutation and
writer-stopped flags. Do not repeat pilot mutations or start a new journal. The original
`operation.json` and historical journal bytes remain unchanged. An
`executable_approval_activated` event appends the approved executable transition.

Successful full verification appends `option_f_verification_completed`, binding the
new approval hash to the native report hash. A fresh gate under the revised approval
is required before the first batch; successful batch post-verification permits the
next batch. New prepared writes or task failures invalidate an earlier gate. A failed
post-check requires read-only verification/reconciliation before another batch.
Every batch still performs the existing complete inventory and deep-fingerprint
checks. Existing bounded read retries and lost-write-response recovery are retained.
No verification is sampled or skipped. Continue all pending batches after successful
gates; no new per-batch approval is needed under the same approved candidate.

Initialization failures now produce normal native failure reports and sanitized
journal diagnostics even when no API client was created. Forward approval still
grants no rollback permission. Default metric history is unsampled; artifact
references and run-file checksums do not establish every artifact payload byte or
system-event history. Hosted Colab execution remains a separate evidence question.
