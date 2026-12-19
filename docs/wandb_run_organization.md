# Arranging existing W&B runs

Utility: `scripts/organize_wandb_runs.py`. Only maintain project metadata
`nhnhi2436-faculty-of-it-university-of-science-vnuhcm/tango_reproduction`.
Current status: apply stopped after pilot `000nbee1` due to API description
renaming. Do not run apply/rollback in the examples below until a new policy has
been reviewed and approved; current guard remains strict. No import scientific
modules, no running notebook/clustering, no creating, deleting, merging,
duplicating or reuploading runs. All the commands below running from Git root
with Python in `.venv` already have W&B. No API key in the command or file.

## Audit source and cause name hex

- `src/experiment_store.py:84`: `stable_digest` uses SHA256 of canonical JSON.
- `experiments/common.py:322`: `config_id` bind experiment, scope, stage, computation
  identity and execution settings. Computation bind dataset checksum, preprocessing,
  algorithm, variant, parameters, seed, implementation and thread limit.
- `src/experiment_store.py:235`: tracker EXP01–04 set
  `name=record["config_id"][:16]`. Not transmitting `id`; W&B provides its own
  run ID. So the hex sequence is the display name of the fingerprint
  configuration, not the W&B run ID. It doesn't change either fingerprint or run
  ID.
- The remote configuration of this tracker has
  experiment/dataset/algorithm/variant/parameters/seed/implementation_version/dataset_checksum/environment;
  **no scope, stage or full config_id**. Summary has ARI/NMI/ACC/runtime, number
  of modes/clusters, execution_status and error if any. Tracking receipt local
  bind full config_id with W&B `id`, mode, directory and URL.
- `experiments/exp05_ablation.py:93`: one run for each study in invocation;
  config contains the entire protocol, source_hash, config_hash and environment.
  Group EXP05A/B distinguished study; `protocol.scope` distinguished
  smoke/core/extended. Each run includes multiple datasets, strategies and seeds
  in tables/histories.
- `scripts/log_exp05_wandb.py`: supplemental export has study/scope and verified
  manifest hashes; does not replace original tracking. Two exports of the same
  study/scope are two separate records, not merged or deleted.
- `experiments/exp06_new_datasets.py:313`: a run for the batch of records not
  yet in the ledger. `id=stable_digest(pending_record_signatures)[:16]`; display
  name is `EXP06-<mode>-<identity>`. Config contains
  experiment_id/mode/source_version/ frozen config. Batches may contain multiple
  datasets/methods/seeds, not being named as a separate configuration.
- `scripts/log_reproduction_wandb.py`: legacy exporter creates a run for the
  entire manifest; named after the output directory, config containing
  execution_mode/stage/seed/ manifest hash, table containing multiple
  configurations. Not to be confused with row-by-row tracker.
- DEBUG in `notebooks/00_algorithm_debug.ipynb` and builder respectively creates
  a diagnostic run, named `algorithm-debug`, group DEBUG; the config contains
  dataset, parameters, seed, checksum, source_identity and
  numerical_environment.
- `src/wandb_tracking.py` keeps offline fallback; `src/notebook_controls.py` and
  `scripts/notebook_control_cells.py` manage fresh/resume/historical_review,
  scope/stage/session receipts. `wandb.init` focuses on wrappers and exporters.
  Logging using `run.log`, ending via context manager; no `wandb.log()` or
  `wandb.finish()` call is required for module level.

Resume and provenance read manifest/checkpoint/config_id/implementation hashes,
not lookup by remote display name. EXP06 uses ledger signatures and batch ID.
Changing the display name keeps these identities. Future resumes may add
tracking records or rename from existing code; the utility does not modify
runners to change that behavior. Historical review not born fresh W&B evidence.

Have read AGENTS.md, clustering-paper.md, configs/paper_protocol.json, configs
EXP05/ EXP06, references/historical_runs.json, baseline/dataset manifests,
notebooks, tracking modules, receipts, docs/google_colab_setup_guide.md,
docs/results_and_limitations.md and reproducibility documents EXP05/EXP06. The
scientific limitations in those documents are still valid; W&B`finished` only
describes the tracking process, not guaranteeing all internal configurations
completed.

## Evidence and naming rules

Not classified based on hex name, output path, time, dataset or seed. Proof
sequence: config/group remote; receipts matching immutable run ID and scientific
identity; explicit CLI `--mode`/`--stage` in the `wandb-metadata.json` file of
the correct run. The file producer is read into RAM via public
`Run.files()`/`File.url`; only retains the required fields and SHA256, not
saving raw args, signed URLs, credentials or entire files. The cache allows you
to continue reading when interrupted. The old cache is accepted when the
scientific config digest is still matched; before applying it still needs to
audit fresh and stop all experiment writers.

DEBUG only deduces smoke when it matches the correct notebook bytes in Git and
hash of the controls that the producer has recorded. Do not take current
defaults to assign the unverified producer. `--mode resume` does not self-verify
original scope. `workflow` fresh/historical_review is not automatically added
without receipt. Linux, `/content` and the use of requirements-colab do not
prove Google Colab; the colab tag only suggests if there is an SDK-recorded
Colab notebook URL.

| Tracking unit | Model of name |
|---|---|
| EXP01/03/04 configuration | `<EXP>_<scope>_<dataset>_<method-or-variant>_<parameters>_seed<seed>` |
| EXP02 configuration | `EXP02_<scope>_<reported-or-grid>_<dataset>_<method>_<parameters>_seed<seed>` |
| EXP05A study | `EXP05A_<smoke-core-extended>_DependencyWeight_study` |
| EXP05B study | `EXP05B_<smoke-core-extended>_DensityWeight_study` |
| EXP06 batch | `EXP06_<scope>_batch_<immutable-run-id>` |
| DEBUG diagnostic | `DEBUG_smoke_<dataset>_TANGO_<verified-parameters>_seed<seed>` |
| Legacy manifest export | `<EXP>_<scope>_<stage-if-EXP02>_manifest` |

The dataset/method fields in the CSV retain their original values. Display tokens
instead of separators are invalid as `-`; `Quick Shift` displays `QuickShift`,
`TANGO (typicality)` displays `TANGO-Typicality`, the TANGO-a/b/c keeps private.
Parameters are sorted by keys; seed only appears when it is in configuration.
DEBUG only enters k/K/n/noise into the name, keeping full parameters in CSV to
avoid duplication of dataset, seed and display settings. Long names are shortened
and run IDs; full parameters remain in the mapping. Collision uses
`_id<full-run-id>` for each member, deterministic through audits. No name change
in the absence or conflict experiment/scope/stage/identity. Group/job type/tags
are maintained.

## Inventory and dry-run

```powershell
.\.venv\Scripts\python.exe -m scripts.organize_wandb_runs dry-run --entity nhnhi2436-faculty-of-it-university-of-science-vnuhcm --project tango_reproduction
```

This is also the default mode when you remove `dry-run`. `inventory` comes out
with the same bundle just read to see the proposal right away. The paginator API
consumes and counts/duplicates IDs. The auth API uses the available login
information; does not call logins, create keys or write keys. The local 0.31.3 SDK
uses the default CoreWeave endpoint; does not press the W&B legacy endpoint.

To add producer evidence to the read snapshot (remotely read metadata file only):

```powershell
.\.venv\Scripts\python.exe -m scripts.organize_wandb_runs dry-run --entity nhnhi2436-faculty-of-it-university-of-science-vnuhcm --project tango_reproduction --from-inventory reports/wandb_organization/<audit>/remote_inventory.json --read-execution-metadata --execution-cache reports/wandb_organization/producer_metadata_cache --output reports/wandb_organization/<new-audit>
```

`--from-inventory` doesn't contact W&B unless you add
`--read-execution-metadata`. `--execution-cache` doesn't include flags that only
read the existing local evidence cache. Recycled snapshots must be read as
evidence at the time of the original snapshot, not test new status. Budle has io,
invectory JSON/CSV, mapping, unresolved/skipped/clision reports, local_evidence,
apprequents manis fest and index. `final_run_index.csv` in dry-run is index **
problem/proposed**, not available. The `.gitignore` file reports are currently
excluded; do not commit/push themselves.

## Apply, verify and roll back after approval

**Not running these steps in the dry-run.** Users must correctly browse mapping
and approval manifest SHA256; do not add tags to the same renamed approval. CLI
requests the exact entity/project, SHA256, `--allow-mutations` and
`--sessions-stopped`. The final flag is the operator's confirmation that all
notebooks and experiment writers have stopped; the inventory `finished` does not
prove another session is offline has also stopped.

```powershell
# After approval, run the 3-run pilot.
.\.venv\Scripts\python.exe -m scripts.organize_wandb_runs apply --entity nhnhi2436-faculty-of-it-university-of-science-vnuhcm --project tango_reproduction --audit <approved-audit> --approved-manifest-sha256 <approved-digest> --output <operation-directory> --allow-mutations --sessions-stopped
# Continue with the same journal after verifying the pilot.
.\.venv\Scripts\python.exe -m scripts.organize_wandb_runs apply --entity nhnhi2436-faculty-of-it-university-of-science-vnuhcm --project tango_reproduction --audit <approved-audit> --approved-manifest-sha256 <approved-digest> --output <operation-directory> --allow-mutations --sessions-stopped --continue-after-pilot
# Read-only verification.
.\.venv\Scripts\python.exe -m scripts.organize_wandb_runs verify --entity nhnhi2436-faculty-of-it-university-of-science-vnuhcm --project tango_reproduction --audit <approved-audit> --approved-manifest-sha256 <approved-digest> --output <operation-directory>
# Roll back only runs with prepared entries from this operation's apply step.
.\.venv\Scripts\python.exe -m scripts.organize_wandb_runs rollback --entity nhnhi2436-faculty-of-it-university-of-science-vnuhcm --project tango_reproduction --audit <approved-audit> --approved-manifest-sha256 <approved-digest> --output <operation-directory> --allow-mutations --sessions-stopped
```

Rollback also piloted first and used `--continue-after-pilot` if necessary. Maintain
the audit and operations directory. To resume after the error, run back to the same
command/journal; do not delete prepared entries. Target name without logs proving
origin will be skipped. API write is not retry blind; re-read to handle failure of
response. The reads have bounded exponential backoff. Authentication/permission
errors are stopped.

Public `Run.update()` of the SDK 0.31.3 also transmits
config/group/tags/notes/description and calls summary.update(), although the
utility assigns only `run.name`. The utility retains these values, checks the
hashes and rereads before/after; if there is a deviation it stops immediately. No
specific GraphQL mutation, monkeypatch SDK or undocumented workaround. Remote pilot
tried a run and stopped due to description mismatch. No pilot three runs have been
successful; regardless of whether the application line has been verified on the
server.

Run set/IDs/URLs/config/summary/provenance/display metadata that is project-wide.
Each run has a write and is hashed unsampled default history, artifact references,
and file checksums before/after. Do not download any payload artifact or
system-event histories; do not claim byte-level protection for unmatched sections.
Public APIs have no atomic compare-and-swap: external writers can still cause
race. Journal fsync saves prepared/result and errors; new reports are in the
timestamp folder, without overwriting previous audits. If there's a middle error,
the rest is not_processed. Apply matching the hashes of the scientific/setup
source file to detect uncommitted changes after the audit.

## Workspace for lecturers

Keep the group up. Create views on the W&B interface with filter group and name
after approval: DEBUG/smoke; EXP01; EXP02 reported; EXP02 grid; EXP03; EXP04;
EXP05A core/extended; EXP05B core/extended; EXP06. If there isn't enough evidence
for a view, leave blank and clear unverified, don't add fake data. Remove the
smoke from full/core/extended. Delete failed/invalid according to execution_status
or status in the table, not just according to W&B state finished. Official scope
does not automatically imply success or exact paper reproduction.

EXP01–04 can use config.dataset/algorithm/variant/parameters.k and scalar
ARI/NMI/ACC/runtime_seconds as tables/comparison/sensitivity plots. EXP05 must
read per-configuration tables: the scalar summary is usually just the last row,
not the study mean. EXP06 uses configurations table and selections/protocol A/B,
not assigning a batch to a dataset. Don't automate or upload new metrics to fill
the gap.

Do not automatically edit the workspace through the API in this task. Use the
interface to select columns, filters, grouping and save views. Suggested tags in
CSV require special approval; do not convert them into scientific config. The
group/job types are not fixed, even if the SDK is capable of transmitting them
through an update.

Related API documents:
[Public API guide](https://docs.wandb.ai/models/track/public-api-guide),
[Run identifiers](https://github.com/wandb/docs/blob/main/models/runs/run-identifiers.mdx).
The specific implementation has also been checked directly from the SDK 0.31.3 local.

## Added 17/12/2026: restore scope EXP03 and fallback clear wall

`--producer-evidence` receives the original ZIP/JSON downloads from Drive. The
utility reads into RAM, does not decompress filesystems, does not import code
producers, does not open tracking binaries for editing or syncing. SHA256 of each
input is stored to match the state. No direct access to Google Drive or
verification of your Google account.

Scope recovery requires the sequence:

1. W&B run ID matches tracking original receipt; receipt bind full config_id and URL.
2. Config ID is in active manifest; checkpoints and tracking.json have the
   associated hash artifact_hashes. All artifact references to the manifest are
   checksumed via ZIP.
3. Retrieve computation_id/config_id as serialization producer has recorded,
   using the scope **declared in manifest/checkpoint**, unpredictable from hex
   name.
4. Remote config, summary metrics and execution_status link to checkpoint.
5. Producer-metadata bytes in the archive have SHA256 matched files read
   independently from W&B; only `--mode resume` is not enough to infer scope.
6. The session receipts fresh/resume with association have explicit scope, pinned
   source revision and consistent frozen-config hashes. Source bytes are read
   from Git objects, do not run source and do not use current defaults to assign
   scope.

A result with the same dataset/k/seed but different immutable run ID is not
joined. Smoke bundle is negative control; grid size and directory name do not
determine scope. Many conflicting sources have left the scientific scope
unresolved.

For example, creating a new bundle from an inventory you've just read, using the cache producer metadata that already exists:

```powershell
.\.venv\Scripts\python.exe -m scripts.organize_wandb_runs dry-run --entity nhnhi2436-faculty-of-it-university-of-science-vnuhcm --project tango_reproduction --from-inventory <fresh-inventory>/remote_inventory.json --execution-cache reports/wandb_organization/producer_metadata_cache --previous-audit reports/wandb_organization/20261216_review_final --producer-evidence <original-json-or-zip> <other-original-files> --allow-exp03-scope-unknown --output reports/wandb_organization/<new-version>
```

`--allow-exp03-scope-unknown` is an opt-in for display name, not creating new
scientific scope. When scope is not yet verifiable, use
`EXP03_scope-unknown_<dataset>_<method>_<verified-parameters>_seed<seed>`; when
there are insufficient detailed metadata, use
`EXP03_scope-unknown_resume_<full-run-id>` if the workflow resume has been verified.
No counterfeit seeds/parameters. More Cicollis `_id<full-ID>`. Not adding
scope-unknown to config, tags or groupings; unchanged execution_status.

Separate columns:

- `scope`: only scientifically verified values; left blank when unknown.
- `display_name_resolution`: `verified_scope`, `scope_unknown_fallback` or unresolved.
- `scope_provenance_status`: verified producer chain/metadata, unresolved or conflicting evidence.
- `scope_dependent_selection`: fallback always `excluded_scope_unknown`; verified
  scope is still subject to the available scientific selection rules, not claiming
  official success.

`unresolved_runs.csv` includes fallback can be renamed but the scientific scope is
still unresolved. `cannot_rename_runs.csv` only contains cases where it is not safe
to rename. Dry-run does not present cosmetic resolution as scientific resolution.

The new bundle has per-run evidence mapping, EXP03 scope report, input hashes,
fallback report, separate issues and comparison to previous mapping. Provenance
files are seal and maping/aptitude in approval_manifest; speakers check all heshes.
1.205 The previous proposed name is compared, all differences must appear in the
comparison. The old bundles are not overwritten. `LATEST_APPROVAL_CANDIDATE.json`
indicates the new bundle is awaiting approval; maintenance write gate refuses
candidate has been superseded. This is not automatic approval. The new mapping must
still be checked by the user before pilot three runs; group/job type/tags are not
changed.

Session `evidence_kind=session_setup_only` only confirms setup. Receipts are
provided with the entry pip_check_exit=1; no environment correction in this
task. There is no fully executed notebook or signed producer-time chronology, so
no claims have verified the entire hosted Run All or any aspect of scientific
provenance. EXP02 Grid tracking gaps and seven failed scientific configuration
records are reported separately; no state correction or upload/rerun to fill the
gaps.

## Search for name/description after pilot stop

SDK is installing a confirmation 0.31.3. `Run.name` read / save `displayName`;
`run.display_name` Access the same attribute through snake-to-camel.
`description` and `notes` go through `Attrs.__getattr__` Go to your own
Willfields, don't count them. Config/summary deserialization does not rewrite
description. Public `Run.update()` sends
description/display_name/config/notes/tags/group/jobType and calls
summary.update(); this is not a field-mask/name-only operation.

Offline probes use the correct SDK and RecordingService without network I/O:
after `run.name = new`, description remains old/independent/null/empty as
originally. Fake request retains that value; update response is ignored, not
normalizing the object. The SDK installs the local and upstream tag v0.31.3 with
AST associated methods; different raw byte hashes are reported separately, not
assuming byte-identical.

The new inventory has 1.220 descriptions with current names, including 1.219
with original names and a pilot with new names. No null/empty/independent
descriptions in the project; notes are null. Equality is just observation, not
proof of alias or user-authorship. Backend schema introspection does not
describe these fields as aliases, does not mark deprecated description. Schema
does not prove storage independence; semantics backend/core transport is still
insufficiently verified.

Therefore **option B** is not accepted allowing self-description by name. There's
no global ignore rule. `same_protected`, `change_name` and maintenance gates
remain the same source logic. Helper `assess_presentation_transition` only makes
diagnostics: pin exact run ID, before/after snapshot hashes, name/description
values, distinguish missing/null/empty, and detect notes/concurrent changes. Even
the exact proposal match doesn't give approval or allow mutation/rollback.

The official document distinguishing project run name and workspace-only Display name:
[run identifiers](https://github.com/wandb/docs/blob/main/models/runs/run-identifiers.mdx).
Only the UI gets that document to guide workspace overrides. Public wandb-workspaces
RunSettings are inspected as color/disabled, not yet found documented bulk name override in
the read interface. Package not installed; current tenant features and the grader's correct
shared view have not been verified. No workspace state in the investigation.

Current recommendations: stop bulk project renaming; use the external run index
or review workspace-only override after private approval and check UI/viewer
access. No new global renaming pilot proposed when description semantics is
still unresolved.

Recovery draft for `000nbee1` must match current halted snapshot and journal,
keep original backup, and specify exact transitions for both name and
description of `bc77e773d71f80f9`. Not to be used as a generic exception or
considered pilot untouched. Public name update may not restore the description
as desired; recovery route is not considered verified/operational. Do not roll
back without explicit approval and review of the separate test.

The new Bundle investigation is at
`reports/wandb_organization/20261217_name_description_investigation_v1/`.
Approved/apply bundles and previous logs are retained. No new global-apply
candidate because there is no policy change description enough to prove safety.

## Option F: special proposal for two presentation schools

The upper part of the investigation records the moment the pilot stops. The new
Option F request allows **to prepare** a conversion policy intended for
`displayName` and `description`. Equality observations have not proven the two
schools are aliases. No application, rollback or modification of the workspace
during this preparation step.

The default remains strictly name-only: `same_protected`, `change_name` and
`maintenance` remain the same. Option F uses its own loader, guard, manifest and
execution path; it must have the correct `--option-f` and SHA256 of the new
manifest. The old manifest is not used for Option F; the manifest Option F is not
strictly loader accepted.

Conditions for each quake:

- Original description is a non-empty string, by **accurate original name** in
  pre-pilot backup. Missing, null, empty, independent or conflicting are all
  excluded.
- Unmodified run must match the entire original snapshot, description and notes;
  run ID with battery-powered storage ID. The state W&B is true `finished`;
  scientific `execution_status` is maintained, including configurations with
  failed results.
- The new display name is the correct scientific name. Observational description
  after update can only be by original description or proposed display name.
- Notes, group/job type/tags, config, summary and all other protected fields must
  match correctly. No sampling history, artifact references and file checksums
  before/after each update. Other values stop, not rollback or blind retry.

The future recording command uses only the supported Public API:
`run.name = target; run.update()`. No set description/notes and no monkey-patch SDK.
The SDK can transfer multiple fields in a request, so readback checks the value of
the entire protected snapshot. Journal records `retained_original` or
`changed_to_proposed_name` as a matter of fact; the second case is an intentionally
proposed change, not unchanged.

`000nbee1` keeps the baseline `bc77e773d71f80f9`; current name/description is already
`EXP03_full_CongressEW_TANGO_k36_seed42`. Candidate records this status and compares
halted snapshot, original prepared journal, history/artifact/file proofs. In
preparation, it's not verified by Option F. It's only after the new approval and
fresh checks that `reconciled_verified` enters the new **journal**. Not in the old
journal, not mutate/rollback to replicate the pilot, not counting it into three new
pilots.

Prepare a read-only bundle from the full inventory loaded with Public API:

```powershell
.\.venv\Scripts\python.exe scripts/organize_wandb_runs.py plan-option-f `
  --entity nhnhi2436-faculty-of-it-university-of-science-vnuhcm --project tango_reproduction `
  --option-f --output <NEW_REVIEW_DIRECTORY> --original-audit <ORIGINAL_APPROVED_AUDIT> `
  --halted-operation <HALTED_OPERATION> --from-inventory <CURRENT_INVENTORY_JSON> `
  --pilot-reconciliation-input <READ_ONLY_PILOT_INPUT_JSON> --test-results <PASSED_TEST_RESULTS_JSON>
```

Don't use `--allow-mutations` when planning. The bundle has transition mapping
CSV/JSON for every run, typed presence/value distinction missing/null/empty;
original backup, journal and evidence are referenced by hashes. Current inventory
doesn't replace the old baseline. The new manifesto includes seal policy, mapping,
original references, reconciliation, eligibility/exclusions, tests, source
revision/bytes, SDK version, pilot plan and recovery limitations. Tests use a
simulated API, not remote test runs.

After private approval, the executor confirms that the writers have stopped,
checked manifests, source bytes and evidence hashes; reconcile old pilots; then
call the private application line with
`--option-f --audit <NEW_CANDIDATE> --approved-manifest-sha256 <NEW_SHA256>` and
`--allow-mutations --sessions-stopped --output <NEW_OPERATION_DIRECTORY>`. By
default, only three rounds are charged in `controlled_pilot_plan.json`; running
back does not automatically start the fourth round. `--continue-after-pilot`
requires three success records and fresh fingerprint checks, then maximum 100
writes each time; can be reduced by `--option-f-batch-size`. `verify --option-f`
remote-only read, local report output based on the journal of operation Option F
has been approved.

Forward approval does not allow rollback. `rollback --option-f` is rejected; reverse
transition requires separate review and approval for both name/description. There's
no atomic compare-and-swap, so we still need writers to stop. Fingerprints do not
prove the entire artifact payload bytes, system-event history or hosted Run All.
EXP02 Grid gaps, seven failed scientific configurations and limitations of Colab
evidence remained intact in the previous audit; no reruns or uploads to resolve in
this task.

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
