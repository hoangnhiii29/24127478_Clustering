# Official Frozen Evidence

Freeze `ERF-v1-20261219T063049+0700` contains the result and provenance records cited in Appendices A and D. It contains 6,446 primary settings across EXP01–EXP06, of which 6,161 yielded scores. EXP07 contributes 32 supplementary full settings and four technical smoke settings. Use the cohort and scope fields when comparing numbers across experiments. [Report.pdf](../../../Report.pdf)

| Download | Contents | SHA-256 |
|---|---|---|
| [FROZEN_OFFICIAL_RESULTS_MANIFEST.csv](FROZEN_OFFICIAL_RESULTS_MANIFEST.csv?raw=1) | Configuration and cohort IDs, producer, outcome, recorded metrics, checksums, and artifact and tracking locators | `6b2d013629d3ff07478ddf1dba33165568af6b48bf3cd78489473af845e41ce6` |
| [EXPERIMENTAL_RESULTS_FREEZE.md](EXPERIMENTAL_RESULTS_FREEZE.md?raw=1) | Freeze scope, provenance, outcome counts, and scientific caveats | `933a227769ac90cf9f9f17759a3a1ac102b82a6426245a21a4672c7df5274ee6` |
| [parameter_provenance_registry.csv](parameter_provenance_registry.csv?raw=1) | Parameter rules, source locations, configuration IDs, and cohort selectors | `bc8f49fafdbd21572e527c9d3219ee0db581bbd43f55bdc7f1c1c17ad9f42be9` |
| [scientific_claim_configuration_links_final.csv](scientific_claim_configuration_links_final.csv?raw=1) | Links from claim IDs to configuration IDs, status, and producer | `11df7a4e20453deb1a8d0cfa95e13f1ba4b2f0432b078038a404ec6bfdb62571` |

The four files are byte-exact copies. Relative references in their original contents retain the locations used during the internal audit. The public lookup routes use the four companion files, W&B locators, and the Drive run folders. For the parameter audit cited in Appendix A, use its pinned historical copy. [Original parameter audit](https://github.com/hoangnhiii29/24127478_Clustering/blob/4059ed88fb8bde895360297677d66aaaa8d4a316/PARAMETER_PROVENANCE_AUDIT.md)

## Find a configuration

1. In the parameter registry, find the `parameter_id`, study, or dataset in question. When a row has a `configuration_id`, find that ID in the frozen manifest's `config_id` column. For a cohort row, apply every key–value pair from its JSON `freeze_selector` to the corresponding manifest column. For example, `FZ-EXP05A-CORE` selects records with `bundle=exp05a_core_colab_01` and `experiment_id=EXP05A`.
2. For a scientific claim, filter the claim links CSV by `claim_id`. Read `revision_state` before interpreting earlier claim records. Match each `config_id` to the manifest and use `bundle`, `scope_role`, `producer_identity`, and `execution_status` to interpret the result and its scope. For example, the EXP03 heartEW/TANGO configuration for `k=67` begins `817fac38` and appears under `NUM-01`.
3. Open `wandb_run_urls` for the relevant row and use the matching `wandb_run_ids`. For shareable batch runs, match the configuration ID within the associated run records and use the manifest for the recorded metric. EXP02 WDBC/TANGO at reported `k`, registry entry `EXP02-REPORTED-K-32`, resolves to run `x5uq2hf0`. EXP05A Core rows share run `3a5ozkzq`. The EXP03 MNIST (AE) configuration at `k=2`, ID starting `78dbe1c6`, stopped at the resource guard before scoring and tracking. That row records the outcome with empty scores and locator. [W&B project](https://forge.coreweave.com/wandb/nhnhi2436-faculty-of-it-university-of-science-vnuhcm/tango_reproduction_final/workspace)
4. For saved run files, open the Drive folder with the same name as the manifest's `bundle`. Look up the exact `config_id` in that run's result table or `configurations` directory. Follow `google_drive_artifact_reference` for the configuration-level artifact when available. [Google Drive run outputs](https://drive.google.com/drive/folders/1ezPPrV9674skq7ydnAgbocoNUDWpKb3J?usp=sharing)

The historical exports preserve the selected tables and figures of earlier runs. Use the frozen manifest and claim links above to check the configuration IDs and values used in the report. [Historical Exports](../README.md)
