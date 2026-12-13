# GODAS temporal partition aligned with Supplementary Table S2

This is a **revised implementation**, not a recovered historical training script or evidence of the data used by existing checkpoints. The original uploaded ZIP is unchanged.

## Calendar convention

The numeric prefix in each GODAS file is assumed to be the zero-based index of the first input month, starting January 1980 (as specified in the supplied review response and the original test script's `id_240` comment). The new `train/godas_split.py` validates this convention against filename dates and raises an error on disagreement. Raw target arrays are assumed to contain the configured 24 months; these arrays were not included in the ZIP.

| Partition | Input start indices | Complete 12+24-month windows (if uninterrupted) | First input | Last input | First target window | Last target window |
|---|---|---:|---|---|---|---|
| Fine-tuning | 0–204 | 205 | 198001–198012 | 199701–199712 | 198101–198212 | 199801–199912 |
| Hindcast | 240–504 | 265 | 200001–200012 | 202201–202212 | 200101–200212 | 202301–202412 |

Indices 205–239 are not eligible for either set. The 2000 calendar year is not included in the fine-tuning reference or verification targets; it can be used as known initialization history. Fine-tuning starts use complete stored 24-month target windows even though the original Stage I/II optimizer loops consume only two target steps. This deliberately makes all three stages follow the same full-window rule.

## Changes

- `train/p1/main_sp.py`, `train/p2/main_sp.py`: fine-tuning start index 0–204, hindcast start index 240–504.
- `train/p3/main_sp.py`: added the missing filter to the fine-tuning dataset, and applied the same 240–504 test bounds.
- `test/generate_p1sp.py`, `test/generate_p2sp.py`, `test/generate_p3sp.py`: enable the experimental hindcast bounds 240–504. This release is for hindcast generation, not unrestricted operational future forecasting. Existing files already present in output directories are not removed; use clean output directories for reruns.
- `train/godas_split.py`: validate index/calendar correspondence, history length and (for generated NetCDF filenames) the target date range. Keep input/output lists aligned when filtering.
- `test/test_godas_split.py`: synthetic boundary, filename and paired-list tests.
- Synchronized the six corresponding notebook checkpoint source files; removed stale compiled copies of the changed scripts to avoid carrying obsolete code.
- No change to network architectures, losses, optimization hyperparameters, CMIP6 pretraining, retrieval, or the original Stage III intermediate generation/forecast-climatology scripts. These generation scripts may still produce predictions for dates outside the two eligible groups; the Stage III fine-tuning loader now excludes them. The existing retrospective forecast climatology method was not redefined.

## Verification and limitations

From the `upload` directory, run:

```bash
python -m unittest test.test_godas_split -v
```

All four synthetic tests passed, and the edited Python files parsed successfully. The ZIP does not include the actual GODAS arrays, trained checkpoints, or historical training logs. Actual sample counts, target contents, checkpoint selection, and agreement with published results must be verified on the original training environment. The existing per-epoch/periodic test monitoring is preserved; it must not be used for checkpoint or hyperparameter selection if the test set is claimed to be independent. If archived weights were trained using different data, they must be retrained/re-evaluated or the manuscript must accurately describe their true provenance. Do not present this patch as proof of past experiments.

The accompanying revised Response Letter, Main Text, and Supplementary Information use the same Table S2 protocol, with the 0–204 / 240–504 input-start index ranges and the 205 / 265 eligible complete windows. The Response Letter includes a genuine excerpt of the revised code (train/p1/main_sp.py), not a modified historical screenshot. The documents distinguish the corrected implementation from the unverified provenance of existing checkpoints. The local package has not been uploaded to GitHub. Confirm historical training and checkpoint-selection records before submission; if the original checkpoints differ, retraining and reevaluation or an accurate correction of the reported protocol are necessary.
