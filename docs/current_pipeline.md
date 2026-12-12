# Current Alexandria and ORCHID pipeline

Use [the Alexandria guide](../ALEXANDRIA.md) for new runs. The following record describes the previous code revision.

## Historical Rahman and ORCHID pipeline

The active model is `model.context_net.MultiStreamWaveletNetContext` with 377,383
trainable parameters. `context_study.py` is the entry point for both datasets.
Each dataset has three grouped folds and three initialization seeds. Each fitted
model handles reference and simulated degraded images.

## Authoritative files

- `context_study_runs_v1/rahman/` and `context_study_runs_v1/orchid/`: final
  checkpoints, training histories, predictions, evaluation and statistical reports.
- `cv_manifests_v1/`: the curated source partitions used by those runs.
- `cv_preparation/`: grouping preparation and evidence records.
- `data/`: source images and dataset material. Cleanup does not delete datasets.
- `manuscript_mbec_20261120/`: manuscript draft and its supporting artifacts.
- `docs/protocols/CONTEXT_STUDY_PROTOCOL.md`, `docs/protocols/QUALITY_STUDY_PROTOCOL.md` and
  `docs/protocols/SHARED_CV_PROTOCOL.md`: design and implementation documentation. Some older
  preparation-status statements are historical; completed run records are the
  authority for execution status.

## Commands

Use the established `torch_env` environment in this directory.

```powershell
python context_study.py show --dataset rahman
python context_study.py show --dataset orchid
```

Training and assessment are already complete. The `all` command resumes existing
work; it is not needed to inspect results. Open each dataset's `summary/report.md`
for the final statistical report.

## Dependency and provenance preservation

Files such as `train.py`, `sam.py`, `quality_pilot.py`, `quality_study.py`,
`spatial_protocol.py` and `detail_protocol.py` remain because the current code or
its verification checks depend on them. Their presence does not mean those
alternative training recipes are active. Removing or refactoring them can break
imports or the source hashes recorded in final checkpoints.

`explain.py` is retained as a reusable attribution utility. It has not yet been
integrated and validated for the final context-model assessment. Obsolete
explanation figures are not evidence for the final model.

## Cleanup record

`pipeline_audit/cleanup_20261121_current_model/` contains the deletion inventory,
file hashes, compact legacy research records and post-cleanup verification.
The legacy archive preserves developmental evidence, not current model results.

## Repository organization

Tests are in `tests/`, cluster scripts in `scripts/slurm/`, and local execution
logs in `logs/`. Run the regression suite from the repository root:

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
python scripts/verify_runs.py
```

Core Python modules retain their paths and source bytes. Raw datasets, final run
artifacts, logs, local papers and manuscript drafts are excluded from Git. See the
[repository README](../README.md) for installation and entry points.
