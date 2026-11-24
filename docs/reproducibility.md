# Reproducibility and repository layout

Completed model runs record SHA-256 hashes of the Python implementation, curated
partitions, checkpoints and prediction files. Training and evaluation verify those
identities. The root Python modules and `model/` therefore retain their paths and
contents during repository organization.

Git attributes preserve Python, JSON, CSV and preparation-record bytes rather
than converting their line endings between operating systems. This is necessary
because content hashes describe bytes, not just executable behavior.

Tests now live in `tests/`; cluster scripts live in `scripts/slurm/`; documentation
lives in `docs/`. These moves do not change the research implementation recorded
in the final model checkpoints.

## Existing outputs

`context_study_runs_v1/` remains at its original local path and is ignored by Git.
It contains final weights, epoch checkpoints, histories, predictions, bootstrap
reports and CPU benchmarks. `cv_manifests_v1/` and `cv_preparation/` are included
in the repository as reproducibility records, without image pixels.

Run `python scripts/verify_runs.py` to check all 18 completed local run identities.
It performs read-only checks and does not start training, rewrite reports, or
regenerate partitions. It needs the saved run artifacts and training dependencies.

Repository tests use synthetic data, so they also run on a checkout without the
datasets or final model weights. Their success checks implementation behavior;
it does not reproduce the study's reported predictive performance.

## Environment

The completed runs recorded Python 3.10.20, PyTorch 2.11.0+cu130, NumPy 2.2.6,
Albumentations 2.0.8, OpenCV 4.13.0, Pillow 12.1.1 and scikit-learn 1.7.2.
The dependency files reflect the observed direct-package environment. They replace
the older NumPy `<2.0` requirement, which did not describe the completed runs.
Changing dependencies may prevent exact training resume or alter numerical results.

## GitHub checks

The workflow uses the official [checkout](https://github.com/actions/checkout)
and [setup-python](https://github.com/actions/setup-python) actions, with read-only
repository permissions. It checks shell syntax and runs the CPU regression suite.
Local verification does not establish that the remote workflow has already run.

The local audit directories retain cleanup inventories and the mapping of old to
new paths. They are excluded from the repository's distributable file set.
