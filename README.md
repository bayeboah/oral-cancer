# MultiStreamWaveletNet for OSCC classification

A lightweight multistream wavelet network for oral squamous cell carcinoma
(OSCC) classification under simulated image degradation. The project studies
computationally economical classification on reference and degraded histopathology
images, motivated by resource-constrained pathology settings.

The current model has **377,383 trainable parameters**. It combines Haar wavelet,
multiscale convolutional, and spatial-context streams with a deeper residual
context branch. Each fitted model accepts both image-quality conditions.

## Study status

The local Rahman and ORCHID studies are complete: three grouped folds and three
initialization seeds per dataset. These are separate within-dataset evaluations;
they are not cross-dataset external validation. Earlier findings informed model
development. Synthetic corruptions do not establish real-scanner performance.

The final models have not yet undergone the planned post-hoc explanation analysis.
`explain.py` is an existing utility that still needs adaptation and validation for
these checkpoints. Earlier explanation figures are not results for this version.

## Repository layout

```text
.
├── .github/workflows/       # CPU regression workflow
├── docs/                   # Current guide, reproducibility, protocol history
├── model/                  # Base network and current context architecture
├── requirements/           # Dependencies matching the observed environment
├── scripts/slurm/          # Cluster training/evaluation scripts
├── tests/                  # Synthetic model, resume, and statistics checks
├── cv_manifests_v1/         # Curated folds; source paths and content hashes
├── cv_preparation/         # Group maps and grouping evidence
├── context_study.py         # Current training/evaluation entry point
├── context_training.py      # Paired training and checkpoint selection
├── context_assessment.py    # Quality assessment and CPU benchmark
├── context_statistics.py    # Group-bootstrap summaries
├── data/                   # Local datasets, excluded from Git
├── context_study_runs_v1/   # Local checkpoints/results, excluded from Git
├── logs/                   # Local execution logs, excluded from Git
├── research/               # Local papers and notes, excluded from Git
└── manuscript_mbec_20261120/ # Local manuscript artifacts, excluded from Git
```

The Python modules retain their existing root paths because completed runs verify
their exact source bytes. Some older-named modules remain shared dependencies.
See [reproducibility](docs/reproducibility.md) before changing research code.

## Installation

Use Python 3.10 in a dedicated environment. The completed studies recorded
Python 3.10.20 and PyTorch 2.11.0 with CUDA 13.0. The setup files reflect the
observed package versions; they are not a complete transitive environment lock.

```bash
python -m venv .venv
```

Activate it with `.venv\Scripts\Activate.ps1` on PowerShell or
`source .venv/bin/activate` on Linux/macOS.

For CPU checks:

```bash
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

For CUDA training, install the corresponding PyTorch build for the machine first.
The recorded training build can be installed using:

```bash
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
```

Keep the existing `torch_env` unchanged when resuming completed study artifacts:
resume checks include the recorded runtime environment.

## Dataset setup

Dataset images are obtained separately. Preserve the source filenames expected by
the manifests. Default locations are:

| Dataset | Local directory |
|---|---|
| Rahman | `data/processed_eval/Rahman_Full/` |
| ORCHID | `data/processed_train/` |

See [dataset instructions](docs/datasets.md) for scope and grouping information.
Do not regenerate partitions to resume an existing run.

## Run the current pipeline

Run commands from the repository root. Inspect the recipe without training:

```bash
python context_study.py show --dataset rahman
python context_study.py show --dataset orchid
```

Train, evaluate, summarize, and benchmark a dataset:

```bash
python context_study.py all --dataset rahman --workers 0
python context_study.py all --dataset orchid --workers 0
```

`all` resumes compatible saved work. It does not train a separate model for each
quality condition. CUDA is required by default; `--allow-cpu` explicitly permits
CPU execution. Do not launch concurrent jobs for the same fold and seed.

Individual stages:

```bash
python context_study.py evaluate --dataset rahman --fold 1 --seed 1 --workers 0
python context_study.py report --dataset rahman
python context_study.py benchmark --dataset rahman --fold 1 --seed 1
```

Substitute `orchid` to use that dataset. Local final summaries are in
`context_study_runs_v1/<dataset>/summary/report.md`.

For Slurm, see [cluster instructions](docs/cluster.md).

## Verification

Tests use synthetic inputs and do not require the research datasets or a GPU:

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

Check the completed local run identities without retraining:

```bash
python scripts/verify_runs.py
```

## Documentation and reuse

- [Current pipeline](docs/current_pipeline.md)
- [Reproducibility and source hashes](docs/reproducibility.md)
- [Protocol records](docs/protocols/README.md)
- [Contribution guidance](CONTRIBUTING.md)
- [Changes](CHANGELOG.md)

The manuscript is a draft, with no publication DOI assigned here. A project license
has not been selected; this layout does not grant a new reuse license. Dataset
rights remain with their respective providers.
