# Image-quality robustness in oral cancer histopathology

Research code and results for **Image-Quality Robustness and Failure Conditions of a Multistream Wavelet Network for Oral Squamous Cell Carcinoma Histopathology Classification**.

How much discrimination does paired training preserve when image quality deteriorates? Which changes cause classification to fail even when the model still ranks malignant fields above normal fields?

[Study results](results/performance.csv) · [Low-light failures](results/low_light_failures.csv) · [Reproduction guide](docs/reproduction.md) · [Manuscript evidence map](docs/evidence.md) · [Figures](figures)

## Main result

We evaluated Alexandria and ORCHID separately. Each of nine configurations used three grouped folds and three training seeds per dataset. Each held-out field had one reference view and three draws under each of nine simulated degradations.

| Dataset | Training | Reference AUC | Main degraded AUC | AUC change |
|---|---|---:|---:|---:|
| Alexandria | Reference only | 0.9816 | 0.8832 | −0.0984 |
| Alexandria | Paired | 0.9784 | 0.9628 | −0.0156 |
| Alexandria | Paired + JS | 0.9689 | 0.9487 | −0.0202 |
| ORCHID | Reference only | 0.9723 | 0.7656 | −0.2066 |
| ORCHID | Paired | 0.9753 | 0.9657 | −0.0096 |
| ORCHID | Paired + JS | 0.9729 | 0.9612 | −0.0117 |

Changes use unrounded estimates. Both paired strategies lost less AUC than reference-only supervision under the main training profile. Jensen–Shannon (JS) regularisation provided no clear additional retention benefit. Under simulated low light some fitted models assigned every field to a single class at the 0.5 threshold.

![Discrimination and balanced accuracy across the ten image conditions](figures/Fig2.png)

## Verify the archived results

Use Python 3.10 or later from the repository root. This check needs only the standard library and the files in this repository.

```bash
git clone --depth 1 https://github.com/bayeboah/oral-cancer.git
cd oral-cancer
python analysis/check_release.py
```

The check covers the six split manifests, training source fingerprints, 162 fits, 4,536 prediction files containing 7,430,724 records, two distributed checkpoints and selected report totals. The [reproduction guide](docs/reproduction.md) distinguishes saved-prediction analysis from training and checkpoint replay.

## Repository guide

| Directory | Contents |
|---|---|
| [training](training) | Model, training objectives, comparators, frozen partitions, tests and Kelvin2 launchers |
| [analysis](analysis) | Group bootstrap, calibration, subgroup, acquisition and stability analyses |
| [results/quality](results/quality) | Fit histories, validation outputs, held-out predictions, summaries and two example checkpoints |
| [results/lighting](results/lighting) | Completed 54-checkpoint lighting, resampling, masking and replay report |
| [figures](figures) | Four main figures and two supplementary attribution figures |
| [docs](docs) | Data sources, experiment identifiers, commands and table-to-file mapping |

## Data and interpretation

- [Alexandria, version 1](https://doi.org/10.17632/7m9zkcx539.1), Salma Bahaa. The archive contained 1,778 JPEG files, versus 1,714 in the catalogue. Four redundant fields were removed, leaving 1,774 fields in 81 proxy groups.
- [ORCHID training archive](https://doi.org/10.5281/zenodo.12636426), Chaudhary et al. See the [dataset article](https://doi.org/10.1038/s41597-024-03836-6). Excluding oral submucous fibrosis and redundant copies left 8,055 fields in 42 proxy groups.

The source archives remain with their providers. Figures S1 and S2 show selected examples from these datasets. Respect the original terms of use and cite the data providers.

The groups approximate related fields. Patient independence could not be verified. Original dimensions strongly predicted ORCHID labels. Simulated perturbations do not establish performance on clinical devices. This repository supports research use and provides no clinical diagnostic recommendation.

For citation, use the [repository](https://github.com/bayeboah/oral-cancer) with the exact revision used. Historical training outputs are preserved at [a815bde](https://github.com/bayeboah/oral-cancer/commit/a815bde) and the extended evaluation at [0f06acf](https://github.com/bayeboah/oral-cancer/commit/0f06acf).
