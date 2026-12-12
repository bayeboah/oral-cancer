# Alexandria retraining on Kelvin2

This package runs Alexandria alone. It contains the proposed context model, four randomly initialized torchvision baselines and three ablations. ORCHID and previous Rahman results are separate. Do not overlay the archive onto an existing results directory.

## Launch

Upload `Alexandria_Kelvin2_v1.tar` to shared scratch and extract it once in a fresh location. The archive already includes all images and frozen manifests.

```bash
cd ~/sharedscratch
tar -xf Alexandria_Kelvin2_v1.tar
cd Alexandria_Kelvin2_v1
bash scripts/slurm_kelvin2/submit_alexandria.sh preview all
bash scripts/slurm_kelvin2/submit_alexandria.sh submit all
squeue -u "$USER"
```

The launcher uses the existing Kelvin2 environment at `~/sharedscratch/conda_envs/oscc_q1` or the existing `~/oscc_env` virtual environment. To select another Conda environment export `OSCC_CONDA_ENV` before submission. If a fresh environment is needed, the repository setup script is `bash scripts/slurm_kelvin2/setup_oscc_conda_env.sh`. It installs packages, so skip it when the existing environment works.

Use `proposed`, `baselines` or `ablations` instead of `all` to submit only that set. The full run includes 72 fits. For example, the proposed model alone needs nine fits. Avoid simultaneous submissions of overlapping scopes.

A CPU preflight verifies source hashes and split assignments, then runs a training-batch forward pass on all eight models. Each experiment waits for that job to succeed, then runs a GPU array with three outer folds and three initialization seeds. Tasks 1–3 use fold 1, 4–6 use fold 2 and 7–9 use fold 3. The same task order applies to every experiment. Evaluation runs after each fit. A CPU job per experiment waits for all nine tasks before running the grouped bootstrap report and the batch-one benchmark.

The defaults are `GPU_PARTITION=k2-gpu-a100`, `CPU_PARTITION=k2-hipri` and `MAX_PARALLEL=3` per array. A full submission can therefore run up to 24 GPU tasks concurrently, subject to Slurm limits. Override these variables before submission as needed. Keep one GPU type and numerical precision across a run. The scripts inherit the site's default account. If necessary set `SBATCH_ACCOUNT` to the allocated account.

Logs appear in `logs/`. Default output locations are

- `results_alexandria_v1/context/alexandria/summary/` for the proposed model.
- `results_alexandria_v1/extension/<experiment>/alexandria/summary/` for each baseline and ablation.
- `f<fold>/s<seed>/assessment/` under each dataset directory for held-out predictions and condition metrics.

After a failed job, inspect the logs and wait for overlapping tasks to finish before resubmitting the affected scope. Compatible checkpoints and completed evaluations are reusable. For a changed protocol or a new independent run, set a fresh `ALEX_RESULTS` directory. Older code revisions have different implementation hashes. Keep the original code revision for verification of historical results.

## Sources and splits

Source images by Salma Bahaa, Alexandria University, [Mendeley Data version 1](https://doi.org/10.17632/7m9zkcx539.1), 2026, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). All 1,778 original files are preserved byte-for-byte under `data/alexandria/{First set,Second set}`. The public description totals 1,714 images and 115 cases. The version-1 file catalogue and the downloaded bytes establish the inventory used here. The discrepancy remains unresolved.

The catalogue in `cv_preparation/alexandria_inventory.csv` records original names, classes, magnifications and hashes, including 28 irregularly punctuated filenames. We grouped each class, magnification and numbered case, joined all 23 reviewed tissue-field relationships from 26 image comparisons and conservatively co-located matching case numbers within each class across magnifications. The union is transitive. Equal numbers can refer to unrelated cases, so this precaution may overgroup images. Related fields without detectable overlap or matching numbers may remain unlinked. No patient mapping has been verified.

We kept the lexically first relative path of each of four OSCC pairs differing only in the scale annotation region. The other four copies are excluded from training, validation and testing. All source files are still required for verification. The retained cohort contains 904 Normal and 870 OSCC images in 81 proxy groups, 56 Normal and 25 OSCC. The largest group contains 203 OSCC images. Each validation set includes three OSCC groups. Interpret estimates with this clustering in mind.

| Fold | Train | Validation | Test | Test groups Normal / OSCC |
|---|---:|---:|---:|---:|
| 1 | 927 | 232 | 615 | 19 / 8 |
| 2 | 988 | 211 | 575 | 19 / 8 |
| 3 | 967 | 223 | 584 | 18 / 9 |

The allocator uses seed 2026 and greedily balances four diagnosis-by-magnification image counts and the two class group counts. It selects the best balanced of five inner partitions for validation using only counts. The other four form the training set. All views of a source inherit its partition. Each retained image appears in exactly one outer test fold. The regression check covers all 363 geometric candidates, including within-case matches. These are overlap-controlled proxy splits. Patient-independent validation would require verified identifiers and a new split audit.

For an existing checkout without the transfer archive, copy the original two set directories under `data/alexandria` or export `ALEX_ROOT` pointing to their common parent for the Kelvin2 launcher. Run from the project root.

```bash
python alexandria.py check --root "${ALEX_ROOT:-data/alexandria}"
python scripts/check_alexandria.py --root "${ALEX_ROOT:-data/alexandria}"
python -m unittest discover -s tests -p "test_alexandria.py"
```

To reproduce the allocation separately, use `python alexandria.py prepare --manifests tmp_rebuilt` with the original data at the default path. The packaged manifests are already prepared. The standalone archive excludes old results, manuscript drafts, legacy heatmap utilities and the ORCHID dataset.
