# Cluster execution

For the new Kelvin2 run, follow [the Alexandria guide](../ALEXANDRIA.md).

## Nibi

Submit from the repository root. Scripts are now in `scripts/slurm/`.
The supplied configuration retains the existing Nibi account, H100 allocation,
12-hour limit and completion/failure notification email. Adapt account, modules
and environment paths when using another cluster.

Alexandria tasks are 1–9; ORCHID tasks are 10–18. Each group of nine covers three
folds and three seeds. To submit both datasets:

```bash
train_job=$(sbatch --parsable --array=1-18 scripts/slurm/train_context_study.sh)
sbatch --array=1-18 --dependency=aftercorr:${train_job} scripts/slurm/eval_context_study.sh
```

Use `--array=1-9` for Alexandria alone or `--array=10-18` for ORCHID alone.
`CONTEXT_RUNS` and `CONTEXT_MANIFESTS` override the default output and manifest
roots. Set identical values for training and evaluation.

The array evaluates each fitted model. Aggregate reporting and CPU benchmarking
remain explicit separate commands after all dataset tasks finish:

```bash
python context_study.py report --dataset alexandria
python context_study.py report --dataset orchid
python context_study.py benchmark --dataset alexandria --fold 1 --seed 1 --allow-cpu
python context_study.py benchmark --dataset orchid --fold 1 --seed 1 --allow-cpu
```

Run benchmarks under the intended CPU resource allocation, not a busy login node.
The commands resume compatible artifacts; a changed implementation requires a new
run root.
