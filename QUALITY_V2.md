# Kelvin2 quality v2

Extract into a fresh directory on shared scratch. Use the existing OSCC environment with Albumentations 2.0.8. The launcher looks for ~/sharedscratch/conda_envs/oscc_q1 or ~/oscc_env. Set OSCC_CONDA_ENV for another Conda prefix. Image data are external. Replace both paths below. Alexandria must contain First set and Second set. ORCHID must contain Normal and OSCC matching the frozen inventory.

~~~bash
tar -xzf OSCC_quality_v2.tar.gz
cd OSCC_quality_v2
export ALEX_ROOT=/absolute/path/to/data/alexandria
export ORCHID_ROOT=/absolute/path/to/data/processed_train
bash scripts/slurm_kelvin2/submit_quality_v2.sh preview all
bash scripts/slurm_kelvin2/submit_quality_v2.sh submit check
~~~

Wait for successful completion and inspect logs/. Then submit the four pilot fits (proposed and reference_only on both datasets, fold 1 seed 1).

~~~bash
bash scripts/slurm_kelvin2/submit_quality_v2.sh submit pilot
~~~

Wait for all four fits and evaluations to succeed. Check for finite metrics and complete predictions across 28 views. Keep the same paths and code for the full run. Matching completed fits can be reused. Never launch overlapping runs.

~~~bash
bash scripts/slurm_kelvin2/submit_quality_v2.sh submit all
~~~

Each submission repeats preflight. Each full experiment has a GPU array of 18 tasks and dependent CPU reports. MAX_PARALLEL defaults to 2 per array (up to 18 GPUs across nine arrays). To limit aggregate demand, submit one experiment at a time by replacing all with its name from the launcher. FIT_TIME defaults to 12 hours. Verify GPU_PARTITION and CPU_PARTITION locally. Keep results_quality_v2 separate from previous runs. Do not use the v1 launchers.

## Reproduce local checks in the activated environment

~~~bash
export PYTHONPATH="$PWD" NO_ALBUMENTATIONS_UPDATE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s tests -v
python scripts/audit_quality_v2.py
python scripts/verify_quality_plan.py quality_v2_audit/commands.txt
python scripts/check_alexandria.py --dataset alexandria --root "$ALEX_ROOT"
python scripts/check_alexandria.py --dataset orchid --root "$ORCHID_ROOT"
~~~

See quality_v2_audit/audit.md and sampling.json for local results. The plan verifier checks captured commands with default data paths.
