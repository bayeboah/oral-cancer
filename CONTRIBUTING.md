# Contributing

Use Python 3.10 and the environment setup in the README. Run checks from the
repository root:

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

Describe the problem, resulting behavior, and relevant verification in a pull
request. Keep changes focused. Tests should exercise meaningful behavior such as
group separation, checkpoint identity, resume correctness, and metric aggregation.

The research implementation is hashed in saved checkpoints. Changes to those
files require a new run root and an explicitly documented experimental version.
Do not rewrite old hashes to make modified code appear compatible with an old run.

Dataset images, checkpoints, local manuscripts, and execution logs are excluded
from Git. Include only artifacts intended for distribution and permitted by the
applicable data-use terms. Source partitions and their content hashes are retained
for reproducibility.

The repository currently has no selected project license. Confirm licensing with
the project authors before distributing a release or accepting code under a new
license.
