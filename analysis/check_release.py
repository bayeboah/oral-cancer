"""Offline checks for the OSCC study. No GPU, images or third-party modules required."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAINING = ROOT / "training"
RESULTS = ROOT / "results/quality"


def read(path):
    return json.loads(path.read_bytes())


def check():
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    lock = read(TRAINING / "stage2/inputs.json")
    for dataset, expected in [("alexandria", 1774), ("orchid", 8055)]:
        seen = set()
        for fold in range(1, 4):
            key = f"cv_manifests_v1/{dataset}/fold{fold}.json"
            path = TRAINING / key
            assert hashlib.sha256(path.read_bytes()).hexdigest() == lock[key], key
            manifest = read(path)
            groups = manifest["group_ids"]
            partitions = [{groups[f] for f in manifest[k]} for k in ("train", "val", "test")]
            assert sum(map(len, partitions)) == len(set.union(*partitions)), key
            assert not seen.intersection(manifest["test"]), key
            seen.update(manifest["test"])
        assert len(seen) == expected

    sources = {}
    fits = list(RESULTS.rglob("completed.json"))
    assert len(fits) == 162
    for run in fits:
        for name, digest in read(run)["identity"]["implementation"].items():
            assert sources.setdefault(name, digest) == digest, name
    for name, digest in sources.items():
        assert hashlib.sha256((TRAINING / name).read_bytes()).hexdigest() == digest, name

    weights = list(RESULTS.rglob("best_model.pth"))
    assert len(weights) == 2
    for path in weights:
        key = path.relative_to(RESULTS).as_posix()
        assert hashlib.sha256(path.read_bytes()).hexdigest() == lock[key]["checkpoint"], key

    blobs = read(ROOT / "analysis/prediction_blobs.json")
    assert len(blobs) == 4536
    count = 0
    for rel, expected in blobs.items():
        data = (ROOT / rel).read_bytes()
        assert hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() == expected, rel
        count += len(data.splitlines()) - 1
    assert count == 7430724

    with (ROOT / "results/lighting/replication.csv").open() as stream:
        replay = list(csv.DictReader(stream))
    assert len(replay) == 270 and sum(int(r["flips"]) for r in replay) == 3
    with (ROOT / "analysis/retention/retention.csv").open() as stream:
        contrasts = list(csv.DictReader(stream))
    assert len(contrasts) == 270
    for row in contrasts:
        if row["metric"] == "auc" and row["condition"] == "low" and row["B"] == "reference_only":
            print(row["dataset"], row["A"], "AUC retention advantage", round(float(row["did"]), 4))
    print(f"Verified {len(fits)} fits, {len(blobs)} files, {count:,} predictions and {len(weights)} checkpoints.")


if __name__ == "__main__":
    check()
