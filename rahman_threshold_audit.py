"""Retrospective operating-point comparison for the completed Rahman HSV study."""
import json
from pathlib import Path
from statistics import mean

import numpy as np

from cv_evaluate import read_predictions
from data_integrity import atomic_json, digest, file_hash


ROOT = Path("context_study_runs_v1/rahman")
OUT = ROOT / "threshold_audit"
DEFAULT = 0.5


def checked_scores(path, checksum, manifest, partition):
    if file_hash(path) != checksum:
        raise ValueError(f"Prediction checksum differs: {path}")
    paths = manifest[partition]
    labels = [int(manifest["inventory"][p]["label"] == "OSCC") for p in paths]
    groups = [manifest["group_ids"][p] for p in paths]
    _, y, scores = read_predictions(path, paths, labels, groups)
    return y, scores


def rates(y, p, threshold):
    called = p >= threshold
    tp = int(called[y == 1].sum())
    fp = int(called[y == 0].sum())
    pos, neg = int(y.sum()), int((y == 0).sum())
    return dict(tp=tp, fp=fp, fn=pos-tp, tn=neg-fp,
                sensitivity=tp/pos, specificity=(neg-fp)/neg)


def choose(views):
    # Lowering the cutoff can only add positive calls. The highest currently
    # negative normal score across both views is therefore a strict lower bound.
    bound = max((p for y, scores in views for p in scores[(y == 0) & (scores < DEFAULT)]),
                default=-np.inf)
    recoverable = [p for y, scores in views
                   for p in scores[(y == 1) & (scores > bound) & (scores < DEFAULT)]]
    # Highest cutoff recovering every feasible positive. Keep 0.5 on a tie
    # with the default. Predictions equal to the cutoff are called OSCC.
    return float(min(recoverable, default=DEFAULT))


def main():
    records, manifests = {}, {}
    for fold in (1, 2, 3):
        manifest = json.loads(Path(f"cv_manifests_v1/rahman/fold{fold}.json").read_text())
        manifests[fold] = manifest
        for seed in (1, 2, 3):
            key = f"f{fold}/s{seed}"
            run = ROOT / key
            done = json.loads((run / "completed.json").read_text())
            artifacts = done["artifacts"]
            if done["identity"]["data"]["manifest_sha256"] != digest(manifest):
                raise ValueError(f"Split differs for {key}")
            views = [checked_scores(run / name, artifacts[name], manifest, "val")
                     for name in ("validation_high.csv", "validation_low.csv")]
            t = choose(views)
            records[key] = dict(fold=fold, threshold=t, checkpoint=artifacts["best_model.pth"],
                                completed_sha256=file_hash(run / "completed.json"))
    # Freeze all nine cutoffs before opening held-out predictions.
    frozen = OUT / "validation_thresholds.json"
    if frozen.exists() and json.loads(frozen.read_text()) != records:
        raise ValueError("Existing thresholds differ from these validation records.")
    atomic_json(frozen, records)

    rows = []
    for key, rec in json.loads(frozen.read_text()).items():
        directory = ROOT / key / "assessment"
        evaluation = json.loads((directory / "evaluation.json").read_text())
        identity = evaluation["identity"]
        if (not evaluation["complete"] or identity["checkpoint_sha256"] != rec["checkpoint"]
                or identity["training_completion_sha256"] != rec["completed_sha256"]):
            raise ValueError(f"Evaluation differs from fitted checkpoint: {key}")
        for condition, repeats in (("reference", 1), ("low", 3)):
            for i in range(repeats):
                entry = evaluation["entries"][f"{condition}_r{i}"]
                y, p = checked_scores(directory / entry["file"], entry["sha256"],
                                      manifests[rec["fold"]], "test")
                rows.append(dict(run=key, condition=condition, realization=i,
                                 baseline=rates(y,p,DEFAULT), frozen=rates(y,p,rec["threshold"])))
    summary = {}
    for condition in ("reference", "low"):
        subset = [row for row in rows if row["condition"] == condition]
        # Equal realization count per run and three seeds per fold.
        summary[condition] = {
            arm: {metric: mean(row[arm][metric] for row in subset)
                  for metric in ("sensitivity", "specificity")} for arm in ("baseline","frozen")}
        summary[condition]["additional_tp_decisions"] = sum(r["frozen"]["tp"]-r["baseline"]["tp"] for r in subset)
        summary[condition]["additional_fp_decisions"] = sum(r["frozen"]["fp"]-r["baseline"]["fp"] for r in subset)
    atomic_json(OUT / "held_out_comparison.json", dict(summary=summary, per_view_counts=rows,
                note="Repeated decisions across seeds and degraded views. Retrospective internal assessment."))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
