"""Aggregate matched runs, retaining fold and seed resolution and proxy groups."""

from collections import defaultdict
from io import BytesIO
import zipfile
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from evaluate import ARMS, SETS, VIEWS, OUT, atomic, task, verified, require

METRICS = "auc sensitivity specificity balanced_accuracy brier abs_shift".split()


def score(p, y, g, w):
    # Each ordered group pair contributes its Mann-Whitney wins plus half ties.
    pos = y == 1
    neg = ~pos
    n = w.shape[1]

    def total(mask):
        return w @ np.bincount(g[mask], minlength=n)

    P, N = total(pos), total(neg)
    require(min(P.min(), N.min()) > 0, "Paired subset lacks a class")
    wins = np.zeros((n, n))
    for j in np.unique(g[neg]):
        v = np.sort(p[neg & (g == j)])
        a, b = [np.searchsorted(v, p[pos], side=s) for s in ("left", "right")]
        wins[:, j] = np.bincount(g[pos], weights=(a + b) * 0.5, minlength=n)
    auc = ((w @ wins) * w).sum(1) / (P * N)
    se = total(pos & (p >= 0.5)) / P
    sp = total(neg & (p < 0.5)) / N
    br = (w @ np.bincount(g, weights=(p - y) ** 2, minlength=n)) / (P + N)
    return np.stack([auc, se, sp, (se + sp) / 2, br], axis=1)


def ci(x):
    return np.array([x[0], *np.quantile(x[1:], [0.025, 0.975])])


def resample(y, g, rng, B):
    strata = defaultdict(list)
    for j in np.unique(g):
        strata[tuple(np.unique(y[g == j]))].append(j)
    w = np.ones((B + 1, int(g.max()) + 1))
    for idx in strata.values():
        w[1:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1 / len(idx)), B)
    return w


def points(y, p, ref):
    pos = y == 1
    se = (p[pos] >= 0.5).mean() if pos.any() else np.nan
    sp = (p[~pos] < 0.5).mean() if (~pos).any() else np.nan
    auc = roc_auc_score(y, p) if pos.any() and (~pos).any() else np.nan
    c = np.maximum(p, 1 - p)
    err = (p >= 0.5) != y
    ece = abs(
        np.bincount(np.minimum((c * 15).astype(int), 14), weights=c - (~err))
    ).sum() / len(y)
    return dict(
        auc=auc,
        sensitivity=se,
        specificity=sp,
        balanced_accuracy=(se + sp) / 2,
        brier=np.mean((p - y) ** 2),
        abs_shift=np.mean(abs(p - ref)),
        ece=ece,
        confident_error=np.mean(err & (c >= 0.99)),
        flip_rate=np.mean((p >= 0.5) != (ref >= 0.5)),
    )


def subsets(df, d):
    yield "all", df
    for key, v in df.groupby("stratum"):
        yield str(key), v
    if d == "alexandria":
        for flag, name in [(1, "marked"), (0, "unmarked")]:
            if (df.marked == flag).any():
                yield name, df[df.marked == flag]


def plot(summary):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharey=True, layout="constrained")
    labels = ["Reference", "Offset", "Scaling", "Centred", "Combined"]
    for row, d in enumerate(SETS):
        for col, a in enumerate(ARMS):
            ax = axes[row, col]
            z = summary[
                (summary.dataset == d) & (summary.arm == a) & (summary.subset == "all")
            ]
            z = z.set_index("view").loc[
                ["ref", "brightness", "contrast", "centered", "both"]
            ]
            for k, c, offset in [
                ("sensitivity", "#087970", -0.09),
                ("specificity", "#1c3859", 0.09),
            ]:
                ax.scatter(
                    np.arange(5) + offset, z[k] * 100, label=k, color=c, zorder=3
                )
            ax.set(
                xticks=range(5),
                xticklabels=labels,
                ylim=(-3, 103),
                title=["Proposed", "Reference only", "Paired without consistency"][col],
            )
            ax.tick_params(axis="x", rotation=30)
            if not col:
                ax.set_ylabel(("Alexandria" if row == 0 else "ORCHID") + " (%)")
            ax.grid(axis="y", alpha=0.25)
    axes[0, 0].legend(fontsize=8)
    for fmt in ("png", "pdf"):
        buf = BytesIO()
        fig.savefig(buf, format=fmt, dpi=300)
        atomic(OUT / "report" / ("lighting." + fmt), buf.getvalue())
    plt.close(fig)


def report(B=5000):
    rows, contrasts, audit, groups = [], [], [], []
    for d in SETS:
        rng = np.random.default_rng(2026)
        estimates = defaultdict(list)
        contexts = {}
        for i in range(1, 55):
            a, ds, f, s = task(i)
            if d != ds:
                continue
            df, stats = verified(i)
            print("verified", i, flush=True)
            key = dict(dataset=d, arm=a, fold=f, seed=s)
            for name, val in stats.items():
                audit.append(dict(**key, view=name, **val))
            for (group, stratum), v in df.groupby(["group", "stratum"]):
                for name in [
                    "ref",
                    "main_ref",
                    "main_standard",
                    "main_two_stage",
                    "main_prefilter",
                ]:
                    groups.append(
                        dict(
                            **key,
                            group=group,
                            stratum=stratum,
                            view=name,
                            normal=(v.y == 0).sum(),
                            oscc=(v.y == 1).sum(),
                            tn=((v.y == 0) & (v[name] < 0.5)).sum(),
                            tp=((v.y == 1) & (v[name] >= 0.5)).sum()
                        )
                    )
            for subset, v in subsets(df, d):
                y = v.y.to_numpy()
                paired = subset in ("all", "marked")
                if paired:
                    ids = v[["file", "group", "y", "stratum", "marked"]]
                    _, g = np.unique(v.group, return_inverse=True)
                    if (subset, f) not in contexts:
                        contexts[subset, f] = (ids, resample(y, g, rng, B))
                    saved, w = contexts[subset, f]
                    require(saved.equals(ids), "Unmatched paired fields")
                for name in VIEWS:
                    view = name.rstrip("012")
                    p = v[name].values
                    ref = v["main_ref" if name.startswith("main_") else "ref"].values
                    m = points(y, p, ref)
                    rows.append(
                        dict(
                            **key,
                            subset=subset,
                            view=view,
                            draw=name[len(view) :] or "0",
                            normal=int(sum(y == 0)),
                            oscc=int(sum(y == 1)),
                            **m
                        )
                    )
                    if paired:
                        z = score(p, y, g, w)
                        shift = (w @ np.bincount(g, weights=abs(p - ref))) / (
                            w @ np.bincount(g)
                        )
                        arr = np.column_stack([z, shift])
                        np.testing.assert_allclose(
                            arr[0], [m[h] for h in METRICS], atol=1e-10
                        )
                        estimates[subset, a, view].append(arr)

        def add(subset, label, kind, view, x):
            for j, h in enumerate(METRICS):
                point, lo, hi = ci(x[:, j])
                contrasts.append(
                    dict(
                        dataset=d,
                        subset=subset,
                        arm_or_pair=label,
                        kind=kind,
                        view=view,
                        metric=h,
                        estimate=point,
                        lo95=lo,
                        hi95=hi,
                    )
                )

        for subset in sorted({k[0] for k in estimates}):
            means = {}
            for (sub, a, view), vals in estimates.items():
                if sub != subset:
                    continue
                require(len(vals) in (9, 27), "Incomplete paired analysis")
                # Equal draws per seed, equal seeds per fold.
                means[a, view] = np.mean(vals, axis=0)
            for a in ARMS:
                v = {k: x for (arm, k), x in means.items() if arm == a}
                for k, x in v.items():
                    add(subset, a, "level", k, x)
                    b = "main_ref" if k.startswith("main_") else "ref"
                    if k != b:
                        add(subset, a, "change", k, x - v[b])
                for prefix in ["", "main_"]:
                    add(
                        subset,
                        a,
                        "mask_minus_controls",
                        prefix + "bar",
                        v[prefix + "bar"]
                        - (v[prefix + "left"] + v[prefix + "top"]) / 2,
                    )
                add(
                    subset,
                    a,
                    "joint_minus_additive",
                    "both",
                    v["both"] - v["brightness"] - v["contrast"] + v["ref"],
                )
            for a, b in [(ARMS[0], ARMS[1]), (ARMS[2], ARMS[1]), (ARMS[0], ARMS[2])]:
                for k in v:
                    gap = means[a, k] - means[b, k]
                    add(subset, a + " minus " + b, "gap", k, gap)
                    if k != "ref":
                        add(
                            subset,
                            a + " minus " + b,
                            "retention_did",
                            k,
                            gap - (means[a, "ref"] - means[b, "ref"]),
                        )
    draws = pd.DataFrame(rows)
    cols = ["dataset", "arm", "subset", "view"]
    runs = draws.groupby(cols + ["fold", "seed"], as_index=False).mean(
        numeric_only=True
    )
    summary = runs.groupby(cols, as_index=False)[
        METRICS + ["ece", "confident_error", "flip_rate"]
    ].mean()
    counts = runs.groupby(cols, as_index=False).agg(
        runs=("fold", "size"),
        auc_runs=("auc", "count"),
        specificity_runs=("specificity", "count"),
        sensitivity_runs=("sensitivity", "count"),
    )
    summary = summary.merge(counts, on=cols)
    report_dir = OUT / "report"
    files = []
    for name, frame in [
        ("summary", summary),
        ("runs", runs),
        ("draws", draws),
        ("group_counts", groups),
        ("bootstrap", contrasts),
        ("replication", audit),
    ]:
        p = report_dir / (name + ".csv")
        atomic(p, pd.DataFrame(frame).to_csv(index=False).encode())
        files.append(p)
    plot(summary)
    buf = BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files + [report_dir / "lighting.png", report_dir / "lighting.pdf"]:
            z.write(p, p.name)
    atomic(OUT / "stage2_report.zip", buf.getvalue())
    print("PASS 54 tasks", OUT / "stage2_report.zip")


if __name__ == "__main__":
    report()
