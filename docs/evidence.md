# Manuscript evidence map

Analyses use field-level repository labels. Alexandria and ORCHID were trained and evaluated separately. Each fold holds out entire proxy groups. Every field contributes to one outer test fold. Seeds and simulated views repeat fields, so records are correlated.

| Manuscript item | Source |
|---|---|
| Table 1 and S8, partitioning | [Grouping records](../training/cv_preparation), [frozen folds](../training/cv_manifests_v1), [field inventory](../analysis/diagnostics/fields.csv) |
| Table 2, S6 and S7, retention | [Paired bootstrap](../analysis/retention/retention.csv), [fold results](../analysis/retention/folds.csv), [group influence](../analysis/diagnostics/influence_did.csv) |
| Tables 3–4 and S1–S3, discrimination, ablations and calibration | [Performance](../results/performance.csv), [comparisons](../analysis/comparisons/q2_comparisons.json), [fit metrics](../analysis/robustness/fits.csv) |
| S4–S5, checkpoints and augmentation | [Attribution records](../analysis/comparisons/q2_explainability_audit.json), [sampling audit](../training/quality_v2_audit) |
| S9, magnification and differentiation grade | [Subgroups](../analysis/comparisons/q2_subgroup_summary.json) |
| S10 and S19, selective error | [Transitions](../analysis/diagnostics/transitions.csv), [fixed coverage](../analysis/robustness/fixed_coverage_summary.csv), [fixed confidence](../analysis/robustness/confidence.csv) |
| S11 and S20, acquisition | [Dimensions](../analysis/diagnostics/metadata_only.csv), [resolution-specific estimates](../analysis/diagnostics/folds.csv), [within-group specificity](../analysis/robustness/within_group_summary.csv) |
| S12–S15, replay, masking and lighting | [Perturbation results](../results/lighting), [bootstrap](../results/lighting/bootstrap.csv) |
| S16–S18, instability | [Single-class predictions](../results/low_light_failures.csv), [fold omission](../analysis/robustness/omit_contrasts.csv), [lighting interactions](../analysis/robustness/interaction.csv) |

## Identifiers

| Manuscript term | Archived identifier | Location under results/quality |
|---|---|---|
| Reference-only supervision | reference_only | extension/reference_only |
| Paired supervision without JS | ablation_no_consistency | extension/ablation_no_consistency |
| Paired supervision with JS | proposed | context |
| Without the Haar stream | ablation_no_wavelet | extension/ablation_no_wavelet |
| Without deeper context | ablation_no_context | extension/ablation_no_context |
| Four comparison networks | shufflenetv2_x0_5, mobilenetv3_small, efficientnet_b0, resnet18 | extension, one folder per network |

Each experiment contains dataset / fold / seed directories. For example, [Alexandria fold 1, seed 1](../results/quality/context/alexandria/f1/s1) includes a training history, checkpoint selection, validation predictions and a held-out assessment. Original filenames and embedded provenance fields retain their run identifiers.

- **low** denotes the main mixed degradation seen during paired training. **low_light** is a separate stress condition. The two compact result tables use the display names paired, paired_js and main.
- Performance values are fractions. Blank confidence ECE cells indicate configurations outside the three-strategy calibration analysis. AUC retention is the difference between two changes from reference, calculated before rounding.
- The reference condition has one actual draw. Early diagnostic tables label its draw by seed minus one. The robustness analysis aligns it by seed and assigns draw zero.
- Sensitivity and specificity use a threshold of 0.5. A single-class fit assigns every field across all three low-light draws to the same class. The nine fits per strategy are descriptive repeated evaluations.
- Three replayed decisions differed among 442,305 records in the additional evaluation. The original held-out predictions supply the main estimates.

## Figures

[Figure 1](../figures/Fig1.png) shows the architecture and objectives. [Figure 2](../figures/Fig2.png) compares AUC and balanced accuracy. [Figure 3](../figures/Fig3.png) separates the lighting effects. [Figure 4](../figures/Fig4.png) shows OSCC probability calibration and selective error. [S1](../figures/FigS1.png) and [S2](../figures/FigS2.png) illustrate selected Alexandria and ORCHID fields. These maps have no independently adjudicated localisation reference.
