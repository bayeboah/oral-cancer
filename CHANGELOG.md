# Changelog

## Current repository organization — 21 November 2026

Project documentation, tests, cluster scripts, and logs are organized into
`docs/`, `tests/`, `scripts/slurm/`, and `logs/`. Final context-study runs and
their source identities are preserved. See `README.md` for the current workflow.

## Historical pipeline notes

The material below describes an earlier pipeline. Its commands and references
to legacy files are historical and do not describe the current repository.

### Pipeline rewrite — what changed and what to write in the manuscript

Originals are preserved in `legacy/` (including the pre-rewrite checkpoint as
`legacy/best_model_pre_rewrite.pth`).

## Run order

```bash
python prepare_cache.py     # once; also re-run after adding images
python train.py --amp
python evaluate.py --robustness
```

`train.py` writes three files that `evaluate.py` consumes and never recomputes:

| file | contents |
|---|---|
| `splits.json` | the exact train/val/test file lists |
| `operating_point.json` | decision thresholds fitted on **validation** |
| `best_model.pth` | best checkpoint by `--monitor` (default val AUC) |

The old checkpoint will not load into the new model (`AttentionFusion` input went
from 2C to 3C). `evaluate.py` raises a clear error rather than loading partially.

---

## 1. Correctness fixes in the training loop

**Three forward passes became two.** The loop ran the SAM ascent pass, the SAM
descent pass, and then a third `outputs = model(inputs)` used only to compute
training metrics. That third pass ran *after* the weight update with dropout
active, so reported train accuracy described a different model than the reported
train loss — and it cost roughly a third of every epoch. The metrics now come
from the logits of the first pass.

**BatchNorm statistics are frozen during SAM's perturbed pass.** All three
forwards previously ran in `train()` mode, so `running_mean` / `running_var`
were a blend of the clean weights, the adversarially perturbed weights, and the
post-update weights. Every eval-mode number was computed with corrupted
normalisation statistics. This is the standard `disable_running_stats` fix from
the reference SAM implementation.

**Class-weighted loss is accumulated correctly.**
`CrossEntropyLoss(weight=…, reduction='mean')` divides by the *sum of sample
weights* in the batch, not the batch size, so `loss.item() * batch_size / total`
was not the weighted mean of anything — it drifted with each batch's class
composition. Accumulation is now against the weight sum.

## 2. Splitting

**Grouped, stratified, and persisted.** Images are named
`<Set>_<Class>_<Mag>_<N>`, and consecutive `N` within a set are sequential fields
from the same specimen, so a per-image random split put near-duplicate fields in
train *and* test. Splitting now happens at the level of contiguous blocks of
`--block_size` (default 5) consecutive acquisitions, independently within each
(set, class, magnification) stratum — which stratifies class and magnification
across the splits for free.

Measured effect on the real 1224-image dataset:

| | old `random_split` | new block split |
|---|---|---|
| train OSCC % | 76.3 | 76.4 |
| val OSCC % | **81.6** | 76.2 |
| test OSCC % | 76.4 | 76.0 |

That 81.6% is the number the previous run's val accuracy kept landing on: the
model was emitting a constant "OSCC" prediction and scoring the majority-class
baseline of an unrepresentative validation split.

> **Limitation to state explicitly.** The public Rahman release carries no
> patient or slide identifiers, so block grouping is a *mitigation* for
> near-duplicate leakage, not a true patient-level split. Say so in Limitations,
> and say that external validation on NDB-UFES is the primary generalisation
> evidence.

**The split is written to `splits.json` and reused verbatim.** Previously
`evaluate.py` reconstructed the test split by re-running `random_split` with the
same seed. That silently returned a *training-contaminated* set if the seed, the
split ratios, or the number of files on disk ever changed. The loader now
refuses to run if the split file references missing files, and warns (rather than
re-splitting) if new files appear.

## 3. Threshold selection — the one a reviewer would have caught

The previous `evaluate.py` computed Youden's J from the **test set's own labels**
and then reported "optimised" accuracy, sensitivity and specificity at that
threshold on the same data, and saved that confusion matrix as the headline
figure. That is threshold selection on the evaluation set.

Thresholds are now fitted once on **validation** in `train.py`, written to
`operating_point.json`, and applied frozen to internal test and to every external
set. `evaluate.py` refuses to run if that file is absent rather than fitting one
itself. Three operating points are reported side by side: 0.50, validation
Youden, and the highest threshold still reaching 95% sensitivity.

## 4. Reporting

- **Balanced accuracy leads.** Plain accuracy has a ~76% floor here from the
  majority class alone; every table prints the majority-class baseline next to
  it. Note that turning on class weighting makes plain accuracy *fall* while the
  model improves — that is expected, and it is why the other columns exist.
- **Point estimates are plug-in values on the actual sample.** The previous code
  reported the bootstrap *mean*, which is a different, mildly biased quantity.
- **The bootstrap is stratified by class.** The previous version silently
  discarded single-class resamples, quietly shrinking the effective replicate
  count and skewing the interval. Also, its comment said "90% CI" while the code
  computed 95%.
- Per-epoch logging now shows balanced accuracy, sensitivity, specificity and
  AUC. `training_history.csv` holds everything for plotting.
- Explanation figures are generated for a deliberate TP / TN / FP / FN set. The
  previous code always explained whichever filename sorted first.

## 5. Resolution, caching, and augmentation

- **256 px** (was 128). At 128 px a nucleus spans roughly 3 pixels, so nuclear
  pleomorphism — the actual diagnostic feature — was not present in the tensor.
- **`prepare_cache.py`** pre-resizes once to short-side 288 px. Decoding 856
  multi-megabyte JPEGs per epoch on a single worker was starving the GPU.
  Combined with `--num_workers 8`, `pin_memory` and bf16 autocast, epochs should
  be faster than before despite 4× the pixels.
- **Augmentation is calibrated, not destructive.** The old stack applied, to a
  128 px thumbnail, all of: blur up to radius 7, Gaussian noise at σ=0.2, JPEG
  quality 50, coarse dropout, elastic warp, ±45° rotation with **constant-black
  corner fill**, and two independent colour shifts. The black corners are a
  spurious cue a network can key on; they are now reflect-filled. The default
  `--aug medium` keeps flips, rotations, mild affine, H&E stain jitter and light
  blur/noise. `--aug heavy` reproduces the original stack for a labelled
  ablation.
- **The low-resource-clinic story moved to test time.** `evaluate.py
  --robustness` reports metrics under defocus, sensor noise, JPEG q40, stain
  shift, low light and 4× downscale. That is a robustness *table* — a much
  stronger result than the same perturbations applied as a training handicap.
- Evaluation geometry is `SmallestMaxSize` + `CenterCrop`, which preserves
  apparent magnification. The old square `Resize` squashed the field and changed
  the scale of the structures being classified.

## 6. Hyperparameters

| | old | new | why |
|---|---|---|---|
| `learning_rate` (OneCycle max) | 3e-3 | 3e-4 | ~10× too high for AdamW. In the old log, train loss fell to 0.61 by epoch 4 at LR 2.4e-4, rose again to 0.69 as the LR ramped, then flatlined once it peaked. |
| `label_smoothing` | 0.1 | 0.05 | The model was underfitting; less smoothing on top of SAM and class weighting. |
| `monitor` | val loss | val AUC | Threshold-free, so it does not interact with the reweighted decision boundary. |

## 7. `model/MBC.py` — two implementation fixes

The three-stream DWT / multi-scale-depthwise / CNN-TCN design is unchanged.

**Initialisation.** `kaiming_normal_(nonlinearity='relu')` was applied to *every*
`Linear`, including `att_fc2`, which feeds a **Sigmoid**. A gain-1.414 init
saturates that gate at step 0, so the attention branch starts dead. `att_fc1`,
`att_fc2`, `fc_out` and `classifier` now use Xavier.

**Second-order pooling.** The covariance was computed with a `bmm` and then
collapsed by `cov.mean(-1)`, which discards nearly everything the operation
produced — the diagonal (per-channel energy, distinct from the GAP mean) never
reached the classifier. The covariance is now signed-square-root and Frobenius
normalised (standard conditioning for second-order descriptors), and both the
diagonal and the mean off-diagonal are concatenated with the GAP vector.
`AttentionFusion` input goes from 2C to 3C.

---

## Known remaining limitations

1. **No patient-level split** — see above. This is the single biggest thing a
   histopathology reviewer will raise.
2. **Receptive field.** After the stride-2 DWT the network holds 64 channels at
   H/2 × W/2 with no further downsampling. `dw3/dw5/dw7` gives RF ≈ 7, and the
   TCN operates on the *raster-flattened* feature map, so its dilations act
   mostly horizontally. Total RF is roughly 20 px of the feature map. The model
   sees texture, not tissue architecture. Adding two stride-2 stages would be the
   next substantial gain — but it changes the architecture you are proposing, so
   it was left alone.
3. **NDB-UFES label mapping.** `prepare_datasets.py` maps Leukoplakia → "Normal".
   Leukoplakia is a potentially-malignant disorder, not normal mucosa, and the
   training "Normal" class is normal epithelium from a different lab and stain.
   That external set therefore measures dataset shift as much as diagnostic
   skill. Either reframe it as an OSCC-vs-non-OSCC specificity probe, or report
   it separately from a like-for-like external test.
4. **Class prevalence is inverted externally** — NDB-UFES is 122 Normal / 76 OSCC
   against training's 290 / 934. Report PPV/NPV with that prevalence stated, or
   they will not mean what a reader assumes.
