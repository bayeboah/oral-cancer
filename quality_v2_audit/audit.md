# OSCC quality v2 pretraining audit

Local CPU checks passed. Cluster hardware, scheduling, image paths and completed model performance remain unverified.

## Sampling replay

Albumentations 2.0.8. All three fixed folds, three training seeds in epoch one, one validation draw per field and three test realisations per field. Counts refer to draws, including repeated images. This replay uses transform decisions without decoding every field. JPEG compression always runs. The optional gates in bit order are Gaussian blur, Gaussian noise, brightness/contrast and hue/saturation/value. Geometry uses horizontal flip, vertical flip and quarter-turn rotation. Activation can yield a visually unchanged image. Maximum absolute pairwise Pearson correlation includes JPEG quality for degradation rows. Screening criteria require every combination, rates within 10 percentage points of 50%, and correlation below 0.17. These are engineering checks and do not prove statistical independence.

|Dataset|Stage|Draws|Patterns observed|Activation rates (%)|Max absolute correlation|
|---|---|---:|---:|---|---:|
|alexandria|training_epoch1|8646|16/16|49.77, 49.80, 49.54, 50.14|0.02942|
|alexandria|geometry|8646|8/8|49.72, 50.50, 50.52|0.01706|
|alexandria|validation|666|16/16|48.20, 56.01, 48.35, 47.15|0.06453|
|alexandria|test|5322|16/16|50.49, 50.77, 49.79, 49.29|0.04221|
|orchid|training_epoch1|37440|16/16|50.11, 49.99, 50.20, 49.51|0.01213|
|orchid|geometry|37440|8/8|50.54, 50.30, 50.31|0.00442|
|orchid|validation|3630|16/16|48.02, 50.06, 50.50, 50.33|0.0313|
|orchid|test|24165|16/16|50.04, 49.70, 50.38, 49.70|0.01458|

## Verification

- 29 unittest cases passed, including actual transformation patterns, replay with zero and four workers, shared reference tensors and the reference-only loss.
- Synthetic control exercise used a miniature model across three folds and three seeds. Training, checkpoint reuse, evaluation and grouped reporting passed. Scores from this exercise have no clinical interpretation.
- Real-data checks used the frozen splits. On each dataset one training field was checked twice for each of 28 evaluation views. All nine configurations passed a CPU forward and backward check on two sampled fields. No real-data fitting was performed.
- The simulated Slurm worker commands passed both argument parsers and the grid check. There are 162 training, 162 evaluation, 18 reporting and 18 benchmarking commands. No jobs submitted.

## Interpretation

Rerun training and evaluation for both datasets because the correction affects optimisation inputs and validation. Keep v1 separate. The reference-only arm has identical source sampling, shared geometric augmentation and one cross-entropy term. Its validation criterion still averages reference and degraded AUC. A comparison estimates the combined change in training strategy, including the second view and consistency loss. Use the no-consistency arm to help separate their effects. Torchvision comparators use random initialisation.

### alexandria

~~~
Verified curated split: cv_manifests_v1\alexandria\fold1.json
28 deterministic views OK alexandria
CPU loss and gradients OK alexandria proposed
CPU loss and gradients OK alexandria reference_only
CPU loss and gradients OK alexandria mobilenetv3_small
CPU loss and gradients OK alexandria shufflenetv2_x0_5
CPU loss and gradients OK alexandria efficientnet_b0
CPU loss and gradients OK alexandria resnet18
CPU loss and gradients OK alexandria ablation_no_consistency
CPU loss and gradients OK alexandria ablation_no_context
CPU loss and gradients OK alexandria ablation_no_wavelet
~~~

### orchid

~~~
Verified curated split: cv_manifests_v1\orchid\fold1.json
28 deterministic views OK orchid
CPU loss and gradients OK orchid proposed
CPU loss and gradients OK orchid reference_only
CPU loss and gradients OK orchid mobilenetv3_small
CPU loss and gradients OK orchid shufflenetv2_x0_5
CPU loss and gradients OK orchid efficientnet_b0
CPU loss and gradients OK orchid resnet18
CPU loss and gradients OK orchid ablation_no_consistency
CPU loss and gradients OK orchid ablation_no_context
CPU loss and gradients OK orchid ablation_no_wavelet
~~~
