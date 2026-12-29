"""
Training.

Changes from the previous version, in order of how much they matter:

1. ONE forward pass produces both the loss and the training metrics.
   Previously the loop ran three forwards per batch: the SAM ascent pass, the
   SAM descent pass, and a third `outputs = model(inputs)` used only for
   metrics. That third pass ran AFTER the weight update, in train() mode with
   dropout active, so the reported train accuracy described a different model
   than the reported train loss -- and it cost ~33% of every epoch.

2. AdamW is the default optimizer for the main low-quality scanner pipeline.
   SAM remains available as an explicit ablation, and when used, BatchNorm
   running statistics are frozen during SAM's perturbed pass.
   All three forwards previously ran in train() mode, so `running_mean` and
   `running_var` were a blend of the clean weights, the adversarially perturbed
   weights and the post-update weights. Eval-mode behaviour was being corrupted
   by the optimiser. This is the standard `disable_running_stats` fix from the
   reference SAM implementation.

3. Class-weighted loss is accounted for correctly.
   `CrossEntropyLoss(weight=..., reduction='mean')` divides by the SUM OF SAMPLE
   WEIGHTS in the batch, not the batch size. `loss.item() * batch_size / total`
   is therefore not the weighted mean of anything; it drifts with each batch's
   class composition. We accumulate against the weight sum instead.

4. Validation reports balanced accuracy, sensitivity, specificity and AUC every
   epoch, not just accuracy. On this dataset "always predict OSCC" scores 81.6%
   accuracy, so accuracy alone cannot tell you whether the model has learned
   anything. Once class weighting is on, plain accuracy will FALL while the
   model gets better -- you need the other columns to see that.

5. Model selection is on a configurable validation metric (default AUC, which is
   threshold-free and so does not interact with the reweighted decision
   boundary). Primary classification metrics use the fixed threshold 0.50.
   An optional sensitivity-target threshold is fitted on validation only.
"""
import copy
import csv
import json
import os
os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
import random

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules.batchnorm import _BatchNorm

from config import get_config
from data_loader import get_dataloaders, get_internal_loader
from metrics import binary_metrics, safe_auc, threshold_at_sensitivity
from model import MultiStreamWaveletNet
from detail_protocol import is_detail
from data_integrity import checkpoint_provenance, atomic_json, atomic_output
from sam import SAM


# --------------------------------------------------------------------------- #
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def disable_running_stats(model):
    """Freeze BN running stats (used for SAM's perturbed forward pass)."""
    for m in model.modules():
        if isinstance(m, _BatchNorm):
            m._sam_momentum_backup = m.momentum
            m.momentum = 0.0


def enable_running_stats(model):
    for m in model.modules():
        if isinstance(m, _BatchNorm) and hasattr(m, '_sam_momentum_backup'):
            m.momentum = m._sam_momentum_backup


def compute_class_weights(train_labels, num_classes, mode, class_names=None,
                          cancer_weight=1.25):
    counts = np.bincount(np.asarray(train_labels, dtype=int), minlength=num_classes)
    counts = np.maximum(counts, 1)
    if mode == 'none':
        w = np.ones(num_classes, dtype=np.float32)
    elif mode == 'cancer_emphasis':
        w = np.ones(num_classes, dtype=np.float32)
        if class_names and 'OSCC' in class_names:
            w[class_names.index('OSCC')] = float(cancer_weight)
        else:
            w[-1] = float(cancer_weight)
    elif mode == 'sqrt_inverse':
        w = np.sqrt(len(train_labels) / (num_classes * counts.astype(np.float64)))
    else:                                                     # inverse
        w = len(train_labels) / (num_classes * counts.astype(np.float64))
    return counts, torch.tensor(w, dtype=torch.float32)


class FocalLoss(nn.Module):
    """
    Focal Loss forces the model to focus on hard/borderline examples 
    by down-weighting the loss of easy, confident predictions.
    """
    def __init__(self, weight=None, gamma=2.0, label_smoothing=0.0):
        super().__init__()
        self.weight = weight
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none', label_smoothing=self.label_smoothing)
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        
        if self.weight is not None:
            w = self.weight[targets]
            return (focal_loss * w).sum() / w.sum().clamp_min(1e-12)
        return focal_loss.mean()

@torch.no_grad()
def run_validation(model, loader, criterion, device, weights, pos_idx, amp_dtype):
    model.eval()
    loss_sum, weight_sum = 0.0, 0.0
    probs_all, targets_all = [], []
    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True).long()
        with torch.autocast('cuda', dtype=amp_dtype, enabled=amp_dtype is not None):
            outputs = model(inputs)
            loss = criterion(outputs, targets)
        w = float(weights[targets].sum().item())
        loss_sum += float(loss.item()) * w
        weight_sum += w
        probs_all.append(torch.softmax(outputs.float(), dim=1)[:, pos_idx].cpu())
        targets_all.append(targets.cpu())

    y_prob = torch.cat(probs_all).numpy()
    y_true = (torch.cat(targets_all).numpy() == pos_idx).astype(int)
    return loss_sum / max(weight_sum, 1e-12), y_true, y_prob


def fit_operating_point(va_true, va_prob, class_names, pos_idx, epoch, config):
    """Fit the Sens>=0.95 threshold on VALIDATION and write it to
    disk immediately. Called every time a new best checkpoint is saved, so a
    checkpoint on disk always has a matching, valid operating point -- even if
    the run is interrupted (time limit, crash) before it would otherwise reach
    the end of training.
    """
    t_sens95 = threshold_at_sensitivity(va_true, va_prob, 0.95)
    operating_point = {
        'fitted_on': 'validation split',
        'source_split_file': config.split_file,
        'best_epoch': int(epoch + 1),
        'monitor': config.monitor,
        'class_names': class_names,
        'positive_class': class_names[pos_idx],
        'positive_index': int(pos_idx),
        'val_auc': safe_auc(va_true, va_prob),
        'threshold_default': 0.5,
        'threshold_sens95': float(t_sens95),
        'val_metrics_at_sens95': binary_metrics(va_true, va_prob, t_sens95),
        'val_metrics_at_0.5': binary_metrics(va_true, va_prob, 0.5),
    }
    atomic_json(config.operating_point_path, operating_point)
    return operating_point


# --------------------------------------------------------------------------- #
def main(argv=None):
    config = get_config(argv)
    if config.num_epochs < 1:
        raise ValueError('num_epochs must be positive.')
    if os.path.exists(config.checkpoint_path + '.done'):
        raise FileExistsError('This run is complete. Choose new output paths for a new experiment.')
    set_seed(config.seed)
    os.makedirs(config.out_dir, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    amp_dtype = None
    if config.amp and device.type == 'cuda' and torch.cuda.is_bf16_supported():
        amp_dtype = torch.bfloat16
    elif config.amp:
        print('  ! --amp requested but bfloat16 is unavailable here; running fp32.')
    print(f'Using device: {device}' + (' (bf16 autocast)' if amp_dtype else ''))

    # ------------------------------------------------------------------ data
    train_loader, val_loader, _test_loader, class_names = get_dataloaders(config)
    low_val_loader = (get_internal_loader(config, 'val', quality='low')[0]
                      if config.quality_mode == 'paired' else None)
    if low_val_loader is not None:
        print('Checkpoint selection: equal-weight mean of high/low validation metrics. '
              'Low-quality validation corruptions are fixed per image.')
    print(f'Classes: {class_names}')
    config.training_budget['steps_per_epoch'] = len(train_loader)
    config.training_budget['max_optimizer_steps'] = len(train_loader) * config.num_epochs
    atomic_json(os.path.join(config.out_dir, 'training_run.json'), {
        'config': vars(config), 'provenance': checkpoint_provenance(config),
        'early_stopping_enabled': not config.no_early_stopping,
    })
    pos_idx = class_names.index('OSCC') if 'OSCC' in class_names else len(class_names) - 1
    print(f'Positive class for sensitivity/AUC: "{class_names[pos_idx]}" (index {pos_idx})')

    train_labels = train_loader.dataset.targets
    counts, weights = compute_class_weights(train_labels, config.num_classes,
                                            config.class_weighting, class_names,
                                            config.cancer_weight)
    weights = weights.to(device)
    print(f'Train class counts:  {dict(zip(class_names, counts.tolist()))}')
    print(f'Loss weights ({config.class_weighting}): '
          f'{dict(zip(class_names, np.round(weights.cpu().numpy(), 3).tolist()))}')

    # ----------------------------------------------------------------- model
    if is_detail(config):
        from model.detail import WholeImageDetailNet
        model = WholeImageDetailNet(config.experiment_id, config.in_channels, config.num_classes,
                                    config.embed_dim, config.dropout).to(device)
    else:
        model = MultiStreamWaveletNet(in_channels=config.in_channels,
                                  num_classes=config.num_classes,
                                  embed_dim=config.embed_dim,
                                  dropout=config.dropout).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Trainable parameters: {n_params:,}')

    if config.loss == 'focal':
        criterion = FocalLoss(weight=weights, gamma=config.focal_gamma,
                              label_smoothing=config.label_smoothing)
        print(f'Loss: focal (gamma={config.focal_gamma}, '
              f'label_smoothing={config.label_smoothing})')
    else:
        criterion = nn.CrossEntropyLoss(weight=weights,
                                        label_smoothing=config.label_smoothing)
        loss_name = 'cross-entropy' if config.class_weighting == 'none' else 'weighted cross-entropy'
        print(f'Loss: {loss_name} '
              f'(label_smoothing={config.label_smoothing})')
    if config.optimizer == 'sam':
        optimizer = SAM(list(model.parameters()), torch.optim.AdamW, adaptive=True,
                        rho=config.sam_rho, lr=config.learning_rate,
                        weight_decay=config.weight_decay)
        scheduler_optimizer = optimizer.base_optimizer
        print(f'Optimizer: SAM + AdamW (rho={config.sam_rho})')
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate,
                                      weight_decay=config.weight_decay)
        scheduler_optimizer = optimizer
        print('Optimizer: AdamW')

    if config.scheduler == 'onecycle':
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            scheduler_optimizer, max_lr=config.learning_rate,
            steps_per_epoch=len(train_loader), epochs=config.num_epochs,
            pct_start=0.3, div_factor=25.0, anneal_strategy='cos', final_div_factor=1e4)
    elif config.scheduler == 'cosine':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            scheduler_optimizer, T_max=config.num_epochs,
            eta_min=config.learning_rate / 100.0)
    elif config.scheduler == 'plateau':
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            scheduler_optimizer, mode='min',
            factor=config.plateau_factor, patience=config.plateau_patience)
    else:
        scheduler = None
    print(f'LR scheduler: {config.scheduler}')

    higher_is_better = config.monitor in ('auc', 'balanced_acc')
    best_score = -np.inf if higher_is_better else np.inf
    best_state, best_epoch = None, -1
    patience_counter = 0
    patience_start = int(config.patience_start_frac * config.num_epochs)
    history = []
    operating_point = None

    print(f'\nStarting training (monitor: val_{config.monitor})...')
    header = (f'{"ep":>4} {"lr":>9} | {"tr_loss":>8} {"tr_bacc":>8} | '
              f'{"va_loss":>8} {"va_acc":>7} {"va_bacc":>8} {"va_sens":>8} '
              f'{"va_spec":>8} {"va_auc":>7}')
    print(header)
    print('-' * len(header))

    for epoch in range(config.num_epochs):
        # ---------------------------------------------------------- train
        model.train()
        loss_sum, weight_sum = 0.0, 0.0
        probs_all, targets_all = [], []

        for inputs, targets in train_loader:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True).long()

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=amp_dtype, enabled=amp_dtype is not None):
                outputs = model(inputs)
                loss = criterion(outputs, targets)
            loss.backward()
            logits = outputs.detach().float()

            if config.optimizer == 'sam':
                # Pass 2: perturbed weights. BN stats frozen -- this parameter
                # state is never the one we evaluate at.
                disable_running_stats(model)

                def closure():
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast('cuda', dtype=amp_dtype, enabled=amp_dtype is not None):
                        l = criterion(model(inputs), targets)
                    l.backward()
                    return l

                optimizer.step(closure)
                enable_running_stats(model)
            else:
                optimizer.step()

            if config.scheduler == 'onecycle':
                scheduler.step()

            w = float(weights[targets].sum().item())
            loss_sum += float(loss.item()) * w
            weight_sum += w
            probs_all.append(torch.softmax(logits, dim=1)[:, pos_idx].cpu())
            targets_all.append(targets.cpu())

        enable_running_stats(model)
        train_loss = loss_sum / max(weight_sum, 1e-12)
        tr_true = (torch.cat(targets_all).numpy() == pos_idx).astype(int)
        tr_prob = torch.cat(probs_all).numpy()
        tr = binary_metrics(tr_true, tr_prob, 0.5)

        # ------------------------------------------------------------ val
        val_loss, va_true, va_prob = run_validation(
            model, val_loader, criterion, device, weights, pos_idx, amp_dtype)
        va = binary_metrics(va_true, va_prob, 0.5)
        quality_metrics = {'high': dict(va)}
        quality_history = {}
        if low_val_loader is not None:
            low_loss, low_true, low_prob = run_validation(
                model, low_val_loader, criterion, device, weights, pos_idx, amp_dtype)
            if not np.array_equal(va_true, low_true):
                raise RuntimeError('High/low validation labels are not aligned.')
            low_metrics = binary_metrics(low_true, low_prob, 0.5)
            quality_metrics['low'] = low_metrics
            quality_history = {'val_high_loss': val_loss, 'val_low_loss': low_loss}
            metric_keys = ('accuracy', 'balanced_accuracy', 'sensitivity', 'specificity',
                           'auc', 'auprc', 'f1', 'mcc', 'brier', 'f2', 'ppv', 'npv',
                           'nll', 'ece15', 'confident_error_rate')
            for quality, values in quality_metrics.items():
                quality_history.update({f'val_{quality}_{k}': values[k] for k in metric_keys})
                print(f'  Validation {quality}: AUC={values["auc"]:.4f} '
                      f'balanced_accuracy={values["balanced_accuracy"]:.4f} '
                      f'sensitivity={values["sensitivity"]:.4f} '
                      f'specificity={values["specificity"]:.4f}')
            # Macro-average quality conditions, never pool paired observations as independent.
            va = {k: float(np.mean([quality_metrics['high'][k], low_metrics[k]]))
                  for k in metric_keys}
            val_loss = (val_loss + low_loss) / 2.0

        if config.scheduler == 'cosine':
            scheduler.step()
        elif config.scheduler == 'plateau':
            scheduler.step(val_loss)

        lr_now = scheduler_optimizer.param_groups[0]['lr']
        print(f'{epoch + 1:>4} {lr_now:>9.2e} | {train_loss:>8.4f} '
              f'{tr["balanced_accuracy"]:>8.4f} | {val_loss:>8.4f} '
              f'{va["accuracy"]:>7.4f} {va["balanced_accuracy"]:>8.4f} '
              f'{va["sensitivity"]:>8.4f} {va["specificity"]:>8.4f} {va["auc"]:>7.4f}')

        history.append({
            'epoch': epoch + 1, 'lr': lr_now,
            'train_loss': train_loss,
            'train_balanced_accuracy': tr['balanced_accuracy'],
            'train_auc': tr['auc'],
            'train_brier': tr['brier'],
            'val_loss': val_loss,
            **quality_history,
            **{f'val_{k}': va[k] for k in
               ('accuracy', 'balanced_accuracy', 'sensitivity', 'specificity',
                'auc', 'auprc', 'f1', 'mcc', 'brier', 'nll', 'ece15', 'confident_error_rate')},
        })
        # Persist every completed epoch, including epochs that do not improve.
        with atomic_output(config.history_path, newline='', encoding='utf-8') as fh:
            writer = csv.DictWriter(fh, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)

        # -------------------------------------------------- model selection
        score = {'auc': va['auc'],
                 'balanced_acc': va['balanced_accuracy'],
                 'loss': val_loss}[config.monitor]
        if not np.isfinite(score):
            score = -np.inf if higher_is_better else np.inf
        improved = score > best_score if higher_is_better else score < best_score

        if improved:
            best_score, best_epoch, patience_counter = score, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': best_state,
                'provenance': checkpoint_provenance(config),
                'scheduler_state_dict': scheduler.state_dict() if scheduler is not None else None,
                'monitor': config.monitor,
                'best_score': float(score),
                'val_metrics': va,
                'val_quality_metrics': quality_metrics,
                'validation_quality_aggregation': 'mean' if low_val_loader is not None else 'high_only',
                'class_names': class_names,
                'pos_idx': pos_idx,
                'config': vars(config),
            }
            with atomic_output(config.checkpoint_path, 'wb') as fh:
                torch.save(checkpoint, fh)
            print(f'     -> new best val_{config.monitor}={score:.4f}, saved '
                  f'{config.checkpoint_path}')

            if not config.skip_operating_point:
                operating_point = fit_operating_point(va_true, va_prob, class_names,
                                                      pos_idx, epoch, config)
                print(f"     -> operating point updated -> {config.operating_point_path} "
                      f"(sensitivity-target thr {operating_point['threshold_sens95']:.4f})")
        elif not config.no_early_stopping and epoch >= patience_start:
            patience_counter += 1
            if patience_counter >= config.patience:
                print(f'Early stopping at epoch {epoch + 1} '
                      f'(no val_{config.monitor} improvement in {config.patience} epochs).')
                break

    if best_epoch < 0:
        raise RuntimeError('No finite validation score produced a checkpoint; run is incomplete.')
    print(f'\nTraining complete. Best epoch {best_epoch + 1} '
          f'(val_{config.monitor}={best_score:.4f}).')

    # ------------------------------------------------ fit operating point
    # Fitted on VALIDATION and frozen, and written to disk every time a new
    # best checkpoint is saved (see the `improved` branch above) -- not just
    # here at the end. That way an interrupted run (time limit, crash, etc.)
    # still leaves behind a checkpoint with a matching, valid operating point,
    # instead of a checkpoint with no usable threshold at all.
    if config.skip_operating_point:
        print('Operating point fitting skipped (--skip_operating_point).')
    elif operating_point is None:
        # No epoch ever improved on best_score (e.g. num_epochs == 0). Fit it
        # once here as a fallback so the run still produces a usable file.
        if best_state is not None:
            model.load_state_dict(best_state)
        _vl, va_true, va_prob = run_validation(model, val_loader, criterion, device,
                                               weights, pos_idx, amp_dtype)
        operating_point = fit_operating_point(va_true, va_prob, class_names,
                                              pos_idx, best_epoch, config)

    if operating_point is not None:
        print(f"Operating point (from best epoch {operating_point['best_epoch']}) "
              f"-> {config.operating_point_path}")
        print(f"  Sens>=0.95 threshold {operating_point['threshold_sens95']:.4f}  "
              f"(val spec {operating_point['val_metrics_at_sens95']['specificity']:.3f})")

    # ------------------------------------------------------------- outputs
    if history:
        ep = [h['epoch'] for h in history]
        fig, axes = plt.subplots(1, 4, figsize=(20, 4.2))
        axes[0].plot(ep, [h['train_loss'] for h in history], label='Train')
        axes[0].plot(ep, [h['val_loss'] for h in history], label='Val')
        axes[0].set_title('Training / validation loss')
        axes[1].plot(ep, [h['train_balanced_accuracy'] for h in history], label='Train')
        axes[1].plot(ep, [h['val_balanced_accuracy'] for h in history], label='Val')
        axes[1].axhline(0.5, ls=':', c='grey', label='Chance')
        axes[1].set_title('Balanced accuracy')
        axes[2].plot(ep, [h['val_sensitivity'] for h in history], label='Sensitivity')
        axes[2].plot(ep, [h['val_specificity'] for h in history], label='Specificity')
        axes[2].set_title('Validation sens / spec')
        axes[3].plot(ep, [h['val_auc'] for h in history], label='Val AUC')
        axes[3].axhline(0.5, ls=':', c='grey', label='Chance')
        axes[3].set_title('Validation AUC')
        for ax in axes:
            ax.set_xlabel('Epoch')
            ax.legend(fontsize=8)
            ax.grid(alpha=0.3)
        if best_epoch >= 0:
            for ax in axes:
                ax.axvline(best_epoch + 1, ls='--', c='k', alpha=0.4)
        fig.tight_layout()
        out = os.path.join(config.out_dir, 'Training_Curves.png')
        fig.savefig(out, dpi=200)
        plt.close(fig)
        print(f'Curves -> {out}\nHistory -> {config.history_path}')

    if getattr(config, 'cv_dataset', ''):
        print('\nNext: cv_run.py evaluate with the same dataset, arm, fold, seed and run paths.')
    else:
        print('\nNext: python evaluate.py' + (' --robustness' if config.robustness else ''))

    # A completion sentinel, separate from operating_point_path. The operating
    # point now gets (re)written on every improving epoch, so its existence no
    # longer means training is finished -- only that it's in sync with
    # whatever checkpoint currently exists. This file is written exactly once,
    # here, after the loop has truly ended (early stopping or num_epochs), so
    # a driver script can check for THIS to decide whether to skip retraining.
    done_path = config.checkpoint_path + '.done'
    with atomic_output(done_path, encoding='utf-8') as fh:
        fh.write(f'best_epoch={best_epoch + 1}\nbest_score={best_score}\n')
    print(f'Done marker -> {done_path}')


if __name__ == '__main__':
    main()
