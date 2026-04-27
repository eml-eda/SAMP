import copy
import torch
import torch.nn as nn
import torch_pruning as tp


class NegImportance(tp.importance.Importance):
    """Wrapper to invert importance for right-tail pruning."""
    def __init__(self, base_imp):
        self.base_imp = base_imp

    def __call__(self, group):
        scores = self.base_imp(group)
        if scores is None:
            return None
        return -scores


def _compute_step_ratios(total_ratio, steps):
    """converts total pruning ratio into per-step ratio"""
    return [1 - (1 - total_ratio) ** (1 / steps)] * steps

def _compute_step_ratios_linear(total_ratio, steps):
    """
    computes pruning ratio dynamically using a linear cumulative schedule
    prevents compounding integer rounding errors that occur with constant exponential decay (function above))
    """
    if total_ratio <= 0:
        return [0.0] * steps

    # create linear milestones (es [0.1, 0.2, 0.3, 0.4, 0.5])
    cumulative_targets = [(i + 1) * (total_ratio / steps) for i in range(steps)]
    
    step_ratios = []
    current_sparsity = 0.0
    
    for target in cumulative_targets:
        # compute percentage of the remaining channels must be pruned to reach the target cumulative sparsity
        ratio = (target - current_sparsity) / (1.0 - current_sparsity)
        step_ratios.append(ratio)
        current_sparsity = target  # Update our assumed state
        
    return step_ratios


def _accumulate_hessian_importance(model, loader, device, max_batches=20):
    """Compute Fisher-diagonal approximation via per-sample gradients."""
    imp = tp.importance.HessianImportance(group_reduction="mean")
    imp.zero_grad()

    criterion = nn.CrossEntropyLoss(reduction='none')
    model.eval()

    for i, (inputs, targets) in enumerate(loader):
        if i >= max_batches:
            break

        inputs, targets = inputs.to(device), targets.to(device)
        outputs = model(inputs)
        losses = criterion(outputs, targets)

        for l in losses:
            model.zero_grad()
            l.backward(retain_graph=True)
            imp.accumulate_grad(model)

    return imp


def iterative_hessian_pruning(
    model,
    loader_train,
    example_inputs,
    device,
    pruning_steps,
    pruning_ratio,          # left tail
    right_tail_ratio=0.0,   # right tail
    ignored_layers=None,
    global_pruning=True,
    # interleave_finetune_fn=None,  # optional callback
):
    """
    iterative Hessian pruning with optional right-tail pruning

    Args:
        model: nn.Module
        loader_train: dataloader for importance estimation
        example_inputs: tensor for dependency graph
        device: torch device
        pruning_ratio: standard pruning ratio (low-importance)
        right_tail_ratio: additional pruning on high-importance tail
        pruning_steps: number of pruning iterations
        ignored_layers: layers to exclude
        global_pruning: bool
        # interleave_finetune_fn: function(model, step_idx) for short recovery

    Returns:
        pruned_model
    """

    pruned_model = model
    original_total_params = sum(p.numel() for p in pruned_model.parameters())

    ignored_layers = ignored_layers or []

    # compute per-step ratios
    left_step_ratios = _compute_step_ratios_linear(pruning_ratio, pruning_steps)
    right_step_ratios = _compute_step_ratios_linear(right_tail_ratio, pruning_steps) if right_tail_ratio > 0 else [0.0]*pruning_steps

    for step in range(pruning_steps):
        print(f"\n[Step {step+1}/{pruning_steps}]")

        # ---compute Hessian importance ---
        base_imp = _accumulate_hessian_importance(
            pruned_model,
            loader_train,
            device,
            max_batches=10
        )

        # --- LEFT-tail pruning (low importance) ---
        if left_step_ratios[step] > 0:
            pruner_left = tp.pruner.MetaPruner(
                model=pruned_model,
                example_inputs=example_inputs,
                importance=base_imp,
                pruning_ratio=left_step_ratios[step],
                ignored_layers=ignored_layers,
                global_pruning=global_pruning
            )
            pruner_left.step()

        # --- RIGHT-tail pruning (high importance) ---
        if right_step_ratios[step] > 0:
            right_imp = NegImportance(base_imp)

            pruner_right = tp.pruner.MetaPruner(
                model=pruned_model,
                example_inputs=example_inputs,
                importance=right_imp,
                pruning_ratio=right_step_ratios[step],
                ignored_layers=ignored_layers,
                global_pruning=global_pruning
            )
            pruner_right.step()

        # --- log ---
        with torch.no_grad():
            total_params = sum(p.numel() for p in pruned_model.parameters())
        print(f"Empirical Pruning ratio: {1 - total_params / original_total_params:.4f}")

    return pruned_model