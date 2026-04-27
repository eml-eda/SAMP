# %%
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import copy
from SFIadvancedmodels.dlModels.CIFAR10.mobilenetv2_cifar10 import MobileNetV2
from SFIadvancedmodels.dlModels.CIFAR100.resnet_cifar100 import resnet18
from FI_campaign import get_cifar10_dataloaders, get_cifar100_dataloaders, get_cifar_loaders
import torch_pruning as tp


def compute_hessian_sensitivity_minibatches(model, dataloader, criterion, device="cuda", num_large_batches=1, micro_batch_size=64):
    """
    computes the Empirical Fisher diagonal approximation for weight sensitivity\n
    using micro-batching to prevent CUDA OOM errors on large dataloader batches.\n
    Sensitivity = 0.5 * (grad^2) * (weight^2)
    """
    model.eval()
    model.zero_grad()
    
    # delete cache
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    # dictionary for squared gradients
    grad_sq_acc = {n: torch.zeros_like(p) for n, p in model.named_parameters() if p.requires_grad}
    
    large_batches_processed = 0
    total_micro_batches = 0
    
    for inputs, targets in dataloader:
        if large_batches_processed >= num_large_batches:
            break
            
        inputs, targets = inputs.to(device), targets.to(device)
        batch_size = inputs.size(0)
        
        # process the large batch in smaller micro-batches
        for i in range(0, batch_size, micro_batch_size):
            micro_inputs = inputs[i : i + micro_batch_size]
            micro_targets = targets[i : i + micro_batch_size]
            
            outputs = model(micro_inputs)
            loss = criterion(outputs, micro_targets)
            
            # compt gradients for microbatch
            loss.backward()
            
            # accumulate squared gradients and immediately clear them
            with torch.no_grad():
                for n, p in model.named_parameters():
                    if p.requires_grad and p.grad is not None:
                        grad_sq_acc[n] += (p.grad ** 2)
            
            model.zero_grad()
            total_micro_batches += 1
            
        large_batches_processed += 1

    #  sensitivity =  0.5 * average(grad^2) * weight^2
    sensitivities = {}
    with torch.no_grad():
        for n, p in model.named_parameters():
            if p.requires_grad:
                # average the accumulated squared gradients over all micro-batches
                avg_grad_sq = grad_sq_acc[n] / total_micro_batches
                sensitivities[n] = 0.5 * avg_grad_sq * (p ** 2)
                
    # clean up
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        
    return sensitivities

def compute_hessian_sensitivity(model, dataloader, criterion, device="cuda", num_batches=10):
    """
    computes the Empirical Fisher diagonal approximation for weight sensitivity.\n
    Sensitivity = 0.5 * (grad^2) * (weight^2)
    """
    model.eval()
    model.zero_grad()
    
    # dictionary wheer to accumulate squared gradienst
    grad_sq_acc = {n: torch.zeros_like(p) for n, p in model.named_parameters() if p.requires_grad}
    
    batches_processed = 0
    for inputs, targets in dataloader:
        if batches_processed >= num_batches:
            break
            
        inputs, targets = inputs.to(device), targets.to(device)
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        
        # compute gradients
        loss.backward()
        
        # accumualte squared gradietns
        with torch.no_grad():
            for n, p in model.named_parameters():
                if p.requires_grad and p.grad is not None:
                    grad_sq_acc[n] += (p.grad ** 2)
        
        model.zero_grad()
        batches_processed += 1

    #  sensitivity = 0.5 * average(grad^2) * weight^2
    sensitivities = {}
    with torch.no_grad():
        for n, p in model.named_parameters():
            if p.requires_grad:
                avg_grad_sq = grad_sq_acc[n] / batches_processed
                sensitivities[n] = 0.5 * avg_grad_sq * (p ** 2)
                
    return sensitivities

def extract_flat_sensitivities(sensitivities_dict):
    """flattens the dictionary of tensors into a single 1D numpy array"""
    all_vals = []
    for name, sens_tensor in sensitivities_dict.items():
        if 'weight' in name: # we only care about weights, not biases
            all_vals.append(sens_tensor.cpu().numpy().flatten())
    return np.concatenate(all_vals)

def plot_sensitivity_distributions(sens_unpruned, sens_pruned, title, labels, save_path):
    plt.figure(figsize=(10, 6))
    
    # since sensitivities span many orders of magnitude we use log sacle
    log_sens_unpruned = np.log10(sens_unpruned + 1e-12)
    log_sens_pruned = np.log10(sens_pruned + 1e-12)
    
    sns.kdeplot(log_sens_unpruned, label=labels[0], fill=True, alpha=0.4, color="blue")
    sns.kdeplot(log_sens_pruned, label=labels[1], fill=True, alpha=0.4, color="orange")
    
    plt.title(title)
    plt.xlabel("Sensitivity (log10 scale)")
    plt.ylabel("Density")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.show()

def extract_virtual_masks(model, pruner, device):
    """
    figure out exactly which weights WOULD be pruned by MRFI pruner (interactive=True).
    returns a dictionary of boolean masks (True = Retained, False = Removed).
    """
    # mapping module object -> module name, we ll use it to link back to named_parameters
    module_to_name = {m: n for n, m in model.named_modules()}
    
    # init all masks to true (retrained)
    masks = {}
    for name, p in model.named_parameters():
        masks[name] = torch.ones_like(p, dtype=torch.bool)

    # -------- WHEN USING HESSIAN-BASED IMPORTANCE ---------
    # need to compute gradients for Hessian-based importance before pruning
    loader_train, loader_validation, loader_test = get_cifar10_dataloaders()
    criterion = nn.CrossEntropyLoss()
    inputs, targets = next(iter(loader_train))
    inputs, targets = inputs.to(device), targets.to(device)
    pruned_model.zero_grad()
    outputs = pruned_model(inputs)
    loss = criterion(outputs, targets)
    loss.backward()
    # ------------------------------------------------------
        
    # get rpuning plan without alternng the model
    for group in pruner.step(interactive=True):
        for dep, idxs in group:
            target_layer = dep.target.module
            pruning_fn = dep.handler
            
            if target_layer not in module_to_name:
                continue
                
            layer_name = module_to_name[target_layer]
            weight_name = f"{layer_name}.weight"
            bias_name = f"{layer_name}.bias"
            
            # put to false (removed) the indices targeted by the pruner
            if pruning_fn in [tp.prune_conv_in_channels, tp.prune_linear_in_channels]:
                masks[weight_name][:, idxs] = False
                
            elif pruning_fn in [tp.prune_conv_out_channels, tp.prune_linear_out_channels]:
                masks[weight_name][idxs] = False
                if target_layer.bias is not None:
                    masks[bias_name][idxs] = False
                    
            elif pruning_fn in [tp.prune_batchnorm_out_channels, tp.prune_batchnorm_in_channels]:
                masks[weight_name][idxs] = False
                if target_layer.bias is not None:
                    masks[bias_name][idxs] = False
                    
    return masks

def split_and_plot_sensitivities(sensitivities_dict, masks_dict, title, save_path):
    """
    appleis the mask to the baseline sensitivities and plots the two groups
    """
    retained_vals = []
    removed_vals = []
    
    for name, sens_tensor in sensitivities_dict.items():
        if 'weight' in name and name in masks_dict:
            mask = masks_dict[name]
            
            # get sensitivities where mask is True (retained) and False (removed)
            retained_vals.append(sens_tensor[mask].cpu().numpy().flatten())
            removed_vals.append(sens_tensor[~mask].cpu().numpy().flatten())
            
    retained_flat = np.concatenate(retained_vals)
    removed_flat = np.concatenate(removed_vals)
    
    plt.figure(figsize=(10, 6))
    log_retained = np.log10(retained_flat + 1e-12)
    log_removed = np.log10(removed_flat + 1e-12)
    
    sns.kdeplot(log_removed, label=f"Targeted for removal ({len(removed_flat)})", fill=True, color="blue", alpha=0.4)
    sns.kdeplot(log_retained, label=f"Retained weights ({len(retained_flat)})", fill=True, color="orange", alpha=0.4)
    
    plt.title(title)
    plt.xlabel("Sensitivity (log10 scale)")
    plt.ylabel("Density")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(save_path)
    plt.show()

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 2500

# ------- laod pretrained MobileNetV2 - CIFAR10 -----------------
checkpoint_path = "models/pretrained_baselines_cifar10/MobileNetV2.pt"
model_pretrained = MobileNetV2().to(DEVICE)
checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
state_dict = checkpoint['net']
state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
model_pretrained.load_state_dict(state_dict)
model_1 = copy.deepcopy(model_pretrained).to(DEVICE)
# ----------------------------------------------------------------

# -------- load pretrained ResNet18 - CIFAR100 -----------------
# model_pretrained = resnet18()
# checkpoint_path = "models/pretrained_baselines_cifar100/ResNet18_CIFAR100.pth"
# state_dict = torch.load(checkpoint_path, map_location=DEVICE)
# model_pretrained.load_state_dict(state_dict)
# model_pretrained.to(DEVICE)
# model_1 = copy.deepcopy(model_pretrained).to(DEVICE)
# --------------------------------------------------------------

# ------- compare already pruned another pruning config --------
# checkpoint_path_1 = "models/pruned_finetuned_cifar10/MobileNetV2_L1_chSparsity50_fineTuneEpochs10_optimizerSAMsgd.pth"
# model_1 = torch.load(checkpoint_path_1, map_location=DEVICE, weights_only=False)
# model_1.to(DEVICE)

checkpoint_path_2 = "checkpoints/trained_from_scratch/cifar10/MobileNetV2_AdaSAMsgd_lr01_epochs20_BS256_CosineAnnealing.pth"
model_2 = torch.load(checkpoint_path_2, map_location=DEVICE, weights_only=False)
model_2.to(DEVICE)

# checkpoint_path_2 = "models/pruned_finetuned_cifar10/MobileNetV2_DTH_chSparsity60_rightTail10_fineTuneEpochs10_optimizerSAMsgd.pth"
# model_2 = torch.load(checkpoint_path_2, map_location=DEVICE, weights_only=False)
# model_2.to(DEVICE)
# ------------------------------------------------------------------------------------------


# ----- laod pruned model -------
# checkpoint_path = "models/pruned_finetuned_cifar10/l1_pruned_MobileNetV2_chSparsity50_fineTuneEpochs10.pth"
# checkpoint_path = "models/pruned_finetuned_cifar10/l1_pruned_MobileNetV2_chSparsity50_fineTuneEpochs10_optimizerSAMsgd.pth"
# checkpoint_path = "models/pruned_finetuned_cifar10/doubleTailHessian_pruned_MobileNetV2_chSparsity60_fineTuneEpochs10_optimizerSAMsgd.pth"
# model_pruned = torch.load(checkpoint_path, map_location=DEVICE, weights_only=False)
# -------------------------

criterion = nn.CrossEntropyLoss()

which_cifar = "cifar10"
# which_cifar = "cifar100"

loader_train, loader_val, loader_test = get_cifar_loaders(which_cifar, batch_size=BATCH_SIZE, val_split=0.2, data_dir='./data', seed=42)

# model_1 senseitvity
sens_dict_model1 = compute_hessian_sensitivity_minibatches(model_1, loader_train, criterion, DEVICE)
flat_sens_dict_model1 = extract_flat_sensitivities(sens_dict_model1)



# model_2 sensitivity
sens_dict_model2 = compute_hessian_sensitivity_minibatches(model_2, loader_train, criterion, DEVICE)
flat_sens_dict_model2 = extract_flat_sensitivities(sens_dict_model2)

title = f"Hessian-based Sensitivity distribution: {model_1._get_name()} - {which_cifar.upper()} - Pretrained vs AdaptiveSAM"
labels=["Pretrained", "AdaptiveSAM"]
save_path=f"sensitivity_analysis/sensitivity_{model_pretrained._get_name()}_Pretrained_vs_AdaptiveSAM_{which_cifar.upper()}.png"
plot_sensitivity_distributions(flat_sens_dict_model1, flat_sens_dict_model2, title=title, labels=labels, save_path=save_path)

# %%
from double_hessian_pruning import DoubleTailImportance

pruned_model = copy.deepcopy(model_pretrained).to(DEVICE)
example_inputs = torch.randn(1, 3, 32, 32).to(DEVICE)
# importance = tp.importance.MagnitudeImportance(p=1)

base_imp = tp.importance.HessianImportance(group_reduction="mean")
tail_ratio = 0.05
importance = DoubleTailImportance(base_importance=base_imp, tail_ratio=tail_ratio)

ch_sparsity = 0.50

ignored_layers = []
for m in pruned_model.modules():
    if isinstance(m, nn.Linear) and m.out_features == 10: # ignoring final classifier layer
        ignored_layers.append(m)

pruner = tp.pruner.MagnitudePruner(
    pruned_model,
    example_inputs,
    importance=importance,
    global_pruning=False, 
    ch_sparsity= ch_sparsity,          
    ignored_layers=ignored_layers,
)

masks = extract_virtual_masks(pruned_model, pruner, DEVICE)

save_path = f"sensitivity_analysis/kept_vs_removed_{model_pretrained._get_name()}_Pretrained_vs_DTHchsp50rt05_{model_pretrained._get_name()}_{which_cifar.upper()}.png"
title = f"Hessian-based Sensitivity distribution: Retained vs Removed (DHT pruning - channel sparsity {ch_sparsity*100:.0f}% - right tail {tail_ratio*100:.0f}%) - {model_pretrained._get_name()} - {which_cifar.upper()}"
split_and_plot_sensitivities(sens_dict_model1, masks, title, save_path)


# %%
######################################
############ PER LAYER ###############
######################################

def group_sensitivities_by_block(sensitivities_dict):
    grouped = {}

    for name, tensor in sensitivities_dict.items():
        if 'weight' not in name: # to discard bias
            continue
        print(name)
        parts = name.split('.')[:-1] # layers.0.conv1 -> conv1
        
        # example name: features.3.conv.1.weight
        if parts[0] == "features":
            block_id = f"{parts[0]}.{parts[1]}"   # features.3
        if parts[0] == "layers":
            parts = parts[2:] # layers.0.conv1 -> conv1
            block_id = parts[0] 
        else:
            block_id = parts[0]  # classifier, etc.
        
        if block_id not in grouped:
            grouped[block_id] = []
        
        grouped[block_id].append(tensor.detach().cpu().numpy().flatten())
    
    # concatenate per block
    for k in grouped:
        grouped[k] = np.concatenate(grouped[k])
    
    return grouped

def plot_layerwise_distributions(grouped_sens, title, max_layers=25):
    keys = list(grouped_sens.keys())[:max_layers]
    
    n = len(keys)
    cols = 4
    rows = int(np.ceil(n / cols))
    
    plt.figure(figsize=(16, 4 * rows))
    
    for i, k in enumerate(keys):
        plt.subplot(rows, cols, i + 1)
        
        vals = grouped_sens[k]
        log_vals = np.log10(vals + 1e-12)
        
        sns.kdeplot(log_vals, fill=True)
        plt.title(k)
        plt.grid(alpha=0.3)
    
    plt.suptitle(title)
    plt.tight_layout()
    plt.show()
    
def summarize_layers(grouped_sens):
    summary = {}
    
    for k, vals in grouped_sens.items():
        summary[k] = {
            "mean": np.mean(vals),
            "median": np.median(vals),
            "p90": np.percentile(vals, 90),
            "p99": np.percentile(vals, 99),
            "max": np.max(vals),
        }
    
    return summary

def plot_layer_importance(summary):
    layers = list(summary.keys())
    p99_vals = [summary[k]["p99"] for k in layers]

    plt.figure(figsize=(12, 5))
    plt.bar(layers, p99_vals)
    plt.xticks(rotation=90)
    plt.ylabel("P99 sensitivity")
    plt.title("High-sensitivity concentration per layer")
    plt.tight_layout()
    plt.show()
    
def split_by_layer_type(sens_dict, masks_dict):
    retained = {}
    removed = {}

    for name, sens in sens_dict.items():
        if 'weight' not in name or name not in masks_dict:
            continue
        
        parts = name.split('.')
        
        if parts[0] == "features":
            block_id = f"{parts[0]}.{parts[1]}"   # features.3
        if parts[0] == "layers":
            parts = parts[2:] # layers.0.conv1 -> conv1
            block_id = parts[0] 
        else:
            block_id = parts[0]  # classifier, etc.
        
        mask = masks_dict[name]
        
        if block_id not in retained:
            retained[block_id] = []
            removed[block_id] = []
        
        retained[block_id].append(sens[mask].cpu().numpy().flatten())
        removed[block_id].append(sens[~mask].cpu().numpy().flatten())
    
    for k in retained:
        retained[k] = np.concatenate(retained[k]) if retained[k] else np.array([])
        removed[k] = np.concatenate(removed[k]) if removed[k] else np.array([])
    
    return retained, removed

def split_by_layer(sens_dict, masks_dict):
    retained = {}
    removed = {}

    for name, sens in sens_dict.items():
        if 'weight' not in name or name not in masks_dict:
            continue
        
        parts = name.split('.')[:-1]

        block_id = '.'.join(parts) 
        
        mask = masks_dict[name]
        
        if block_id not in retained:
            retained[block_id] = []
            removed[block_id] = []
        
        retained[block_id].append(sens[mask].cpu().numpy().flatten())
        removed[block_id].append(sens[~mask].cpu().numpy().flatten())
    
    for k in retained:
        retained[k] = np.concatenate(retained[k]) if retained[k] else np.array([])
        removed[k] = np.concatenate(removed[k]) if removed[k] else np.array([])
    
    return retained, removed

def plot_layerwise_retained_vs_removed(retained, removed, layer):
    r = retained[layer]
    d = removed[layer]
    
    plt.figure(figsize=(6,4))
    sns.kdeplot(np.log10(d + 1e-12), label="removed", fill=True, color="blue", alpha=0.4)
    sns.kdeplot(np.log10(r + 1e-12), label="retained", fill=True, color="orange", alpha=0.4)
    plt.title(layer)
    plt.legend()
    plt.show()
    
def build_heatmap(grouped_sens):
    layers = list(grouped_sens.keys())
    
    stats = []
    for k in layers:
        vals = grouped_sens[k]
        stats.append([
            np.mean(vals),
            np.percentile(vals, 90),
            np.percentile(vals, 99)
        ])
    
    stats = np.array(stats)
    
    plt.figure(figsize=(10, 6))
    sns.heatmap(stats, xticklabels=["mean", "p90", "p99"], yticklabels=layers)
    plt.title("Layer-wise sensitivity statistics")
    plt.show()
    
def pruning_quality_per_layer(retained, removed):
    scores = {}
    
    for k in retained:
        if len(retained[k]) == 0 or len(removed[k]) == 0:
            continue
        
        scores[k] = {
            "retained_mean": np.mean(retained[k]),
            "removed_mean": np.mean(removed[k]),
            "ratio": np.mean(retained[k]) / (np.mean(removed[k]) + 1e-12)
        }
    
    return scores
    
grouped_unpruned = group_sensitivities_by_block(sens_dict_model1)
grouped_pruned   = group_sensitivities_by_block(sens_dict_model2)

# plot_layerwise_distributions(grouped_unpruned)
# plot_layerwise_distributions(grouped_pruned)


# summary_unpruned = summarize_layers(grouped_unpruned)
# plot_layer_importance(summary_unpruned)


# build_heatmap(grouped_unpruned)

retained_by_layer, removed_by_layer = split_by_layer_type(
    sens_dict_model1,
    masks
)

for layer in retained_by_layer.keys():
    plot_layerwise_retained_vs_removed(retained_by_layer, removed_by_layer, layer)
    
quality = pruning_quality_per_layer(retained_by_layer, removed_by_layer)


# %%

retained_by_layer, removed_by_layer = split_by_layer(
    sens_dict_model1,
    masks
)

for layer in retained_by_layer.keys():
    plot_layerwise_retained_vs_removed(retained_by_layer, removed_by_layer, layer)
    
quality = pruning_quality_per_layer(retained_by_layer, removed_by_layer)


# %%
# group by channel instead of layer and see if the pruner is targeting the high-sensitivity channels in the right tail of the distribution

def compute_channel_sensitivity(sensitivities_dict, mode="out"):
    """
    aggregates weight-level sensitivities into channel-level sensitivities.

    mode:
        - "out": output channels (most common for pruning)
        - "in": input channels
    """
    channel_sens = {}

    for name, sens in sensitivities_dict.items():
        if 'weight' not in name:
            continue
        
        if sens.ndim == 4:  # conv2d
            if mode == "out":
                # sum over in_channels, kH, kW
                ch_sens = sens.sum(dim=(1, 2, 3))
            elif mode == "in":
                # sum over out_channels, kH, kW
                ch_sens = sens.sum(dim=(0, 2, 3))
            else:
                raise ValueError("mode must be 'out' or 'in'")
        
        elif sens.ndim == 2:  # linear
            if mode == "out":
                ch_sens = sens.sum(dim=1)
            else:
                ch_sens = sens.sum(dim=0)
        
        else:
            continue
        
        channel_sens[name] = ch_sens.detach().cpu().numpy()
    
    return channel_sens

def flatten_channel_sensitivity(channel_sens_dict):
    return np.concatenate(list(channel_sens_dict.values()))

channel_sens_unpruned = compute_channel_sensitivity(sens_dict_model1, mode="out")
channel_sens_pruned   = compute_channel_sensitivity(sens_dict_model2, mode="out")

flat_unpruned_ch = flatten_channel_sensitivity(channel_sens_unpruned)
flat_pruned_ch   = flatten_channel_sensitivity(channel_sens_pruned)

save_path = f"sensitivity_analysis/channel_sens_dist_{model_pretrained._get_name()}_Pretrained_vs_AdaSAM_{which_cifar.upper()}.png"
labels=["Pretrained", "AdaSAM"]
title = f"Hessian-based Channel Sensitivity distribution: {model_1._get_name()} - {which_cifar.upper()} - Pretrained vs AdaSAM"
plot_sensitivity_distributions(flat_unpruned_ch, 
                               flat_pruned_ch,
                               labels=labels,
                               title=title,
                               save_path=save_path)

# %%

# def group_channel_sensitivity_by_block(channel_sens_dict):
#     grouped = {}

#     for name, vals in channel_sens_dict.items():
#         parts = name.split('.')
        
#         if parts[0] == "features":
#             block_id = f"{parts[0]}.{parts[1]}"
#         else:
#             block_id = parts[0]
        
#         if block_id not in grouped:
#             grouped[block_id] = []
        
#         grouped[block_id].append(vals)
    
#     for k in grouped:
#         grouped[k] = np.concatenate(grouped[k])
    
#     return grouped

def group_channel_sensitivity_by_block(channel_sens_dict):
    grouped = {}

    for name, vals in channel_sens_dict.items():
        parts = name.split('.')
        
        if "layers" not in parts:
            block_id = f"{parts[0]}"
        else:
            block_id = parts[2] # layers.0.conv1.weight
        
        if block_id not in grouped:
            grouped[block_id] = []
        
        grouped[block_id].append(vals)
    
    for k in grouped:
        grouped[k] = np.concatenate(grouped[k])
    
    return grouped

grouped_ch_unpruned = group_channel_sensitivity_by_block(channel_sens_unpruned)
grouped_ch_pruned = group_channel_sensitivity_by_block(channel_sens_pruned)

plot_layerwise_distributions(
    grouped_ch_unpruned, 
    max_layers=100, 
    title=f"Channel-wise grouped sensitivity distribution per layer - NOT PRUNED - {model_pretrained._get_name()} {which_cifar.upper()}"
    )

plot_layerwise_distributions(
    grouped_ch_pruned, 
    max_layers=100, 
    title=f"Channel-wise grouped sensitivity distribution per layer - PRUNED - {model_pretrained._get_name()} {which_cifar.upper()}")

# %%
def extract_channel_masks(masks_dict, mode="out"):
    channel_masks = {}

    for name, mask in masks_dict.items():
        if 'weight' not in name:
            continue
        
        if mask.ndim == 4:  # Conv2d
            if mode == "out":
                ch_mask = mask.view(mask.shape[0], -1).any(dim=1)
            else:
                ch_mask = mask.permute(1,0,2,3).contiguous().view(mask.shape[1], -1).any(dim=1)
        
        elif mask.ndim == 2:  # Linear
            if mode == "out":
                ch_mask = mask.any(dim=1)
            else:
                ch_mask = mask.any(dim=0)
        
        else:
            continue
        
        channel_masks[name] = ch_mask.cpu().numpy()
    
    return channel_masks


def split_channel_sensitivity(channel_sens_dict, channel_masks_dict):
    retained = []
    removed = []

    for name, vals in channel_sens_dict.items():
        if name not in channel_masks_dict:
            continue
        
        mask = channel_masks_dict[name]
        
        retained.append(vals[mask])
        removed.append(vals[~mask])
    
    return np.concatenate(retained), np.concatenate(removed)

channel_masks = extract_channel_masks(masks, mode="out")

retained_ch, removed_ch = split_channel_sensitivity(
    channel_sens_unpruned,
    channel_masks
)

sns.kdeplot(np.log10(retained_ch + 1e-12), label="retained", fill=True)
sns.kdeplot(np.log10(removed_ch + 1e-12), label="removed", fill=True)
plt.legend()
plt.show()
# %%
