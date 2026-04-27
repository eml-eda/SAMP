# %% IMPORTS
import torch
from SFIadvancedmodels.dlModels.CIFAR10.mobilenetv2_cifar10 import MobileNetV2
from SFIadvancedmodels.dlModels.CIFAR100.resnet_cifar100 import resnet18
import torch_pruning as tp
import copy
import torch
import torch.nn as nn
import wandb
from utils import get_cifar_loaders, train_sam, evaluate
import torch.optim as optim
from sam import sam
from double_hessian_pruning import DoubleTailImportance
from hessian_pruning import iterative_hessian_pruning


def prune_and_finetune(
    model, # the weighs
    model_name, # how you want the model to be called in wandb and saved checkpoints
    which_cifar,
    device,
    pruning_strategy,
    pruning_ratio,
    global_pruning,
    isomorphic_pruning,
    starting_lr,
    momentum,
    weight_decay,
    finetune_epochs,
    label_smoothing,
    criterion,
    base_optimizer,
    SAM_adaptive,
    pruning_steps,
    right_tail_pruning_ratio = None,
):
    ########################
    ####### PRUNING ######## 
    ########################

    pruned_model = copy.deepcopy(model).to(device)

    # which layer to not prune ( final linear layer)
    ignored_layers = []
    if which_cifar == "cifar10":
        for m in pruned_model.modules():
            if isinstance(m, nn.Linear) and m.out_features == 10:
                ignored_layers.append(m)
    elif which_cifar == "cifar100":
        for m in pruned_model.modules():
            if isinstance(m, nn.Linear) and m.out_features == 100:
                ignored_layers.append(m)


    loader_train, loader_validation, loader_test = get_cifar_loaders(which_cifar=which_cifar)

    right_tail_ratio_str = ""
    if right_tail_pruning_ratio is not None and right_tail_pruning_ratio > 0:
        right_tail_ratio_str = f"rt{int(right_tail_pruning_ratio*100)}"
    global_str = "_global" if global_pruning else ""
    iso_str = "_isomorphic" if isomorphic_pruning else ""
    if not global_pruning and not isomorphic_pruning:
        layerwise_str = "_layerwise"
    else:
        layerwise_str = ""
    
    example_inputs = torch.randn(1, 3, 32, 32).to(device)
    base_macs, base_nparams = tp.utils.count_ops_and_params(pruned_model, example_inputs)
    print(f"Before Pruning: {base_nparams / 1e6:.3f} M Parameters")


    if pruning_strategy == "H":
        pruned_model = iterative_hessian_pruning(
            model=pruned_model,
            loader_train=loader_train,
            example_inputs=example_inputs,
            device=device,
            pruning_ratio=pruning_ratio,
            right_tail_ratio=right_tail_pruning_ratio,
            pruning_steps=pruning_steps,
            ignored_layers=ignored_layers,
            global_pruning=global_pruning,
        )
        
    else: 
        if pruning_strategy == "L1":
            imp = tp.importance.MagnitudeImportance(p=1)
        elif pruning_strategy == "L2":
            imp = tp.importance.MagnitudeImportance(p=2)

        pruned_model.eval()

        pruner = tp.pruner.MetaPruner(
            model=pruned_model,
            example_inputs=example_inputs,
            importance=imp,
            pruning_ratio=pruning_ratio,
            ignored_layers=ignored_layers,
            global_pruning=global_pruning
        )

        pruner.step()

    pruned_macs, pruned_nparams = tp.utils.count_ops_and_params(pruned_model, example_inputs)
    print(f"After Pruning: {pruned_nparams / 1e6:.3f} M Parameters")

    pruned_loss, pruned_acc = evaluate(pruned_model, loader_test, criterion, device)
    print(f"Pruned Accuracy: {pruned_acc:.2f}% | Parameters retained %: {sum(p.numel() for p in pruned_model.parameters() if p.requires_grad)/base_nparams * 100:.2f}%")


    ########################
    ####### TRAINING #######
    ########################

    # (Adapive)SAM optimizer 
    optimizer = sam.SAM(
        pruned_model.parameters(), 
        base_optimizer=base_optimizer, 
        lr=starting_lr, 
        momentum=momentum, 
        weight_decay=weight_decay,
        adaptive=SAM_adaptive
    )

    # train the pruned model for a few epochs to recover accuracy
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=finetune_epochs)

    if SAM_adaptive:
        optimizer_string = f"AdaSAM{base_optimizer.__name__.lower()}"
    else:
        optimizer_string = f"SAM{base_optimizer.__name__.lower()}"


    finetune_config = {
        "finetune_epochs": finetune_epochs,
        "momentum": momentum,
        "weight_decay": weight_decay,
        "scheduler": "CosineAnnealingLR",
        "optimizer": optimizer_string,
        "starting_lr": starting_lr,
        "criterion": criterion._get_name(),
        "label_smoothing": label_smoothing
    }

    wandb_config = {
        "model": model_name,
        "dataset": which_cifar,
        "pruned": True,
        "pruning_method": pruning_strategy,
        "global_pruning": global_pruning,
        "isomorphic_pruning": isomorphic_pruning,
        "channel_sparsity": pruning_ratio,
        "base_parameters": base_nparams,
        "pruned_parameters": pruned_nparams,
        "finetune_config": finetune_config,
    }
    total_pruning_ratio = pruning_ratio + right_tail_pruning_ratio if right_tail_pruning_ratio is not None else pruning_ratio
    name = f"{model_name}_{pruning_strategy}_pruningRatio{total_pruning_ratio*100:.0f}{right_tail_ratio_str}{layerwise_str}{global_str}{iso_str}_FTEpochs{finetune_epochs}_{finetune_config['optimizer']}"

    wandb.init(
        entity="NAS4Reliability_team",
        project=f"{model_name}_{which_cifar}_pruning_and_finetuning",
        name=name,
        config=wandb_config
    )

    for epoch in range(finetune_epochs):
        train_loss = train_sam(pruned_model, loader_train, criterion, optimizer, device)
        val_loss, val_acc = evaluate(pruned_model, loader_validation, criterion, device)

        current_lr = scheduler.get_last_lr()[0]

        wandb.log({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "learning_rate": current_lr
        })

        scheduler.step()
        print(f"Epoch {epoch+1}/{finetune_epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")

    pruned_loss, pruned_acc = evaluate(pruned_model, loader_test, criterion, device)
    print(f"Final Pruned Test Accuracy: {pruned_acc:.2f}% | Test Loss: {pruned_loss:.4f}")

    # original_loss, original_acc = evaluate(model, loader_test, criterion, device)
    # print(f"Original Test Accuracy: {original_acc:.2f}% | Test Loss: {original_loss:.4f}")

    torch.save(pruned_model, f"./checkpoints/pruned_finetuned_{which_cifar}/{name}.pth")

    wandb.log({
        "final_test_acc": pruned_acc,
        "final_test_loss": pruned_loss,
    })

    wandb.finish()


# %% 

"""
 Models: 
    - MobileNetV2 pretrained on CIFAR-10
    - ResNet18 pretrained on CIFAR-100
 Pruning: L1, L2, Hessian based pruning (with and without right tail pruning)
 Finetuning: SAM with SGD base optimizer, 10 epochs, cosine annealing lr scheduler, momentum 0.9, weight decay 5e-4, label smoothing 0
"""

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ------ MobileNetV2 (.PT file extension) --------
# checkpoint_path = "./models/pretrained_baselines_cifar10/MobileNetV2.pt"
# model = MobileNetV2().to(device)
# checkpoint = torch.load(checkpoint_path, map_location=device)
# state_dict = checkpoint['net']
# state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
# model.load_state_dict(state_dict)
# model.to(device)

# model_name = "MobileNetV2"
# which_cifar = 'cifar10'
# ----------------------------------------------

# ------ ResNet18 (.pth file extension) --------
model = resnet18()
checkpoint_path = "checkpoints/pretrained_baselines_cifar100/ResNet18_CIFAR100.pth"
state_dict = torch.load(checkpoint_path, map_location=device)
model.load_state_dict(state_dict)
model.to(device)

model_name = "ResNet18"
which_cifar = 'cifar100'
# ----------------------------------------------


# ------ MobileNetV2 trained from scratch (.pth file extension) --------
# checkpoint_path = "checkpoints/trained_from_scratch/cifar10/MobileNetV2_AdaSAMsgd_lr01_epochs20_BS256_CosineAnnealing.pth"
# model = torch.load(checkpoint_path, map_location=device, weights_only=False)
# model.to(device)

# model_name = "MobileNetV2_SAMtrained"
# which_cifar = 'cifar10'
# ----------------------------------------------



# L1 / L2 / STH / DTH Prunign and Finetuning Experiments
pruning_strategies = ["H"] # ["L1", "L2", "H"]
pruning_ratios = [0.5]
global_pruning = True
isomorphic_pruning = True
starting_lr = 0.005
momentum = 0.9
weight_decay=5e-4
finetune_epochs = 10
label_smoothings = [0]
base_optimizer = optim.SGD
SAM_adaptive = True
right_tail_pruning_ratios = [0.005, 0.01, 0.02] # only used for DTH
pruning_steps = 1 # only used for H

for pruning_strategy in pruning_strategies:
    for pruning_ratio in pruning_ratios:
        for label_smoothing in label_smoothings:
            criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
            if pruning_strategy != "H":
                prune_and_finetune(
                    model,
                    model_name,
                    which_cifar,
                    device,
                    pruning_strategy,
                    pruning_ratio,
                    global_pruning,
                    isomorphic_pruning,
                    starting_lr,
                    momentum,
                    weight_decay,
                    finetune_epochs,
                    label_smoothing,
                    criterion,
                    base_optimizer,
                    SAM_adaptive,
                    pruning_steps=pruning_steps
                )
            else: 
                for right_tail_pruning_ratio in right_tail_pruning_ratios:
                    prune_and_finetune(
                        model,
                        model_name,
                        which_cifar,
                        device,
                        pruning_strategy,
                        pruning_ratio,
                        global_pruning =            True,
                        isomorphic_pruning =        False,
                        right_tail_pruning_ratio =  right_tail_pruning_ratio,
                        starting_lr =               starting_lr,
                        momentum =                  momentum,
                        weight_decay =              weight_decay,
                        finetune_epochs =           finetune_epochs,
                        label_smoothing =           label_smoothing,
                        criterion =                 criterion,
                        base_optimizer =            base_optimizer,
                        SAM_adaptive =              SAM_adaptive,
                        pruning_steps=pruning_steps
                    )


# %%