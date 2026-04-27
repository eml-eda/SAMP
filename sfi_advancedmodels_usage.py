# %%
import copy
import re

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms

import sys
import os

# from SFIadvancedmodels.SETTINGS import DATASET, NETWORK, NETWORK_NAME
from plinio_repo.plinio.methods import PIT
from plinio_repo.plinio.cost import params
import wandb
from torchinfo import summary
import numpy as np
from torch.utils.data import DataLoader, Subset
from pathlib import Path
import subprocess
from SFIadvancedmodels.dlModels.CIFAR100.resnet_cifar100 import resnet18
from SFIadvancedmodels.dlModels.CIFAR10.mobilenetv2_cifar10 import MobileNetV2
import torch_pruning as tp
import base64
import pickle
import textwrap
from sam import sam

# def find_mean_std_cifar10():
#     transform = transforms.ToTensor()
#     train_set = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
#     loader = torch.utils.data.DataLoader(train_set, batch_size=50000, shuffle=False)
#     data = next(iter(loader))[0]  # shape: [50000, 3, 32, 32]
#     mean = data.mean(dim=[0,2,3])
#     std = data.std(dim=[0,2,3])
#     return mean, std

# mean, std = find_mean_std_cifar10()   # (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)

from utils import get_cifar10_dataloaders, get_cifar100_dataloaders, train, evaluate, train_sam



def get_cifar100_dataloaders(batch_size=128, val_split=0.2, data_dir='./data', seed=42):

    # CIFAR-100 normalization vaoues
    mean = (0.5071, 0.4867, 0.4408)
    std = (0.2675, 0.2565, 0.2761)

    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    # load datasets
    base_train_dataset = torchvision.datasets.CIFAR100(
        root=data_dir, train=True, download=True, transform=transform_train
    )

    base_val_dataset = torchvision.datasets.CIFAR100(
        root=data_dir, train=True, download=True, transform=transform_test
    )

    test_dataset = torchvision.datasets.CIFAR100(
        root=data_dir, train=False, download=True, transform=transform_test
    )

    # train / val split
    num_train = len(base_train_dataset)
    indices = list(range(num_train))
    split = int(np.floor(val_split * num_train))

    np.random.seed(seed)
    np.random.shuffle(indices)

    train_idx, val_idx = indices[split:], indices[:split]

    train_dataset = Subset(base_train_dataset, train_idx)
    val_dataset = Subset(base_val_dataset, val_idx)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        pin_memory=True
    )

    return train_loader, val_loader, test_loader

def train(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0

    for inputs, labels in loader:
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

    train_loss = running_loss / len(loader)
    return train_loss

def train_sam(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0

    for inputs, labels in loader:
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        # first forward-backward step
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.first_step(zero_grad=True)

        # second forward-backward step
        outputs = model(inputs)
        loss_second = criterion(outputs, labels)
        loss_second.backward()
        optimizer.second_step(zero_grad=True)

        running_loss += loss.item()

    train_loss = running_loss / len(loader)
    return train_loss

def evaluate(model, loader, criterion, device):
    model.eval()
    correct = 0
    total = 0
    running_loss = 0.0

    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            outputs = model(inputs)

            loss = criterion(outputs, labels)
            running_loss += loss.item()

            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    val_loss = running_loss / len(loader)
    val_acc = 100.0 * correct / total

    return val_loss, val_acc

ROOT = Path(__file__).resolve().parent
SFI_DIR = ROOT / "SFIadvancedmodels"

# def run_sfi_with_overrides(overrides: dict):
#     # Build small Python driver executed in a fresh process
#     assigns = "\n".join([f"SETTINGS.{k} = {repr(v)}" for k, v in overrides.items()])

#     driver = f"""
# import sys
# sys.path.insert(0, r"{SFI_DIR}")
# import SETTINGS
# {assigns}
# import main
# main.main()
# """

#     subprocess.run(
#         [sys.executable, "-c", driver],
#         cwd=str(SFI_DIR),   # important: main.py uses local-style imports
#         check=True
#     )

def run_sfi_with_overrides(overrides: dict):
    payload = base64.b64encode(pickle.dumps(overrides)).decode("ascii")

    driver = textwrap.dedent(f"""
        import sys, base64, pickle
        sys.path.insert(0, r"{SFI_DIR}")
        import SETTINGS

        overrides = pickle.loads(base64.b64decode("{payload}"))
        for k, v in overrides.items():
            setattr(SETTINGS, k, v)

        import main
        main.main()
    """)

    result = subprocess.run(
        [sys.executable, "-c", driver],
        cwd=str(ROOT),
        text=True,
        capture_output=True
    )

    if result.returncode != 0:
        print("---- SFI STDOUT ----")
        print(result.stdout)
        print("---- SFI STDERR ----")
        print(result.stderr)
        raise RuntimeError(f"SFI subprocess failed with code {result.returncode}")

def parse_fault_statistics(stats_path: Path):
    txt = stats_path.read_text(encoding="utf-8")

    def grab(pattern):
        m = re.search(pattern, txt)
        return float(m.group(1)) if m else None

    return {
        "sfi/masked_pct": grab(r"% masked faults:\s*([0-9.]+)"),
        "sfi/non_critical_pct": grab(r"% not critical:\s*([0-9.]+)"),
        "sfi/sdc1_pct": grab(r"% SDC-1:\s*([0-9.]+)"), 
        "sfi/top1_faulty_accuracy_pct": grab(r"TOP-1 faulty accuracy:\s*([0-9.]+)"),
    }

# %%
####### Baseline evaluation of the pretrained ResNet20 on CIFAR-10 #######
##########################################################################

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ----- ResNet20 (.TH file extension) ----------
# checkpoint_path = "./pretrained_baselines_cifar10/ResNet20.th"
# model = resnet20().to(device)
# checkpoint = torch.load(checkpoint_path, map_location=device)
# actual_weights = {k.replace('module.', ''): v for k, v in checkpoint["state_dict"].items()}
# model.load_state_dict(actual_weights)
# model.to(device)
# ----------------------------------------------

# ------ MobileNetV2 (.PT file extension) --------
checkpoint_path = "./models/pretrained_baselines_cifar10/MobileNetV2.pt"
model = MobileNetV2().to(device)
checkpoint = torch.load(checkpoint_path, map_location=device)
state_dict = checkpoint['net']
state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
model.load_state_dict(state_dict)
model.to(device)
# ----------------------------------------------

# ------ ResNet18 (.pth file extension) --------
# model = resnet18()
# checkpoint_path = "models/pretrained_baselines_cifar100/ResNet18_CIFAR100.pth"
# state_dict = torch.load(checkpoint_path, map_location=device)
# model.load_state_dict(state_dict)
# model.to(device)
# ----------------------------------------------

loader_train, loader_validation, loader_test = get_cifar10_dataloaders()
criterion = nn.CrossEntropyLoss()

baseline_loss, baseline_acc = evaluate(model, loader_test, criterion, device)
print(f"Baseline Accuracy: {baseline_acc:.2f}% | Parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")
print(summary(model, (1,) + (3, 32, 32), depth=5))

# wandb_config = {
#     "model": model._get_name(),
#     "dataset": "CIFAR-10",
#     "pretrained": True,
#     "checkpoint_path": checkpoint_path,
#     "params": sum(p.numel() for p in model.parameters() if p.requires_grad)    
# }
# wandb.init(
#     entity="NAS4Reliability_team",
#     project=f"cifar10_{model._get_name()}_pruning_and_faults",
#     name=f"baseline_{model._get_name()}_pretrained",
#     config=wandb_config
# )
# wandb.log({
#     "final_test_acc": baseline_acc,
#     "final_test_loss": baseline_loss,
# })

# wandb.finish()

# Run the ./SFIadvancedmodels/main.py file 

# %%
###################### L1 pruning - no faults  ########################
#######################################################################

import torch_pruning as tp

example_inputs = torch.randn(1, 3, 32, 32).to(device)
global_pruning=False, 


importance = tp.importance.MagnitudeImportance(p=1)
ch_sparsity = 0.5

pruned_model = copy.deepcopy(model).to(device)
ignored_layers = []
for m in pruned_model.modules():
    if isinstance(m, nn.Linear) and m.out_features == 10:
        ignored_layers.append(m)

# L1 pruner
pruner = tp.pruner.MagnitudePruner(
    pruned_model,
    example_inputs,
    importance=importance,
    global_pruning=global_pruning, 
    ch_sparsity= ch_sparsity,          
    ignored_layers=ignored_layers,
)

base_macs, base_nparams = tp.utils.count_ops_and_params(model, example_inputs)
print(f"Before Pruning: {base_nparams / 1e6:.3f} M Parameters")

pruner.step()

pruned_macs, pruned_nparams = tp.utils.count_ops_and_params(pruned_model, example_inputs)
print(f"After Pruning: {pruned_nparams / 1e6:.3f} M Parameters")

pruned_loss, pruned_acc = evaluate(pruned_model, loader_test, criterion, device)
print(f"Pruned Accuracy: {pruned_acc:.2f}% | Parameters retained %: {sum(p.numel() for p in pruned_model.parameters() if p.requires_grad)/base_nparams * 100:.2f}%")

# print(summary(pruned_model, (1,) + (3, 32, 32), depth=5))

criterion = nn.CrossEntropyLoss()
starting_lr = 0.005
momentum = 0.9
weight_decay= 5e-4

# --- standard optimizer ---
# optimizer = optim.SGD(pruned_model.parameters(), lr=starting_lr, momentum=0.9, weight_decay=5e-4)

# --- SAM optimizer ---
base_optimizer = optim.SGD
optimizer = sam.SAM(pruned_model.parameters(), base_optimizer, lr=starting_lr, momentum=momentum, weight_decay=weight_decay)

# train the pruned model for a few epochs to recover accuracy
finetune_epochs = 10
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=finetune_epochs)

finetune_config = {
    "finetune_epochs": finetune_epochs,
    "momentum": momentum,
    "weight_decay": weight_decay,
    "scheduler": "CosineAnnealingLR",
    "optimizer": "SAMsgd",
    "starting_lr": starting_lr
}

wandb_config = {
    "model": model._get_name(),
    "dataset": "CIFAR-10",
    "pruned": True,
    "pruning_method": "L1",
    "global_pruning": global_pruning,
    "channel_sparsity": ch_sparsity,
    "base_parameters": base_nparams,
    "pruned_parameters": pruned_nparams,
    "finetune_config": finetune_config
}

wandb.init(
    entity="NAS4Reliability_team",
    project=f"cifar10_{model._get_name()}_pruning_and_faults",
    name=f"{model._get_name()}_pruneL1_chSparsity{ch_sparsity*100:.0f}_fineTuneEpochs{finetune_epochs}",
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
print(f"Final Pruned Test Accuracy: {pruned_acc:.2f}%")

torch.save(pruned_model, f"./models/pruned_finetuned_cifar10/l1_pruned_{model._get_name()}_chSparsity{ch_sparsity*100:.0f}_fineTuneEpochs{finetune_epochs}_optimizer{finetune_config['optimizer']}.pth")

wandb.log({
    "final_test_acc": pruned_acc,
    "final_test_loss": pruned_loss,
})

wandb.finish()



# %%
########### Fault Resilience Analysis  ###########
##################################################

# 0:MobileNetV2 pretrained, 1: MobileNetV2 pruned
what_model = 0 

tasks_overrides = {
    "IMAGE_CLASSIFICATION": True,
    "IMAGE_SEGMENTATION": False,
    "FAULT_LIST_GENERATION": False,
    "FAULTS_INJECTION": True,
    "FI_ANALYSIS" : True,
    "FI_ANALYSIS_SUMMARY" : True,
    "DATASET_NAME" : 'CIFAR10',
    "NETWORK_NAME" : 'MobileNetV2',
    "ONLY_CLEAN_INFERENCE" : False
}

save_overrides = {
    "SAVE_CLEAN_OFM" : False,
    "SAVE_FAULTY_OFM" : False,
    "SAVE_FAULTY_OUTPUT" : True,
    "INPUT_FMAPS_TO_SAVE" : None,
}

faults_list_overrides = {
    "SEED": 42,
    "error_margin": 0.01,
    "probability": 0.5,
    "confidence_constant": 2.58,
    "bit": 32,
    "modules_to_fault": (torch.nn.Conv2d, torch.nn.Linear),
    "FAULT_LIST_PATH": f'output/fault_list/{tasks_overrides["DATASET_NAME"]}/{tasks_overrides["NETWORK_NAME"]}',
    "FAULT_LIST_NAME": f'{tasks_overrides["NETWORK_NAME"]}_42_fault_list.csv'
}

injection_overrides = {
    "FAULTS_TO_INJECT": 1000,
    "USE_CUDA_0": True,
    "USE_CUDA_1": False,
    "BATCH_SIZE": 1000,
    "FAULT_MODEL": "stuck-at_params",
    "DATASET" : tasks_overrides["DATASET_NAME"],
    "NETWORK" : tasks_overrides["NETWORK_NAME"],
    "THRESHOLD" : 0.0,
    "RAM_LIMIT": False,
    "BATCH_START": 0,
    "BATCH_END": 1
}

models_paths = [
    'models/pretrained_baselines_cifar10/MobileNetV2.pt',                                        # 0
    'models/pruned_finetuned_cifar10/l1_pruned_MobileNetV2_chSparsity50_fineTuneEpochs10.pth'    # 1
]

path_overrides = {
    # clean
    "CLEAN_FM_FOLDER" : f'output/clean_feature_maps/{tasks_overrides["DATASET_NAME"]}/{tasks_overrides["NETWORK_NAME"]}/batch_{injection_overrides["BATCH_SIZE"]}',
    "CLEAN_OUTPUT_FOLDER" : f'output/clean_output/{tasks_overrides["DATASET_NAME"]}/{tasks_overrides["NETWORK_NAME"]}/batch_{injection_overrides["BATCH_SIZE"]}',
    "CLEAN_OUTPUT_FOLDER_SEGMENTATION" : f'output/clean_output/{tasks_overrides["DATASET_NAME"]}/{tasks_overrides["NETWORK_NAME"]}',

    # faulty
    "FAULTY_FM_FOLDER" : f'output/faulty_feature_maps/{tasks_overrides["DATASET_NAME"]}/{tasks_overrides["NETWORK_NAME"]}/batch_{injection_overrides["BATCH_SIZE"]}/{injection_overrides["FAULT_MODEL"]}',
    "FAULTY_OUTPUT_FOLDER" : f'output/faulty_output/{tasks_overrides["DATASET_NAME"]}/{tasks_overrides["NETWORK_NAME"]}/batch_{injection_overrides["BATCH_SIZE"]}',

    "MODULE_CLASSES" : (torch.nn.Conv2d),
    "MODULE_CLASSES_FAULT_LIST" : (torch.nn.Conv2d),

    "DATASET_PATH" : f'Datasets/',
    "MODELS_PATH" : f'dlModels/',

    # ----------- MobileNetV2 ------------ 
    # pretrained on CIFAR10
    # MobileNetV2_PATH = 'models/pretrained_baselines_cifar10/MobileNetV2.pt',

    # Pruned and finetuned | CIFAR10 | 0.5 sparsity | 10 epochs | L1 importance
    # "MobileNetV2_PATH" : 'models/pruned_finetuned_cifar10/l1_pruned_MobileNetV2_chSparsity50_fineTuneEpochs10.pth',
    # ------------------------------------
    "MODEL_PATH": models_paths[what_model],

    "FI_ANALYSIS_PATH" : f'results/{tasks_overrides["DATASET_NAME"]}/{tasks_overrides["NETWORK_NAME"]}/batch_{injection_overrides["BATCH_SIZE"]}/',
    "FI_SUM_ANALYSIS_PATH" : f'./results_summary/{tasks_overrides["DATASET_NAME"]}/{tasks_overrides["NETWORK_NAME"]}/batch_{injection_overrides["BATCH_SIZE"]}/{tasks_overrides["NETWORK_NAME"]}_summary.csv'
}

overrides = {
    **tasks_overrides,
    **save_overrides,
    **faults_list_overrides,
    **injection_overrides,
    **path_overrides
}

run_sfi_with_overrides(overrides)


stats_path = (
    ROOT
    / "results"
    / overrides["DATASET"]
    / overrides["NETWORK"]
    / f"batch_{overrides['BATCH_SIZE']}"
    / "fault_statistics.txt"
)



wandb.init(
    entity="NAS4Reliability_team",
    project=f"cifar10_{tasks_overrides['NETWORK_NAME']}_pruning_and_faults",
    name=f"SFI_{tasks_overrides['NETWORK_NAME']}_{tasks_overrides['DATASET_NAME']}_bs{injection_overrides['BATCH_SIZE']}_faults{injection_overrides['FAULTS_TO_INJECT']}",
    config={"sfi_overrides": overrides}
)

if stats_path.exists():
    metrics = parse_fault_statistics(stats_path)
    wandb.log({k: v for k, v in metrics.items() if v is not None})
else:
    print(f"[WARN] Missing stats file: {stats_path}")

wandb.finish()


# %%
