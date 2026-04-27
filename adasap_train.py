# %%
import torch
import torch.nn as nn
import torch_pruning as tp
from SFIadvancedmodels.dlModels.CIFAR10.mobilenetv2_cifar10 import MobileNetV2
from utils import get_cifar10_dataloaders, evaluate
from adasap import AdaSAP
from tqdm import tqdm


# device, loadersa , model, loss ,optimizer
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
loader_train, loader_validation, loader_test = get_cifar10_dataloaders()

checkpoint_path = "./checkpoints/pretrained_baselines_cifar10/MobileNetV2.pt"
model = MobileNetV2().to(device)
checkpoint = torch.load(checkpoint_path, map_location=device)
state_dict = checkpoint['net']
state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
model.load_state_dict(state_dict)
model.to(device)


criterion = nn.CrossEntropyLoss()
base_optimizer = torch.optim.SGD
optimizer = AdaSAP(model.parameters(), base_optimizer, lr=0.1, momentum=0.9, weight_decay=1e-4)

# pruner
imp = tp.importance.MagnitudeImportance(p=2)
ignored_layers = []
for m in model.modules():
    if isinstance(m, nn.Linear) and m.out_features == 10:
        ignored_layers.append(m) # Ignore final classifier head

example_inputs = torch.randn(1, 3, 32, 32).to(device)
pruner = tp.pruner.MagnitudePruner(
    model,
    example_inputs= example_inputs,
    importance=imp,
    iterative_steps=30, # how many pruning steps total
    pruning_ratio=0.5,
    ignored_layers=ignored_layers,
)

# train
warmup_epochs = 1
pruning_epochs = 1
finetune_epochs = 1
prune_frequency = 100

total_epochs = warmup_epochs + pruning_epochs + finetune_epochs

base_macs, base_nparams = tp.utils.count_ops_and_params(model, example_inputs)
print(f"Before Pruning: {base_nparams / 1e6:.3f} M Parameters")

for epoch in range(total_epochs):
    print(f"Epoch: {epoch}")
    
    if epoch < warmup_epochs:
        optimizer.set_phase('warmup')
    elif epoch < warmup_epochs + pruning_epochs:
        optimizer.set_phase('pruning')
    else:
        optimizer.set_phase('finetune')

    pbar = tqdm(enumerate(loader_train), total=len(loader_train), desc=f"Epoch {epoch} [{optimizer.phase}]")
    
    model.train()
    for batch_idx, (inputs, targets) in pbar:
        inputs, targets = inputs.to(device), targets.to(device)

        # --- AdaSAP forward-backward step ---
        # first step
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.first_step(zero_grad=True)

        # secodn step
        outputs_adv = model(inputs)
        criterion(outputs_adv, targets).backward()
        optimizer.second_step(zero_grad=True)

        # --- pruning Step ---
        if optimizer.phase == 'pruning' and batch_idx % prune_frequency == 0:
            print("--- Pruning Phase ---")
            # score all neurons and prune
            
            pruner.step()
            
            pruned_macs, pruned_nparams = tp.utils.count_ops_and_params(model, example_inputs)
            print(f"After Pruning: {pruned_nparams / base_nparams * 100:.2f}% M Parameters")
            
            # re-initialize optimizer state because parameter shapes have changed
            # AdaSAP preserves momentum/states wheer possible, but changing shapes requires a reset of the optimizer tracking
            
            optimizer = AdaSAP(
                model.parameters(), 
                base_optimizer, 
                lr=optimizer.param_groups[0]['lr'], 
                momentum=0.9, 
                weight_decay=1e-4
            )
            optimizer.set_phase('pruning')
            
    val_loss, val_acc = evaluate(model, loader_validation, criterion, device)
    print(f"Val Loss: {val_loss} | Val Accuracy: {val_acc}")
# %%
