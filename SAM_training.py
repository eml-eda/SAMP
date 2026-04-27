# %%
from utils import get_cifar10_dataloaders, train_sam, evaluate
import torch
import torch.nn as nn
import wandb
from sam import sam
from SFIadvancedmodels.dlModels.CIFAR10.mobilenetv2_cifar10 import MobileNetV2
import torch.optim as optim

starting_lr = 0.1
momentum = 0.9
weight_decay=5e-4
batch_size = 256
epochs = 20

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = MobileNetV2().to(device)

criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
base_optimizer = optim.SGD
SAM_adaptive = True
optimizer = sam.SAM(
        model.parameters(), 
        base_optimizer, 
        adaptive=SAM_adaptive, 
        lr=starting_lr, 
        momentum=momentum, 
        weight_decay=weight_decay
    )

scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer.base_optimizer, T_max=epochs)
loader_train, loader_validation, loader_test = get_cifar10_dataloaders(batch_size=batch_size)


for epoch in range(epochs):
    train_loss = train_sam(model, loader_train, criterion, optimizer, device)
    val_loss, val_acc = evaluate(model, loader_validation, criterion, device)

    current_lr = scheduler.get_last_lr()[0]
    print(f"Epoch {epoch+1}/{epochs} | LR: {current_lr:.4f} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")

    scheduler.step()

test_loss, test_acc = evaluate(model, loader_test, criterion, device)
print(f"Test Loss: {test_loss:.4f}, Test Accuracy: {test_acc:.2f}%")

# torch.save(model, f"./models2/pruned_finetuned_cifar10/MobileNetV2_sam_cifar10.pth")
# %%
