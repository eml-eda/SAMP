import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset
import numpy as np
import torch
import sam
from sam.example.utility.bypass_bn import enable_running_stats, disable_running_stats

def get_cifar10_dataloaders(batch_size=128, val_split=0.2, data_dir='./data', seed=42):

    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2023, 0.1994, 0.2010) # the model is pretrained with these values
    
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

    # load the training data twice: once with train transforms, once with test transforms
    base_train_dataset = torchvision.datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=transform_train
    )
    base_val_dataset = torchvision.datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=transform_test
    )
    test_dataset = torchvision.datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=transform_test
    )

    # train / validation splits
    num_train = len(base_train_dataset)
    indices = list(range(num_train))
    split = int(np.floor(val_split * num_train))

    # shuffle indices for a random split
    np.random.seed(seed)
    np.random.shuffle(indices)

    train_idx, val_idx = indices[split:], indices[:split]

    # map the indices back to the correctly transformed datasets
    train_dataset = Subset(base_train_dataset, train_idx)
    val_dataset = Subset(base_val_dataset, val_idx)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,  pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, pin_memory=True
    )

    return train_loader, val_loader, test_loader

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

def get_cifar_loaders(which_cifar, batch_size = 128, val_split = 0.2, data_dir = './data', seed = 42):
    """returns cifar loaders (train, val, test)

    Args:
        which_cifar (str): either 'cifar10' or 'cifar100'
        batch_size (int): batch size, int
        val_split (float): fraction of train data to use as validation data (default 0.2)
        data_dir (str): wehre to download the dataset (default .data/)
        seed (int): default 42

    Returns:
        tuple[DataLoader, DataLoader, DataLoader]: the three dataloaders for the desired dataset
    """
    if which_cifar == "cifar10":
        return get_cifar10_dataloaders(batch_size, val_split, data_dir, seed)
    elif which_cifar == "cifar100":
        return get_cifar100_dataloaders(batch_size, val_split, data_dir, seed)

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
        enable_running_stats(model)
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.first_step(zero_grad=True)

        # second forward-backward step
        disable_running_stats(model)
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


import torch

class SAM_Linf(torch.optim.Optimizer):
    def __init__(self, params, base_optimizer, rho=0.01, adaptive=False, **kwargs):
        # may need a smaller rho for L_inf than what we use for L_2 sam
        assert rho >= 0.0, f"Invalid rho, should be non-negative: {rho}"

        defaults = dict(rho=rho, adaptive=adaptive, **kwargs)
        super(SAM_Linf, self).__init__(params, defaults)

        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups
        self.defaults.update(self.base_optimizer.defaults)

    @torch.no_grad()
    def first_step(self, zero_grad=False):
        # no longer need grad_norm
        for group in self.param_groups:
            rho = group["rho"]
            
            for p in group["params"]:
                if p.grad is None: continue
                self.state[p]["old_p"] = p.data.clone()
                
                # --- L_infinity pertubariton calc ---
                if group["adaptive"]:
                    # adaptive L_inf: limit the jump to a percentage of the weight's magnitude
                    # epsilon = rho * |w| * sign(grad)
                    e_w = rho * torch.abs(p) * torch.sign(p.grad)
                else:
                    # standard L_inf: limit the jump to a fixed absolute value
                    # epsilon = rho * sign(grad)
                    e_w = rho * torch.sign(p.grad)
                
                p.add_(e_w)  # climb to the local maximum w + e(w)

        if zero_grad: self.zero_grad()

    @torch.no_grad()
    def second_step(self, zero_grad=False):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None: continue
                p.data = self.state[p]["old_p"]  # get back to w from w+ e(w)

        self.base_optimizer.step()  # actual "sharpness-aware" update

        if zero_grad: self.zero_grad()

    @torch.no_grad()
    def step(self, closure=None):
        assert closure is not None, "Sharpness Aware Minimization requires closure, but it was not provided"
        closure = torch.enable_grad()(closure)  

        self.first_step(zero_grad=True)
        closure()
        self.second_step()

    # _grad_norm() function completly removed since it's now used anymore

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        self.base_optimizer.param_groups = self.param_groups