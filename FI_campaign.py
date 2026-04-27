# %%
import pprint
from pprint import pprint

import wandb
import numpy as np
import torch
from tqdm import tqdm
from mrfi import MRFI
from torch.utils.data import DataLoader, Subset
from mrfi import MRFI, EasyConfig
from SFIadvancedmodels.dlModels.CIFAR10.mobilenetv2_cifar10 import MobileNetV2
from SFIadvancedmodels.dlModels.CIFAR100.resnet_cifar100 import resnet18
import torchvision
import torchvision.transforms as transforms
import random
import os
import copy
from utils import get_cifar10_dataloaders, get_cifar100_dataloaders, get_cifar_loaders

def build_global_catalog(weight_cfgs):
    # weight_copy must already exist (warm-up pass done)
    # returns cumulative index map over all candidate weights
    layer_starts = []
    total = 0
    for wcfg in weight_cfgs:
        n = int(wcfg.weight_copy.numel())
        layer_starts.append((total, total + n))  # [start, end)
        total += n
    return layer_starts, total

def global_ids_to_layer_positions(global_ids, layer_starts):
    # map flat global ids to per-layer local flat indices
    per_layer = {}
    starts = np.array([s for s, _ in layer_starts], dtype=np.int64)
    for gid in global_ids:
        layer_idx = int(np.searchsorted(starts, gid, side="right") - 1)
        start, end = layer_starts[layer_idx]
        local_idx = int(gid - start)
        if not (0 <= local_idx < (end - start)):
            raise RuntimeError("Index mapping error")
        per_layer.setdefault(layer_idx, []).append(local_idx)
    return per_layer

def apply_global_fault_positions(selector_cfgs, per_layer_positions, bits_to_exclude=[]):
    allowed_bits = [b for b in range(32) if b not in bits_to_exclude]

    # reset all layers to no fault
    for scfg in selector_cfgs:
        scfg.method = "FixPositions"
        scfg.args.positions = []

    # set selected positions for touched layers
    for layer_idx, local_positions in per_layer_positions.items():
        selector_cfgs[layer_idx].method = "FixPositions"
        selector_cfgs[layer_idx].args.positions = local_positions

        ############
        

def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

def seed_everything(seed=42):
    """
    seeks total reproducibility.
    """
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    # turn off benchmarking and force deterministic algorithms
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    
    # force pytroch to use deterministic algorithms globally
    torch.use_deterministic_algorithms(True)

class RobustnessEvaluator:
    def __init__(self, model, dataloader, device="cuda"):
        self.base_model = model.to(device)
        self.base_model.eval()
        self.device = device
        self.dataloader = dataloader
        self.batch_size = dataloader.batch_size
        
        # Cache dataset
        images, labels = [], []
        for x, y in dataloader:
            images.append(x)
            labels.append(y)
        self.images = torch.cat(images).to(device, non_blocking=True)
        self.labels = torch.cat(labels)
        
        self.target_layers = [
            name for name, module in self.base_model.named_modules() 
            if isinstance(module, (torch.nn.Conv2d, torch.nn.Linear))
        ]

    def _run_inference_logits(self, model, max_batches=None):
        outputs = []
        total_samples = len(self.images)
        if max_batches is not None:
            total_samples = min(total_samples, max_batches * self.batch_size)

        with torch.no_grad():
            for i in range(0, total_samples, self.batch_size):
                batch = self.images[i:i + self.batch_size]
                out = model(batch)
                outputs.append(out.cpu())
        return torch.cat(outputs)

    def _run_golden_pass(self, max_batches):
        """helper method: run the baseline model without faults.\\
        Logs to wandb and return golden logits, predictions, labels of evaluated set"""
        golden_logits = self._run_inference_logits(self.base_model, max_batches=max_batches)
        golden_preds = golden_logits.argmax(dim=1)
        labels_subset = self.labels[:len(golden_preds)]
        
        golden_acc = (golden_preds == labels_subset).float().mean().item()
        wandb.log({"golden_accuracy": golden_acc})
        print(f"Golden Accuracy (on tested subset): {golden_acc:.4f}")
        
        return golden_logits, golden_preds, labels_subset

    def evaluate_campaign_standard(self, fi_config, num_injections, max_batches=None, tol=1e-4, only_golden=False):
        """
        executes the standard MRFI campaign using the rates defined in fi_config.
        """
        print(f"--- Starting Standard Campaign: {num_injections} Injections ---")
        
        golden_logits, golden_preds, labels_subset = self._run_golden_pass(max_batches)
        if only_golden:
            return
        
        injection_rate = fi_config.__dict__["faultinject"][0]["selector"]["rate"]

        # initialize MRFI
        fi_model = MRFI(self.base_model, fi_config)
        fi_model.eval()
        
        # # enable all target weights and do a warm-up pass
        # for wcfg in fi_model.get_weights_configs():
        #     wcfg.enabled = True
        # _ = self._run_inference_logits(fi_model, max_batches=1)

        total_events = num_injections * len(golden_logits)
        stats = {"masked": 0, "noncritical": 0, "critical": 0, "best_faulty_acc": 0.0}

        tot_accuracy = 0.0

        for _ in tqdm(range(num_injections), desc="Injecting Faults (Standard)"):
            corrupt_logits = self._run_inference_logits(fi_model, max_batches=max_batches)
            corrupt_preds = corrupt_logits.argmax(dim=1)
            
            # Track Best Accuracy
            current_acc = (corrupt_preds == labels_subset).float().mean().item()
            if current_acc > stats["best_faulty_acc"]:
                stats["best_faulty_acc"] = current_acc
            tot_accuracy += current_acc
            
            same_vector = torch.isclose(corrupt_logits, golden_logits, atol=tol).all(dim=1)
            same_pred = (corrupt_preds == golden_preds)
            
            stats["masked"] += same_vector.sum().item()
            stats["noncritical"] += ((~same_vector) & same_pred).sum().item()
            stats["critical"] += (corrupt_preds != golden_preds).sum().item()

        stats["accuracy_avg"] = tot_accuracy / num_injections

        wandb.log({
            "injection_rate": injection_rate,
            "masked_rate": stats["masked"] / total_events,
            "noncritical_rate": stats["noncritical"] / total_events,
            "critical_rate": stats["critical"] / total_events,
            "best_faulty_acc": stats["best_faulty_acc"],
            "accuracy_avg": stats["accuracy_avg"]
        })

        return stats

    def evaluate_campaign_exact_faults(self, fi_config, num_injections, fault_counts, max_batches=None, tol=1e-4, only_golden=False):
        """
        executes a campaign injecting a precise number of faults.\n
        fault_counts: (int / [int]) the number of faults to inject 
        """
        if isinstance(fault_counts, int):
            fault_counts = [fault_counts]

        print(f"--- Starting Exact Faults Campaign: {num_injections} Injections per k ---")
        
        golden_logits, golden_preds, labels_subset = self._run_golden_pass(max_batches)
        if only_golden:
            return

        # initialize MRFI
        fi_model = MRFI(self.base_model, fi_config)
        fi_model.eval()
        
        weight_cfgs = fi_model.get_weights_configs()
        selector_cfgs = fi_model.get_weights_configs("selector")
        for wcfg in weight_cfgs:
            wcfg.enabled = True
            
        # wamr-up pass
        _ = self._run_inference_logits(fi_model, max_batches=1)

        layer_starts, total_weights = build_global_catalog(weight_cfgs)
        rng = np.random.default_rng(42)
        
        total_events = num_injections * len(golden_logits)

        all_k_stats = {}

        for k in fault_counts:
            
            k_stats = {"masked": 0, "noncritical": 0, "critical": 0, "best_faulty_acc": 0.0}
            tot_accuracy = 0.0
            print(f"\n--- Injecting exactly {k} Fault(s) ---")
            
            for _ in tqdm(range(num_injections), desc=f"Injecting {k} Faults"):
                # custom fixed position trick
                gids = rng.choice(total_weights, size=k, replace=False)
                per_layer = global_ids_to_layer_positions(gids, layer_starts)
                apply_global_fault_positions(selector_cfgs, per_layer)
                
                corrupt_logits = self._run_inference_logits(fi_model, max_batches=max_batches)
                corrupt_preds = corrupt_logits.argmax(dim=1)
                
                # track bets accuracy
                current_acc = (corrupt_preds == labels_subset).float().mean().item()
                if current_acc > k_stats["best_faulty_acc"]:
                    k_stats["best_faulty_acc"] = current_acc
                tot_accuracy += current_acc

                # compare logits
                same_vector = torch.isclose(corrupt_logits, golden_logits, atol=tol).all(dim=1)
                same_pred = (corrupt_preds == golden_preds)
                
                k_stats["masked"] += same_vector.sum().item()
                k_stats["noncritical"] += ((~same_vector) & same_pred).sum().item()
                k_stats["critical"] += (corrupt_preds != golden_preds).sum().item()

            k_stats["accuracy_avg"] = tot_accuracy / num_injections
            all_k_stats[k] = k_stats
            
            wandb.log({
                f"faults_injected": k,
                f"masked_rate": k_stats["masked"] / total_events,
                f"noncritical_rate": k_stats["noncritical"] / total_events,
                f"critical_rate": k_stats["critical"] / total_events,
                f"best_faulty_acc": k_stats["best_faulty_acc"],
                f"accuracy_avg": k_stats["accuracy_avg"]
            })

        return all_k_stats
    


def run_experiment(
        MODEL="MobileNetV2_CIFAR10",
        PRETRAINED_OR_PRUNED="pretrained",
        NUM_INJECTIONS = 3000, 
        BATCH_SIZE = 3000, 
        MAX_BATCHES = None, 
        TOL = 1e-5, 
        INJECTION_METHOD = "faults_exact", 
        FAULT_COUNTS = [1, 2, 4, 8], 
        INJECTION_RATE = 1e-6
        ):
    """Wrapper to run the experiment with specified parameters. Useful for running multiple configurations in a loop.
    
    Args:
        NUM_INJECTIONS (int): Number of fault injections to perform.
        BATCH_SIZE (int): Batch size for inference during evaluation.
        MAX_BATCHES (int or None): Maximum number of batches to evaluate on. Set to None to use the entire test set.
        TOL (float): Tolerance for considering logits as "same".
        INJECTION_METHOD (str): "faults_exact" for exact k faults, "faults_by_rate" for standard MRFI.
        FAULT_COUNTS (list of int): List of k values for exact faults campaign. Ignored if INJECTION_METHOD is "faults_by_rate".
        INJECTION_RATE (float): Fault injection rate for standard MRFI campaign. Ignored if INJECTION_METHOD is "faults_exact".
    """
    seed_everything(42)
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    if MODEL == "MobileNetV2_CIFAR10":
        # ========== MobileNetV2 | CIFAR-10 | Pretrained ==========
        if PRETRAINED_OR_PRUNED == "pretrained":
            checkpoint_path = "./models/pretrained_baselines_cifar10/MobileNetV2.pt"
            model = MobileNetV2().to(DEVICE)
            checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
            state_dict = checkpoint['net']
            state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
            model.load_state_dict(state_dict)

            model_metadata = {
                "architecture": "MobileNetV2",
                "dataset": "CIFAR10",
                "state": "Pretrained",
                "n_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                "pruning": "None",
                "finetuning": "None"
            }
        # ==================== end ====================


        # ========== MobileNetV2 | CIFAR-10 | L1 Pruned & Finetuned ==========
        if PRETRAINED_OR_PRUNED == "pruned_L1":
            checkpoint_path = "models/pruned_finetuned_cifar10/l1_pruned_MobileNetV2_chSparsity50_fineTuneEpochs10.pth"
            model = torch.load(checkpoint_path, map_location=DEVICE, weights_only=False)
            
            pruning_config = {
                "method": "L1",
                "channel_sparsity": 0.5,
            }
            
            finetuning_config = {
                "momentum": 0.9,
                "weight_decay": 5e-4,
                "scheduler": "CosineAnnealingLR",
                "optimizer": "SGD",
                "starting_lr": 0.005,
                "finetune_epochs": 10
            }
            
            model_metadata = {
                "architecture": "MobileNetV2",
                "dataset": "CIFAR10",
                "state": "pruned_L1",
                "n_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                "pruning": pruning_config,
                "finetuning": finetuning_config
            }
        # ==================== end ====================

    elif MODEL == "ResNet18_CIFAR100":
        # ========== ResNet18 | CIFAR-100 | Pretrained ==========
        if PRETRAINED_OR_PRUNED == "pretrained":
            checkpoint_path = "./models/pretrained_baselines_cifar100/ResNet18.pth"
            model = torch.load(checkpoint_path, map_location=DEVICE, weights_only=False)
            model_metadata = {
                "architecture": "ResNet18",
                "dataset": "CIFAR100",
                "state": "Pretrained",
                "n_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                "pruning": "None",
                "finetuning": "None"
            }
        # ==================== end ====================

        # ========== ResNet18 | CIFAR-100 | L1 Pruned & Finetuned ==========
        if PRETRAINED_OR_PRUNED == "pruned_L1":
            pass
        # ==================== end ====================

    

    loader_train, loader_val, loader_test = get_cifar10_dataloaders(batch_size=BATCH_SIZE)
    evaluator = RobustnessEvaluator(model, loader_test, DEVICE)


    if INJECTION_METHOD == "faults_exact":

        wandb.init(
            entity="NAS4Reliability_team",  
            project="Fault_Injection_Campaigns",
            name=f"{model_metadata['architecture']}_{model_metadata['dataset']}_{model_metadata['state']}_{INJECTION_METHOD}",
            config={
                **model_metadata,
                "num_injections": NUM_INJECTIONS,
                "batch_size": BATCH_SIZE,
                "max_batches": MAX_BATCHES,
                "injection_method": INJECTION_METHOD,
                "tolerance": TOL,
                "fault_counts": FAULT_COUNTS,
                "injection_rate": "None"
            }
        )

        config_exact = EasyConfig({
            "faultinject": [
                {
                    "type": "weight",
                    "enabled": True,
                    "selector":{
                        "method": "FixPositions",
                        "positions": []  # populated dynamically by exact faults function
                    },
                    "error_mode":{
                        "method": "FloatRandomBitFlip",
                        "floattype": np.float32
                    },
                    "module_name": ["conv", "fc"],
                    "module_type": ["Conv2d", "Linear"]
                }
            ]
        })


        print("\n=== Running Exact Faults Campaign ===")
        all_stats = evaluator.evaluate_campaign_exact_faults(
            fi_config=config_exact, 
            num_injections=NUM_INJECTIONS, 
            fault_counts=FAULT_COUNTS, 
            max_batches=MAX_BATCHES, 
            tol=TOL
        )

    elif INJECTION_METHOD == "faults_by_rate":

        wandb.init(
            entity="NAS4Reliability_team",  
            project="Fault_Injection_Campaigns",
            name=f"{model_metadata['architecture']}_{model_metadata['dataset']}_{model_metadata['state']}_{INJECTION_METHOD}",
            config={
                **model_metadata,
                "num_injections": NUM_INJECTIONS,
                "batch_size": BATCH_SIZE,
                "max_batches": MAX_BATCHES,
                "injection_method": INJECTION_METHOD,
                "tolerance": TOL,
                "fault_counts": "None",
                "injection_rate": INJECTION_RATE
            }
        )

        config_standard = EasyConfig({
            "faultinject": [
                {
                    "type": "weight",
                    "enabled": True,
                    "selector":{
                        "method": "RandomPositionByRate",
                        "poisson": True,
                        "rate": INJECTION_RATE
                    },
                    "error_mode":{
                        "method": "FloatRandomBitFlip",
                        "floattype": np.float32
                    },
                    "module_name": ["conv", "fc"],
                    "module_type": ["Conv2d", "Linear"]
                }
            ]
        })

        print("\n=== Running Standard MRFI Campaign ===")
        all_stats = evaluator.evaluate_campaign_standard(
            fi_config=config_standard, 
            num_injections=NUM_INJECTIONS, 
            max_batches=MAX_BATCHES, 
            tol=TOL
        )

    wandb.finish() # Closes the WandB run cleanly
    return all_stats

# %%

if __name__ == "__main__":
    pretrained_exact_stats = run_experiment(MODEL="MobileNetV2",PRETRAINED_OR_PRUNED="pretrained", INJECTION_METHOD="faults_exact", NUM_INJECTIONS=3000, BATCH_SIZE=2500, MAX_BATCHES=None, TOL=1e-5)
    L1_pruned_exact_stats = run_experiment(MODEL="pruned_L1", PRETRAINED_OR_PRUNED="pruned_L1", INJECTION_METHOD="faults_exact", NUM_INJECTIONS=3000, BATCH_SIZE=2500, MAX_BATCHES=None, TOL=1e-5)

    # print("\n=== Pretrained Exact Faults Stats ===")
    # for k, stats in pretrained_exact_stats.items():
    #     print(f"k={k}: {stats}")
    # print("\n=== L1 Pruned & Finetuned Exact Faults Stats ===")
    # for k, stats in L1_pruned_exact_stats.items():
    #     print(f"k={k}: {stats}")

    pprint(pretrained_exact_stats)
    pprint(L1_pruned_exact_stats)
# %%

def exact_faults(
    model,
    model_name,
    NUM_INJECTIONS = 3000, 
    BATCH_SIZE = 3000, 
    MAX_BATCHES = None, 
    TOL = 1e-5, 
    FAULT_COUNTS = [1, 2, 4, 8], 
    device = "cuda"
):
    seed_everything(42)
    loader_train, loader_val, loader_test = get_cifar10_dataloaders(batch_size=BATCH_SIZE)
    evaluator = RobustnessEvaluator(model, loader_test, device)

    wandb.init(
        entity="NAS4Reliability_team",  
        project="Fault_Injection_Campaigns",
        name=f"{model_name}_cifar10_exactFaults",
        config={
            "model_name": model_name,
            "num_injections": NUM_INJECTIONS,
            "batch_size": BATCH_SIZE,
            "max_batches": MAX_BATCHES,
            "injection_method": "faults_exact",
            "tolerance": TOL,
            "fault_counts": FAULT_COUNTS,
            "injection_rate": "None"
        }
    )
    
    config_exact = EasyConfig({
        "faultinject": [
            {
                "type": "weight",
                "enabled": True,
                "selector":{
                    "method": "FixPositions",
                    "positions": []  # populated dynamically by exact faults function
                },
                "error_mode":{
                    "method": "FloatRandomBitFlip",
                    "floattype": np.float32
                },
                "module_name": ["conv", "fc"],
                "module_type": ["Conv2d", "Linear"]
            }
        ]
    })


    print("\n=== Running Exact Faults Campaign ===")
    all_stats = evaluator.evaluate_campaign_exact_faults(
        fi_config=config_exact, 
        num_injections=NUM_INJECTIONS, 
        fault_counts=FAULT_COUNTS, 
        max_batches=MAX_BATCHES, 
        tol=TOL
    )

    wandb.finish()
    return all_stats


def faults_by_rate(
    model,
    model_name,
    NUM_INJECTIONS = 3000, 
    BATCH_SIZE = 3000, 
    MAX_BATCHES = None, 
    TOL = 1e-5, 
    FAULT_RATES = [10e-5, 10e-3], 
    device = "cuda"
): 
    seed_everything(42)
    loader_train, loader_val, loader_test = get_cifar100_dataloaders(batch_size=BATCH_SIZE)
    evaluator = RobustnessEvaluator(model, loader_test, device)
    

    print("\n=== Running Standard MRFI Campaign ===")
    all_stats = {}
    
    for rate in FAULT_RATES:

        wandb.init(
            entity="NAS4Reliability_team",  
            project="Fault_Injection_Campaigns",
            name=f"{model_name}_cifar100_faultsByRate{str(rate)}",
            config={
                "model_name": model_name,
                "num_injections": NUM_INJECTIONS,
                "batch_size": BATCH_SIZE,
                "max_batches": MAX_BATCHES,
                "injection_method": "faults_by_rate",
                "tolerance": TOL,
                "fault_counts": None,
                "injection_rate": FAULT_RATES
            }
        )

        print(f"\n--- Setting Fault Rate to {rate} ---")
        
        # rebuild config for each rate
        config_standard = EasyConfig({
            "faultinject": [
                {
                    "type": "weight",
                    "enabled": True,
                    "selector":{
                        "method": "RandomPositionByRate",
                        "poisson": True,
                        "rate": rate  
                    },
                    "error_mode":{
                        "method": "FloatRandomBitFlip",
                        "floattype": np.float32
                    },
                    # "module_name": ["conv", "fc"],
                    "module_type": ["Conv2d", "Linear"]
                }
            ]
        })

        stats = evaluator.evaluate_campaign_standard(
            fi_config=config_standard, 
            num_injections=NUM_INJECTIONS, 
            max_batches=MAX_BATCHES, 
            tol=TOL
        )
        
        all_stats[rate] = stats
        
    wandb.finish()
    return all_stats
    


if __name__ == "__main__":
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    # model_1
    # checkpoint_path = "models/pretrained_baselines_cifar10/MobileNetV2.pt"
    # model_pretrained = MobileNetV2().to(DEVICE)
    # checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
    # state_dict = checkpoint['net']
    # state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
    # model_pretrained.load_state_dict(state_dict)
    # model_1 = copy.deepcopy(model_pretrained).to(DEVICE)


    # model_1
    checkpoint_path_1 = "checkpoints/pruned_finetuned_cifar100/ResNet18_L2_pruningRatio50_global_isomorphic_FTEpochs10_AdaSAMsgd.pth"
    model_1 = torch.load(checkpoint_path_1, map_location=DEVICE, weights_only=False)
    model_1.to(DEVICE)

    # model_2
    checkpoint_path_2 = "checkpoints/pruned_finetuned_cifar100/ResNet18_H_pruningRatio50rt1_global_FTEpochs10_AdaSAMsgd.pth"
    model_2 = torch.load(checkpoint_path_2, map_location=DEVICE, weights_only=False)
    model_2.to(DEVICE)


    # --- exact faults ----
    # all_stats_pretrained = exact_faults(model_1, model_name="MobileNetV2_Pretrained", NUM_INJECTIONS=500, BATCH_SIZE=1000, MAX_BATCHES=None, TOL=1e-5, FAULT_COUNTS=[1], device=DEVICE)
    # all_stats_SAM = exact_faults(model_2, model_name="MobileNetV2_AdaSAMsgd_lr01_epochs20_BS256_CosineAnnealing", NUM_INJECTIONS=500, BATCH_SIZE=1000, MAX_BATCHES=None, TOL=1e-5, FAULT_COUNTS=[1], device=DEVICE)
    # pprint(all_stats_pretrained)
    # pprint(all_stats_SAM)
        
    # all_stats_pretrained = exact_faults(model_1, model_name="MobileNetV2_Pretrained", NUM_INJECTIONS=500, BATCH_SIZE=1000, MAX_BATCHES=None, TOL=1e-5, FAULT_COUNTS=[4], device=DEVICE)
    # all_stats_SAM = exact_faults(model_2, model_name="MobileNetV2_AdaSAMsgd_lr01_epochs20_BS256_CosineAnnealing", NUM_INJECTIONS=500, BATCH_SIZE=1000, MAX_BATCHES=None, TOL=1e-5, FAULT_COUNTS=[4], device=DEVICE)
    # pprint(all_stats_pretrained)
    # pprint(all_stats_SAM)

    # --- faults by rate ---
    all_stats_L2 = faults_by_rate(model_1, model_name="ResNet18_L2_pruningRatio50_global_isomorphic_FTEpochs10_AdaSAMsgd", NUM_INJECTIONS=500, BATCH_SIZE=1000, MAX_BATCHES=None, TOL=1e-5, FAULT_RATES=[10e-6], device=DEVICE)
    all_stats_H_rt1 = faults_by_rate(model_2, model_name="ResNet18_H_pruningRatio50rt1_global_FTEpochs10_AdaSAMsgd", NUM_INJECTIONS=500, BATCH_SIZE=1000, MAX_BATCHES=None, TOL=1e-5, FAULT_RATES=[10e-6], device=DEVICE)
    pprint(all_stats_L2)
    pprint(all_stats_H_rt1)

    # all_stats_L2 = faults_by_rate(model_1, model_name="ResNet18_L2_pruningRatio50_global_isomorphic_FTEpochs10_AdaSAMsgd", NUM_INJECTIONS=500, BATCH_SIZE=1000, MAX_BATCHES=None, TOL=1e-5, FAULT_RATES=[10e-3], device=DEVICE)
    # all_stats_H_rt1 = faults_by_rate(model_2, model_name="ResNet18_H_pruningRatio50rt1_global_FTEpochs10_AdaSAMsgd", NUM_INJECTIONS=500, BATCH_SIZE=1000, MAX_BATCHES=None, TOL=1e-5, FAULT_RATES=[10e-3], device=DEVICE)
    # pprint(all_stats_L2)
    # pprint(all_stats_H_rt1)


# %%
