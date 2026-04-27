import torch
from torch.optim.optimizer import Optimizer

class AdaSAP(Optimizer):
    def __init__(self, params, base_optimizer, rho_min=0.01, rho_max=2.0, rho_constant=2.0, eta=1e-4, **kwargs):
        """
        AdaSAP Optimizer
        
        :param params: model params
        :param base_optimizer: underlying optimizer (e.g., torch.optim.SGD)
        :param rho_min: minimum perturbation size for highly important neurons
        :param rho_max: maximum perturbation size for least important neurons
        :param rho_constant: Uniform rho used during the finetuning phase
        :param eta: Stabilizing term for the ASAM normalization operator T_w
        """
        defaults = dict(rho_min=rho_min, rho_max=rho_max, rho_constant=rho_constant, eta=eta, **kwargs)
        super(AdaSAP, self).__init__(params, defaults)
        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups
        self.phase = 'warmup' # can be warmup, pruning, finetune

    def set_phase(self, phase):
        assert phase in ['warmup', 'pruning', 'finetune']
        self.phase = phase

    @torch.no_grad()
    def first_step(self, zero_grad=False):
        """
        first step: copmute epsilon and perturb weights to the local maximum
        """
        # if in warmup/pruning, vompute global s_min and s_max across eligibel neurons
        if self.phase in ['warmup', 'pruning']:
            all_scores = []
            for group in self.param_groups:
                for p in group["params"]:
                    if p.grad is None or p.dim() < 2:
                        continue
                    
                    # importance score (L2 norm) per neuron/filter
                    scores = p.norm(p=2, dim=tuple(range(1, p.dim())))
                    all_scores.append(scores)
            
            if all_scores:
                global_scores = torch.cat(all_scores)
                s_min = global_scores.min()
                s_max = global_scores.max()
                
            else:
                s_min, s_max = 0.0, 1.0

        
        global_norm = 0.0
        
        # when finetuning we need the global norm of the scaled gradient first (standard ASAM)
        if self.phase == 'finetune':
            for group in self.param_groups:
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    T_w = p.abs().add_(group["eta"])
                    global_norm += (T_w * p.grad).norm(p=2).pow(2).item()
            global_norm = torch.tensor(global_norm).sqrt().to(self.param_groups[0]["params"][0].device)

        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue

                self.state[p]["old_p"] = p.data.clone()
                T_w = p.abs().add_(group["eta"])

                if self.phase in ['warmup', 'pruning']:
                    if p.dim() >= 2:
                        # AdaSAP: per-neuron rho based on importance
                        s_i = p.norm(p=2, dim=tuple(range(1, p.dim())))
                        
                        # min-max normalization mapping to [rho_min, rho_max]
                        # inverted so that high score -> low rho, low score -> high rho
                        if s_max > s_min:
                            normalized_score = (s_i - s_min) / (s_max - s_min + 1e-8)
                            rho_i = group["rho_max"] - normalized_score * (group["rho_max"] - group["rho_min"])
                        else:
                            rho_i = torch.full_like(s_i, group["rho_max"])
                        
                        # reshape rho_i to broadcast with p
                        view_shape = [-1] + [1] * (p.dim() - 1)
                        rho_i = rho_i.view(*view_shape)

                        # per-neuron gradient norm
                        scaled_grad = T_w * p.grad
                        neuron_grad_norm = scaled_grad.norm(p=2, dim=tuple(range(1, p.dim())), keepdim=True)
                        
                        e_w = rho_i * (T_w.pow(2) * p.grad) / (neuron_grad_norm + 1e-12)
                    else:
                        # for 1D tensors (biases/BN), use standard ASAM with rho_max
                        scaled_grad = T_w * p.grad
                        norm = scaled_grad.norm(p=2)
                        e_w = group["rho_max"] * (T_w.pow(2) * p.grad) / (norm + 1e-12)
                
                else:
                    # finetune: standard uniform ASAM
                    e_w = group["rho_constant"] * (T_w.pow(2) * p.grad) / (global_norm + 1e-12)

                p.add_(e_w) # perturb

        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def second_step(self, zero_grad=False):
        """
        second step: restore weights to original, then perform base optimizer step using the new gradient.
        """
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                
                # restore original weights
                p.data = self.state[p]["old_p"]
        
        self.base_optimizer.step()

        if zero_grad:
            self.zero_grad()

    def step(self, closure=None):
        raise NotImplementedError("AdaSAP requires a closure with first_step and second_step.")