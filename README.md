# SAMP

SAMP (sharpness-aware minimization-based pruning) is the implementation accompanying
*SAMP: Sharpness-Aware Minimization-based Pruning for Resilient and Compact Neural Networks*
by Riccardo Moroni, Ivan Zaino, Daniele Jahier Pagliari, Davide Rossi, Alessio
Burrello, Massimo Poncino, and Annachiara Ruospo.

## Install

From the repository root, create a Python 3.12 environment. Git is needed to
install the pinned PLiNIO revision. The paper runs used the CUDA 12.1 PyTorch
builds. [PyTorch wheels](https://pytorch.org/get-started/previous-versions/#v251)
· [PLiNIO revision](https://github.com/eml-eda/plinio/commit/3d6b5e08b3c7d861620ecc9ab25bff82852f8c7c)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

For CPU, use `https://download.pytorch.org/whl/cpu` as the PyTorch wheel index
and pass `--device cpu` to SAMP.

## Data and starting checkpoints

Torchvision downloads the selected dataset to `data/` on first use. To use
an existing torchvision dataset directory, pass `--data-root /path/to/data --no-download`.
The fixed split reserves 80% of the original training set for weight updates,
10% for learning the masks, and 10% for selecting the ASAM checkpoint. Test
images are used after checkpoint selection. The models take normalized
32 × 32 RGB images. CIFAR training uses padded random crops and horizontal
flips. GTSRB training resizes images and uses padded random crops.

| Dataset | Backbone | Bundled starting checkpoint |
| --- | --- | --- |
| CIFAR-10 | ResNet-20 | `checkpoints/ResNet20_CIFAR10.pth` |
| CIFAR-100 | ResNet-18 | `checkpoints/ResNet18_CIFAR100.pth` |
| GTSRB | ResNet-20 | `checkpoints/ResNet20_GTSRB.pth` |

Both ResNet-20 checkpoints use Option A, which downsamples the shortcut by
slicing and zero-pads its channels. The pinned PLiNIO revision rejects
channel padding during PIT conversion, so SAMP initializes two trainable
1×1 projections to reproduce Option A exactly at load time. SAMP's ResNet-20 uses a single
convolution in each projection shortcut. Supply a custom starting checkpoint
with `--checkpoint` as a PyTorch state dict or a dictionary with a `state_dict`
entry.

The bundled GTSRB checkpoint was trained on 50 × 50 images. The same weights
score 94.28% on the test set with the original benchmark transform and 28.42%
with our 32 × 32 transform. In our experiments, validation accuracy rose from 28.87% before pruning to about 97% by epoch 25. [Original GTSRB benchmark](https://github.com/cad-polito-it/dnn-benchmarks/blob/f95247d42dbc169fdfbacfd5cf2ae705f9ea90f3/README.md#transformations-in-pytorch)

## Run experiments

```bash
python -m samp --dataset cifar10 --method samp --rho 0.10 --sparsity 0.75 --stopping full-budget --search-seed 42
python -m samp --dataset cifar10 --method pit --sparsity 0.75 --stopping full-budget --search-seed 42
```

| Settings | Values |
| --- | --- |
| Search methods | Ordinary PIT and SAMP with Euclidean SAM radii 0.05 and 0.10 |
| Target sparsities | 25%, 50%, 75% of initial PIT parameter cost removed |
| Stopping rules | Full budget of 250 epochs or the first completed epoch at or below target cost (cap of 250) |
| Search seeds | 42, 53, 64 |
| Fixed seeds | Data split and ASAM 42, MRFI 700000 |
| Batches | 1000 for search, 512 for fine-tuning, 2500 for MRFI |

In SAMP, the weight-training batch supplies the SAM direction and the
perturbed weight gradient. A separate batch supplies the mask gradient at
the same temporary weights, with a one-sided parameter-budget penalty.
The mask step follows weight restoration and the weight update. Ordinary PIT
uses SGD for weights and evaluates the mask objective at the updated weights.

Both stopping rules apply a global threshold sweep over the learned PIT masks
to select the reachable parameter cost closest to the target. Export removes
the pruned channels and verifies the logits against the masked model. Both
methods fine-tune the exported network with ASAM at radius 0.30 and keep the
lowest-validation-loss checkpoint, using a cosine schedule of up to 100 epochs
and patience of 15 epochs.

## Evaluation and outputs

MRFI simulates symmetric INT8 quantization per retained convolutional or
linear weight tensor, flips individual bits in the signed codes, and
dequantizes the weights for floating-point inference. Each rate uses 2000
campaigns on the same first 2500 test images, in dataset order. The configured
word-event rates are 0.0001, 0.0005, 0.001, and 0.005. For a tensor with `N`
weights, MRFI draws the number of events from a Poisson distribution with
mean `r × N` and samples positions with replacement. Each event selects one
of eight bits, giving a nominal bit-error rate of `r / 8`. A repeat selection
writes a newly corrupted copy of the clean code to the same position.
[MRFI 2.0.0](https://pypi.org/project/MRFI/2.0.0/)

Add `--hessian` to estimate the dominant eigenvalue and Hutchinson trace of
the final FP32 checkpoint. SAMP uses the first 1000 examples of the
fine-tuning validation split, batches of 128, at most 20 power iterations
with relative tolerance 0.001, and 20 Rademacher probes. The paper gives the
sample count and batch size. The validation subset and probe seed are fixed
by this implementation.

Each run writes to `outputs/runs/<setting>/<UTC timestamp>/`.

- `config.json` records the resolved settings.
- `metrics.jsonl` records per-epoch and per-rate metrics.
- `summary.json` includes the starting checkpoint SHA-256, achieved PIT cost
  and exported parameter counts, the selected fine-tuning epoch, FP32 test
  scores, and MRFI metrics.
- `checkpoints/pruned_exported_model.pth` and
  `checkpoints/finetuned_model.pth` contain the structurally exported PyTorch
  models before and after fine-tuning, respectively. Load your exported
  checkpoints with `torch.load(path, map_location="cpu", weights_only=False)`.

In `summary.json`, MRFI accuracy values under `fault_injection.fault_evaluation`
are fractions. The drop is in percentage points relative to the zero-fault
MRFI quantized accuracy on the same examples. For paper comparisons, average
campaigns within each model and report the mean and sample standard deviation
across the three search seeds. The GAP9 measurements in the paper use the
separate Deeploy deployment workflow.

The 0% sparsity GTSRB/ResNet-20 baseline in Table III used 250 epochs of dense
SAM training (ρ = 0.10) followed by ASAM fine-tuning (ρ = 0.30) with a 100-epoch
budget. Early stopping ended fine-tuning at epoch 90 and selected the epoch-75
checkpoint, which was exported and quantized to INT8 for GAP9.
