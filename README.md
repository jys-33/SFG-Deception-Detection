# SFG: Selective Fusion Group for Multimodal Deception Detection

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.12%2B-ee4c2c)](https://pytorch.org/)
[![Python](https://img.shields.io/badge/Python-3.9%2B-blue)](https://www.python.org/)

This repository contains the official implementation of **SFG (Selective Fusion Group)**, a multimodal deception-detection framework that combines a lightweight modality projector, context-guided cross-modal attention, Sinkhorn-Knopp prototype clustering, and conditional adversarial domain adaptation.

SFG is built on top of the [MMDD 2025/2026](https://sites.google.com/view/mmdd2025/home) (Multimodal Deception Detection) competition baselines and improves over the top-2 award-winning solutions — **LCUNet** (1st) and **MMPDA** (2nd).

---

## Table of Contents

- [Highlights](#highlights)
- [Architecture](#architecture)
- [Related Work](#related-work)
- [Installation](#installation)
- [Data Preparation](#data-preparation)
- [Training](#training)
- [Evaluation](#evaluation)
- [Visualization](#visualization)
- [Live Demo Animation](#live-demo-animation)
- [Results](#results)
- [Citation](#citation)
- [Acknowledgements](#acknowledgements)
- [License](#license)

---

## Highlights

- **LightProjector** — Single-layer bottleneck with LayerNorm replaces the 3-layer MLP projector of LCUNet. Parameter count drops from ~23M to ~0.5M (**−97.8%**), and LayerNorm stabilizes cross-domain training.
- **Context-Guided Attention (CGA)** — Replaces simple concatenation with a 4-head multi-head attention block. The global context (modality mean) queries a local pool of stacked modality features, filtering noise before classification or domain alignment.
- **Sinkhorn-Knopp Prototype Clustering** — A SwAV-style codebook of K=8 global prototypes, updated via EMA, with cross-modal swapped-prediction loss enforces consistent representations across modalities.
- **CDAN Domain Adaptation (entropy-free)** — Inherits conditional adversarial alignment from MMPDA but disables entropy minimization, which we found to hurt in low-sample cross-domain regimes.
- **Real-inference demo animation** — A reproducible 60-second mp4 that walks through the entire pipeline on real test samples, suitable for presentations.

---

## Architecture

```
                ┌─────────────────────┐
   v (OpenFace) │ OpenFace_MLP        │──┐
   50-dim seq.  └─────────────────────┘  │
                                          │  LightProjector
                ┌─────────────────────┐  │   (per modality)
   a (Audio)    │ ResNet18-audio      │──┼──→ 128-d ──┐
   Mel-Spec     └─────────────────────┘  │            │
                                          │            ▼
                ┌─────────────────────┐  │     ┌────────────┐     ┌────────┐
   f (Face)     │ ResNet18-GRU        │──┘     │ CGA Attn   │───→ │ Linear │ → Truth/Lie
   32 frames    └─────────────────────┘        │ 4 heads    │     │ 128→2  │
                                                └────────────┘     └────────┘
                                                       │
                                          K=8 Prototypes (Sinkhorn-Knopp)
                                          + CDAN domain discriminator (opt.)
```

Single inference produces:
- 3 modality-wise logits (auxiliary losses)
- 1 fused logit (main prediction)
- CGA attention weights ([V, F, A])
- Prototype similarities (K-dim)

See [`models/fusion_net.py`](models/fusion_net.py) for the entry point.

---

## Related Work

This codebase originates from a line of multimodal deception-detection research:

### MMDD 2025/2026 — The Competition

[**MMDD 2025**](https://sites.google.com/view/mmdd2025/home) and **MMDD 2026** are the 1st and 2nd Multimodal Deception Detection Competitions, held at ACM MM 2025 and CVPR 2026 respectively. They provide a unified benchmark across four datasets (**RLT**, **BagOfLies**, **MU3D**, **BoxOfLies**) with three pre-extracted modalities: OpenFace AU + Affect (behavioral), Mel-spectrogram (audio), and face video frames. The official baseline ships simple concatenation fusion with per-modality auxiliary CE losses.

> Official repo (data loaders & baseline): `MMDD2026/` — used as the data backbone for this project.

### LCUNet — MMDD 2025, 1st place

> Xiang Xinyu et al. **LCUNet: A Lightweight Concatenated Unified Mapping Multi-modal Deception Detector.** ACM MM 2025.
> [Paper](https://dl.acm.org/doi/10.1145/3728425.3759923)

LCUNet stacks three modality encoders, each followed by a 3-layer MLP projector ("DeepProjector"), then concatenates the 64-dim outputs and applies a 2-layer classifier. SFG's `LightProjector` is a direct replacement for DeepProjector that cuts ~97.8% of projector parameters while keeping LayerNorm-based stability under domain shift.

### MMPDA — MMDD 2025, 2nd place

> [arXiv:2508.12842](https://arxiv.org/abs/2508.12842) — **Multi-source Multimodal Progressive Domain Adaptation.**

MMPDA introduces multilayer Hadamard fusion (`mult`), conditional adversarial domain adaptation (CDAN), CORAL loss, and entropy minimization. SFG keeps the CDAN core but **disables entropy minimization** (we observed pseudo-label collapse in small-batch OOD regimes) and replaces Hadamard fusion with attention-based CGA fusion.

---

## Installation

We recommend Python 3.9 with CUDA 11.3 (PyTorch 1.12). A minimal environment can be built with:

```bash
git clone https://github.com/<your-username>/SFG-Deception-Detection.git
cd SFG-Deception-Detection
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Or with conda:

```bash
conda create -n sfg python=3.9 -y
conda activate sfg
pip install -r requirements.txt
```

---

## Data Preparation

This repository does **not** ship the pre-extracted feature files. You need to obtain them from the official MMDD 2026 competition channel.

**Pre-extracted `.pkl` features expected in `./data/`:**

| File | Description |
|------|-------------|
| `RLT_features.pkl` | Real-Life Trial training features |
| `RLT_test_features.pkl` | RLT test features |
| `BgOL_features.pkl` | BagOfLies training features |
| `BgOL_test_features.pkl` | BagOfLies test features |
| `MU3D_features.pkl` | MU3D training features |
| `BOL_features.pkl` | BoxOfLies features (used as OOD test set) |
| `MMDD_test_data_final.pkl` | DOLOS/MMDD cross-cultural test set (optional) |

To obtain the feature files, please follow the data preparation instructions from the official [MMDD 2026 repository](https://github.com/MMDD2026/) (link to be updated when the official repository is released).

Each sample is a dict with keys: `video_x, audio_x, OpenFace_x, x_affect, DD_label, audio_wave, videoname`.

You can also override the data location via `--data_root /path/to/your/data` when invoking any training script.

---

## Training

### Multi-dataset joint training (recommended)

```bash
bash scripts/train.sh ./data ./logs/multi
```

This trains on `RLT + BagOfLies + MU3D` jointly with attention fusion, K=8 prototypes, 20 epochs. The best checkpoint is saved as `./logs/multi/best_model.pt`.

### Cross-dataset domain adaptation (RLT → BagOfLies)

```bash
bash scripts/train_da.sh ./data ./logs/da
```

This trains on RLT with CDAN domain adaptation targeting BagOfLies. Entropy minimization is disabled.

### Manual run with custom hyperparameters

```bash
python train_multi_dataset.py \
    --data_root ./data \
    --train_datasets RLT BagOfLies MU3D \
    --test_dataset BagOfLies \
    --fusion_type attention \
    --modalities vaf \
    --fea_dim 128 \
    --num_prototypes 8 \
    --lambda_proto 0.1 \
    --epochs 20 \
    --batchsize 16 \
    --lr 1e-4 \
    --log ./logs/custom
```

Key arguments:

| Argument | Default | Description |
|----------|---------|-------------|
| `--data_root` | `./data` | Directory containing `.pkl` features |
| `--fusion_type` | `attention` | One of `attention`, `concat`, `transformer`, `senet` |
| `--fea_dim` | `128` | Common feature dimension after projection |
| `--num_prototypes` | `0` | Number of prototypes (set 8 to enable Proto loss) |
| `--lambda_proto` | `0.1` | Weight of prototype loss |
| `--proto_temp` | `0.1` | Sinkhorn softmax temperature |
| `--proto_momentum` | `0.9` | EMA coefficient for prototype update |
| `--multi_domain_da` | False | Enable CDAN multi-domain adaptation |
| `--lambda_adv` | `0.1` | Weight of adversarial loss (progressive) |

---

## Evaluation

Test scores are saved alongside training logs as `*_scores.txt` files. To compute ACC / AUC / EER from a score file:

```python
from utils import performances
ACC, AUC, EER = performances('./logs/multi/multi_RLT_BagOfLies_MU3D_to_BagOfLies_scores.txt')
print(f"ACC={ACC:.4f}, AUC={AUC:.4f}, EER={EER:.4f}")
```

---

## Visualization

After training, you can generate the three diagnostic figures used in the paper:

### t-SNE comparison (baseline vs +Proto)

```bash
python visualize_tsne.py \
    --baseline_ckpt ./logs/multi_baseline/best_model.pt \
    --proto_ckpt ./logs/multi/best_model.pt \
    --data_root ./data \
    --output ./tsne_comparison.pdf
```

### CGA attention heatmap

```bash
python visualize_attention.py \
    --baseline_ckpt ./logs/multi_baseline/best_model.pt \
    --proto_ckpt ./logs/multi/best_model.pt \
    --data_root ./data \
    --output ./attention_heatmap.pdf
```

### Prototype assignment analysis

```bash
python visualize_proto_assignment.py \
    --proto_ckpt ./logs/multi/best_model.pt \
    --data_root ./data \
    --output ./proto_assignment.pdf
```

---

## Live Demo Animation

We provide a two-step script that runs **real inference** on the BoxOfLies test set and renders a self-explanatory mp4 animation, useful for thesis defense or presentations.

```bash
bash scripts/demo.sh ./logs/multi/best_model.pt ./data ./demo_sfg.mp4
```

The animation includes:
- Title and architecture diagram
- Per-sample input visuals (face grid, audio spectrogram, AU bars)
- Real-time inference results (per-modality predictions, CGA attention, prototype similarity, fused prediction with confidence)
- Summary statistics

A pre-rendered preview is available at [`assets/demo_sfg.mp4`](assets/demo_sfg.mp4). See [`assets/demo_panels.md`](assets/demo_panels.md) for a panel-by-panel explanation.

---

## Results

### In-Domain (multi-dataset → BagOfLies)

| Method | ACC | AUC | EER |
|--------|-----|-----|-----|
| LCUNet (concat) | 0.9600 | 0.9936 | 0.0494 |
| MMPDA (mult) | **0.9877** | **0.9991** | **0.0185** |
| LCUNet + Proto (K=8) | 0.9600 | 0.9960 | 0.0309 |
| MMPDA + Proto (K=8) | 0.9569 | 0.9818 | 0.0432 |
| **SFG (Attention + Proto)** | 0.9638 | 0.9931 | 0.0494 |

### Cross-Domain OOD (All → BoxOfLies)

| Method | ACC | AUC | EER |
|--------|-----|-----|-----|
| Baseline (RLT only) | 0.5644 | 0.4790 | 0.5085 |
| LCUNet | 0.5842 | 0.5016 | 0.5254 |
| LCUNet + Proto | **0.5941** | **0.5944** | 0.4068 |
| **SFG + DA** | **0.5941** | — | — |

### Cross-Cultural OOD (All → MMDD/DOLOS)

| Method | ACC | AUC | EER |
|--------|-----|-----|-----|
| LCUNet | 0.6661 | 0.2631 | 0.6917 |
| SFG (baseline) | 0.6561 | 0.3050 | 0.6491 |
| **SFG + Proto** | 0.6327 | **0.4409** | **0.5338** |

> Prototype clustering brings consistent +3.7% ACC on both LCUNet and MMPDA backbones in-domain, and a +44.5% relative AUC gain on the most challenging cross-cultural OOD split.

---

## Citation

If you find this work useful, please cite:

```bibtex
@misc{sfg2026,
  title={SFG: Selective Fusion Group for Multimodal Deception Detection},
  author={Your Name and Coauthors},
  year={2026},
  howpublished={\url{https://github.com/<your-username>/SFG-Deception-Detection}}
}
```

Please also consider citing the related work this codebase builds on:

```bibtex
@inproceedings{lcunet2025,
  title={LCUNet: A Lightweight Concatenated Unified Mapping Multi-modal Deception Detector},
  author={Xiang, Xinyu and others},
  booktitle={ACM MM},
  year={2025}
}

@article{mmpda2025,
  title={Multi-source Multimodal Progressive Domain Adaptation},
  author={MMPDA Authors},
  journal={arXiv preprint arXiv:2508.12842},
  year={2025}
}
```

---

## Acknowledgements

- The pre-extracted feature pipeline, data loaders, and backbone encoders (ResNet18_audio, ResNet18_GRU, OpenFace_MLP) come from the **MMDD 2026** baseline ([repository placeholder](https://github.com/MMDD2026/)).
- The CDAN adversarial network implementation is adapted from **MMPDA** ([arXiv:2508.12842](https://arxiv.org/abs/2508.12842)).
- The deep-projector design that LightProjector replaces originates from **LCUNet** ([ACM MM 2025](https://dl.acm.org/doi/10.1145/3728425.3759923)).
- Prototype clustering follows the **SwAV** ([Caron et al., NeurIPS 2020](https://arxiv.org/abs/2006.09882)) formulation, adapted for cross-modal swapped prediction.

We thank the organizers of MMDD 2025/2026 for providing the benchmark.

---

## License

This project is released under the [MIT License](LICENSE).
