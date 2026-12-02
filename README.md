<div align="center">

# SALOR

### From Local to Object: Spatially Aware Reasoning for Training-Free Open-Vocabulary Semantic Segmentation

**Yuxin Yang · Yutang Jin · Rui Ma · Xianglong Wang · Yisong Wang · Shiming Chen**

Guizhou University · Mohamed bin Zayed University of Artificial Intelligence

[![Task](https://img.shields.io/badge/Task-Open--Vocabulary%20Segmentation-blue)](#overview)
[![Training](https://img.shields.io/badge/Training-Free-brightgreen)](#highlights)
[![Backbone](https://img.shields.io/badge/Backbone-CLIP-orange)](#implementation-details)
[![mIoU](https://img.shields.io/badge/Average%20mIoU-41.4%25-red)](#main-results)

[Overview](#overview) · [Method](#method) · [Results](#main-results) · [Getting Started](#getting-started) · [Citation](#citation)

<!-- Add the official paper / arXiv link here when available. -->

</div>

## Overview

**SALOR (Spatially Aware Local to Object Reasoning)** is a training-free framework for open-vocabulary semantic segmentation (OVSS). It improves the attribution of local visual evidence to object-level categories by integrating spatial patch relation refinement with part-guided neuro-symbolic reasoning.

Existing CLIP-based segmentation methods often suffer from fragmented intra-object representations, cross-boundary interference, and ambiguous category predictions arising from partial visual evidence and shared object parts. SALOR addresses these challenges by refining spatial patch relations and explicitly evaluating the discriminative contribution of local part evidence to category predictions.

<p align="center">
  <img src="assets/motivation.png" width="95%" alt="Motivation and performance overview of SALOR">
</p>
<p align="center"><em>Motivation and performance overview of SALOR.</em></p>

## Highlights

- **Training-free:** Both CLIP encoders remain frozen; no segmentation-specific training or model parameter updates are required.
- **Spatially aware:** Orthogonal Procrustes alignment and RGB boundary-aware graph propagation enhance intra-object patch relations and suppress cross-boundary interference.
- **Part-guided reasoning:** Category–part knowledge, part-specific semantic reliability, and soft logical constraints refine object-level predictions.
- **No auxiliary visual backbone:** SALOR uses pretrained CLIP without additional DINO, DINOv2, or other visual backbones.
- **Strong benchmark performance:** 41.4% average mIoU and 66.2% average pixel accuracy across eight evaluation settings. SALOR achieves the best mIoU in seven of the eight settings among the methods without auxiliary visual backbones compared in the paper.

## Method

<p align="center">
  <img src="assets/framework.png" width="100%" alt="SALOR framework with Patch Relation Refinement and Part-Guided Neuro-Symbolic Reasoning">
</p>
<p align="center"><em>Overall architecture of SALOR.</em></p>

SALOR consists of two complementary modules:

### A. Patch Relation Refinement (PRR)

PRR improves spatial coherence among image patches through two components:

- **Procrustes Relation Fusion (PRF):** Aligns keys with queries via orthogonal Procrustes alignment, then fuses Q–K and K–K relations with a Gaussian spatial prior.
- **Graph Relation Propagation (GRP):** Constructs an RGB boundary-weighted eight-neighbor graph and combines multi-step random-walk probabilities with feature affinity to refine attention relations through residual propagation.

### B. Part-Guided Neuro-Symbolic Reasoning (PNSR)

PNSR uses a fixed category–part knowledge base to refine initial category responses through two components:

- **Part Evidence Modeling (PEM):** Estimates local visual support for object parts and evaluates their semantic reliability relative to competing categories.
- **Logical Class Refinement (LCR):** Incorporates reliability-weighted part-to-class logical constraints into an inference objective, with an anchoring term to preserve the initial vision–language predictions.

The refined category responses are transferred back to the original text-query responses to produce the final pixel-level segmentation. Logical refinement updates only the category responses, not the model parameters.

## Main Results

### Quantitative Comparison

Mean intersection over union (mIoU, %) using CLIP ViT-B/16, as reported in Table I of the paper. Selected comparison methods without auxiliary visual backbones are shown below.

| Method | VOC21 | PC60 | Object | VOC20 | PC59 | Stuff | City | ADE | Avg. |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| GEM | 58.7 | 32.0 | 32.9 | 81.7 | 32.6 | 23.9 | 32.6 | 16.9 | 38.9 |
| ClearCLIP | 51.8 | 32.6 | 33.0 | 80.9 | 35.9 | 23.9 | 30.0 | 16.7 | 38.1 |
| SCLIP* | 59.1 | 30.4 | 30.5 | 80.4 | 34.1 | 22.4 | 32.2 | 16.1 | 38.2 |
| SFP* | 56.8 | 32.3 | 32.1 | 83.4 | 36.0 | 24.0 | 34.1 | 18.1 | 39.6 |
| NACLIP* | 58.9 | 32.2 | 33.2 | 79.7 | 35.2 | 23.2 | 35.5 | 17.4 | 39.4 |
| NACLIP+RAG* | 60.3 | 33.5 | 34.6 | 81.8 | 36.0 | 23.7 | 36.2 | 18.1 | 40.5 |
| CLIPtrase | 50.9 | 29.9 | **43.6** | 81.0 | 33.8 | 22.8 | 21.3 | 16.4 | 37.5 |
| **SALOR (Ours)** | **62.3** | **35.2** | 33.7 | **83.8** | **36.8** | **24.3** | **36.8** | **18.5** | **41.4** |

\* Results reproduced in the paper. Avg. is the unweighted mean across the eight settings. VOC21, PC60, and Object include background; the other five settings exclude background. Bold denotes the best result in each column among the displayed methods.

SALOR improves average mIoU over the reproduced NACLIP baseline by **2.0 percentage points** and over SFP by **1.8 percentage points**. It also achieves **66.2% average pixel accuracy**, compared with 64.9% for both NACLIP and SFP (Table II).

### Qualitative Comparison

<p align="center">
  <img src="assets/qualitative.png" width="100%" alt="Qualitative segmentation comparisons across eight evaluation settings">
</p>
<p align="center"><em>From top to bottom: input image, SCLIP, NACLIP, SALOR, and ground truth.</em></p>

SALOR produces more complete object regions, more coherent spatial structures, and fewer fragmented predictions in the illustrated examples.

### Component Ablation

| PRF | GRP | PNSR | VOC21 | PC60 | Stuff |
|:--:|:--:|:--:|--:|--:|--:|
| — | — | — | 58.9 | 32.2 | 23.2 |
| ✓ | — | — | 59.7 | 32.5 | 23.6 |
| — | ✓ | — | 60.1 | 32.7 | 23.5 |
| ✓ | ✓ | — | 60.6 | 33.1 | 23.8 |
| — | — | ✓ | 61.1 | 33.3 | 23.7 |
| ✓ | ✓ | ✓ | **62.3** | **35.2** | **24.3** |

Results are reported in mIoU (%). The baseline is the reduced NACLIP configuration used in Table III of the paper.

## Getting Started

### Clone the Repository

```bash
git clone https://github.com/yuxin0307/SALOR.git
cd SALOR
```

### Environment

The paper uses pretrained OpenAI CLIP and MMSegmentation's `IoUMetric` for evaluation. The reported experiments were conducted on an NVIDIA A100 80GB PCIe GPU with a batch size of 1. This is the reported experimental hardware, not a minimum GPU memory requirement.

<!-- TODO: Add the tested Python, PyTorch, CUDA, and MMSegmentation versions and the actual dependency installation commands. -->

### Dataset Preparation

SALOR is evaluated on eight settings derived from six segmentation datasets. Prepare the corresponding validation splits using the dataset paths expected by the implementation.

| Setting | Dataset / split | Images | Classes | Background |
|:--|:--|--:|--:|:--:|
| VOC21 | PASCAL VOC 2012 val | 1,449 | 21 | Yes |
| VOC20 | PASCAL VOC 2012 val | 1,449 | 20 | No |
| PC60 | PASCAL Context 2010 val | 5,105 | 60 | Yes |
| PC59 | PASCAL Context 2010 val | 5,105 | 59 | No |
| Object | COCO-Object val2017 | 5,000 | 81 | Yes |
| Stuff | COCO-Stuff val2017 | 5,000 | 171 | No |
| City | Cityscapes val | 500 | 19 | No |
| ADE | ADE20K validation | 2,000 | 150 | No |

<!-- TODO: Add dataset download/preparation commands, the expected directory layout, and configuration paths. -->

### Inference and Evaluation

Use the pretrained CLIP backbone and the fixed category–part knowledge base to run inference. The reported evaluation uses single-scale, whole-image inference without test-time flipping, sliding-window inference, or mask post-processing such as PAMR or DenseCRF.

The exact installation, inference, and evaluation commands should follow the released implementation and its configuration files.

<!-- TODO: Insert verified commands for single-image inference, benchmark evaluation, and optional knowledge-base construction. -->

## Implementation Details

| Setting | Default value |
|:--|:--|
| CLIP backbone | ViT-B/16 |
| Additional evaluated backbones | ViT-B/32, ViT-L/14 |
| Relation fusion coefficient (γ) | 0.5 |
| Gaussian spatial width (σΩ) | 5 patches |
| Boundary graph | RGB-weighted 8-neighbor |
| Boundary decay (λB) | 4 |
| Random-walk propagation | 0.5A + 0.3A² + 0.2A³ |
| Residual propagation coefficient (αv) | 0.85 |
| Maximum parts per class | 4 |
| Part-response mixing coefficient (αp) | 0.7 |
| Part-response offset (βp) | 0.5 |
| Logical constraint weight (λu) | 0.2 |
| Anchoring weight (λa) | 1.0 |
| Logical refinement steps (T) | 3 |
| Update step size (η) | 0.1 |
| Batch size / default seed | 1 / 42 |

For reproducibility, the longer/shorter image-side limits are (2048, 336) pixels for all settings except Cityscapes, which uses (2048, 560). Images are resized while preserving their aspect ratios. See Appendix A–C of the paper for the full evaluation protocol and parameter settings.

### Category–Part Knowledge Base

The knowledge base is constructed offline and remains fixed during inference. A language model generates eight candidate parts per category, and CLIP-based semantic and visual evidence, including pseudo-labels on training-split images, guides the selection of up to four diverse, visually distinguishable parts. Ground-truth segmentation annotations are not used in this selection process.

For example, the selected parts for `car` are `car door`, `windshield`, `side mirror`, and `license plate`. Classes without valid parts remain in the category prediction process but are not directly constrained by part-based rules. See Appendix D for the construction procedure.

## Citation

If you find SALOR useful in your research, please consider citing our work. The following provisional BibTeX entry can be updated with the official publication details once available.

```bibtex
@unpublished{yangSALOR,
  title  = {From Local to Object: Spatially Aware Reasoning for Training-Free Open-Vocabulary Semantic Segmentation},
  author = {Yang, Yuxin and Jin, Yutang and Ma, Rui and Wang, Xianglong and Wang, Yisong and Chen, Shiming},
  note   = {Manuscript}
}
```

## Acknowledgements

Our work builds upon pretrained [CLIP](https://github.com/openai/CLIP), [MMSegmentation](https://github.com/open-mmlab/mmsegmentation), and prior research on training-free open-vocabulary semantic segmentation, including NACLIP and PEARL. We thank the authors of these works for their contributions.

## Contact

For questions about SALOR, please open an issue in this repository or contact the corresponding authors:

- Yisong Wang: `yswang@gzu.edu.cn`
- Shiming Chen: `gchenshiming@gmail.com`

<!-- TODO: Add the confirmed open-source license and a link to the LICENSE file. -->
