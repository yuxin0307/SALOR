<div align="center">

# SALOR

### From Local to Object: Spatially Aware Reasoning for Training-Free Open-Vocabulary Semantic Segmentation

**Yuxin Yang · Yutang Jin · Rui Ma · Xianglong Wang · Shiming Chen · Yisong Wang **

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

## Main Results

### Quantitative Comparison

\*  Avg. is the unweighted mean across the eight settings. VOC21, PC60, and Object include background; the other five settings exclude background. Bold denotes the best result in each column among the displayed methods.

SALOR improves average mIoU over the reproduced NACLIP baseline by **2.0 percentage points** and over SFP by **1.8 percentage points**. It also achieves **66.2% average pixel accuracy**, compared with 64.9% for both NACLIP and SFP (Table II).

### Qualitative Comparison

<p align="center">
  <img src="assets/qualitative.png" width="100%" alt="Qualitative segmentation comparisons across eight evaluation settings">
</p>
<p align="center"><em>From top to bottom: input image, SCLIP, NACLIP, SALOR, and ground truth.</em></p>

SALOR produces more complete object regions, more coherent spatial structures, and fewer fragmented predictions in the illustrated examples.


## Getting Started

### Clone the Repository

```bash
git clone https://github.com/yuxin0307/SALOR.git
cd SALOR
```

### Environment

The paper uses pretrained OpenAI CLIP and MMSegmentation's `IoUMetric` for evaluation. The reported experiments were conducted on an NVIDIA A100 80GB PCIe GPU with a batch size of 1. This is the reported experimental hardware, not a minimum GPU memory requirement.

<!-- TODO: Add the tested Python, PyTorch, CUDA, and MMSegmentation versions and the actual dependency installation commands. -->


### Inference and Evaluation

Use the pretrained CLIP backbone and the fixed category–part knowledge base to run inference. The reported evaluation uses single-scale, whole-image inference without test-time flipping, sliding-window inference, or mask post-processing such as PAMR or DenseCRF.

The exact installation, inference, and evaluation commands should follow the released implementation and its configuration files.

<!-- TODO: Insert verified commands for single-image inference, benchmark evaluation, and optional knowledge-base construction. -->


For reproducibility, the longer/shorter image-side limits are (2048, 336) pixels for all settings except Cityscapes, which uses (2048, 560). Images are resized while preserving their aspect ratios. See Appendix A–C of the paper for the full evaluation protocol and parameter settings.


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

- Shiming Chen: `gchenshiming@gmail.com`
- Yisong Wang: `yswang@gzu.edu.cn`

<!-- TODO: Add the confirmed open-source license and a link to the LICENSE file. -->
