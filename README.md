<h1 align="center">
<span>Unaligned RGBT Tracking Project (UA-RGBT Tracking)
</span>
</h1>

<div align="center">
  
<p align="center">
  <img src="logo.png" width="100%">
</p>

</div>

<div align="center">

### 🔗 Quick Navigation

[![Release](https://img.shields.io/badge/Public-Release-green)](#-public-release)
[![PMRL](https://img.shields.io/badge/PMRL-PMATrack%20Extension-orange)](#-pmrl-pmatrack-extension-under-review)

[![MUART244](https://img.shields.io/badge/Dataset-MUART244-red)](#-muart244-dataset)
[![LUART](https://img.shields.io/badge/Dataset-LUART-red)](#-luart-dataset)
[![LasHeR-UA](https://img.shields.io/badge/Dataset-LasHeR--UA-red)](#-lasher-unaligned)

[![Evaluation](https://img.shields.io/badge/Toolkit-Evaluation-purple)](#-evaluation-toolkit)
[![Results](https://img.shields.io/badge/Benchmark-Results-orange)](#-benchmark-results)
[![Trackers](https://img.shields.io/badge/Open--source-Trackers-yellow)](#-open-source-trackers)
[![Citation](https://img.shields.io/badge/Citation-BibTeX-lightgrey)](#-citation)

</div>

---

This repository contains multiple research modules related to **multi-modal tracking**, **RGB–TIR fusion**, and **unaligned cross-modal UAV tracking**.  
Among them, our recent work:

> **“Point-based Hybrid Graph Learning for Unaligned RGBT Tracking”**  
> has been **accepted by AAAI 2027** 🎉.
>
> **“Progressive Multi-cue Alignment for Unaligned RGBT Tracking”**  
> has been **accepted by CVPR 2026** 🎉.
>
> **PMRL**, the journal extension of PMATrack, introduces progressive multi-cue
> relation learning for unified cross-modal alignment and fusion. The extended
> manuscript is currently **under review**, and the implementation is
> now available in [PMRL](./PMRL).
> 
> **“Unaligned UAV RGBT Tracking: A Largescale Benchmark and A Novel Approach”**  
> has been **accepted by AAAI 2026** 🎉.

---

## 📢 Public Release

We will progressively release the following resources to support reproducible research on **unaligned RGBT tracking**.

### 🚧 Coming Soon

* [ ] **PMRL paper, pretrained models, and complete results** (to be released when permitted by the review process)
* [ ] **PHGTrack** — a **LoRAT-based post-stage alignment tracker** for UA-RGBT tracking (coming soon)
* [ ] **Standard Baseline (OSTrack-/LoRAT-Style) with unaligned data augmentation for UA-RGBT Tracking**

### ✅ Released Resources

* [x] [**AAAI 2026 Paper**](https://github.com/NOP1224/Unaligned_RGBT_Tracking/blob/main/Unaligned_UAV_RGBT_Tracking__A_Largescale_Benchmark_and_A_Novel_Approach_AAAI_CRC.pdf)
* [x] [**SFCATrack**](https://github.com/NOP1224/Unaligned_RGBT_Tracking/tree/main/SFCATrack)
* [x] [**LUART Dataset**](https://github.com/NOP1224/Unaligned_RGBT_Tracking/blob/main/README.md#-download-links)
* [x] [**LUART Evaluation Toolkit**](https://github.com/NOP1224/Unaligned_RGBT_Tracking/blob/main/README.md#-download-links)
* [x] [**Unified Evaluation Toolkit**](https://github.com/NOP1224/Unaligned_RGBT_Tracking/tree/main/eval_tracker-ua) for unaligned RGBT tracking, built upon the standard RGBT evaluation protocol
* [x] **LasHeR-Unaligned Result Files**
* [x] **MUART244 Dataset** and corresponding tracking result files
* [x] [**PMATrack**](https://github.com/NOP1224/Unaligned_RGBT_Tracking/tree/main/PMATrack)
* [x] [**PMRL**](https://github.com/NOP1224/Unaligned_RGBT_Tracking/tree/main/PMRL) — PMATrack journal extension; cleaned code released, manuscript under review
* [x] 2026.6.29 Update [**SFCATrack Training Steps**](https://github.com/NOP1224/Unaligned_RGBT_Tracking/tree/main/SFCATrack)


---

## 🔬 PMRL: PMATrack Extension (Under Review)

[**PMRL**](./PMRL) is the journal extension of PMATrack. It reformulates
alignment and fusion as a shared cross-modal relation learning problem and is
currently under review.

Its main extensions are:

- **Unified relation modeling:** the same RGB–TIR relation supports geometric
  decoding and complementary feature aggregation.
- **Progressive relation learning:** center localization, scale transformation,
  and global refinement progressively reduce the correspondence search space.
- **Adaptive multi-cue estimation:** target-semantic, local-structure, and
  fine-grained appearance evidence guide reliability-aware unbalanced optimal
  transport.
- **Relation-guided tracking:** retained-mass feature gating and relation
  verification improve fusion robustness and online alignment updates.

**PMRL (Under Review)** achieves **71.5/66.1/55.4** PR/NPR/SR on
LasHeR-Unaligned, **65.3/59.5/50.1** on LUART, and **70.6/61.0/49.6** on
MUART244, with an end-to-end speed of **20.4 FPS**.

The cleaned implementation, training/testing instructions, framework-figure
placeholder, and a more detailed method overview are provided in the
[PMRL README](./PMRL/README.md).

---

## 📦 MUART244 Dataset  
### Multi-platform Unaligned RGBT Tracking Dataset

**MUART244** is a high-quality multi-platform benchmark for unaligned RGBT tracking.  
Different from existing aligned RGBT datasets, MUART244 preserves the original spatial misalignment between RGB and TIR modalities without manual pre-alignment, cropping, or rescaling.

<p align="center">
  <img src="assets/MUART244_Examples.png" width="100%">
</p>

It includes:

- **244** RGBT video pairs
  - **143** ground-view sequences
  - **101** aerial-view sequences
- **205K** RGBT image pairs
- Average **844** frames per video
- **26** object categories
- **22** challenge attributes
- Precise dual-modal bounding-box annotations
- Original heterogeneous resolutions:
  - RGB: from **1600×1200** to **3840×2160**
  - TIR: from **640×512** to **1280×1024**

<p align="center">
  <img src="assets/MUART244_statistic.jpg" width="60%">
</p>


MUART244 provides a realistic benchmark for evaluating unaligned RGBT tracking under large spatial offsets, scale variations, multi-platform viewpoints, and modality-specific challenges.

### 📥 MUART244 Download Links

| Resource                      | Baidu Cloud                                                            | Access Code |
| ----------------------------- | ---------------------------------------------------------------------- | ----------- |
| **MUART244 Dataset**          | [`Download`](https://pan.baidu.com/s/14D22dNDu6pNSKrO-6keNCw?pwd=am6y) | `am6y`      |
| **MUART244 Tracking Results** | [`Download`](https://pan.baidu.com/s/1qdqPz0RKIsW3v_FJafACUw?pwd=4prb) | `4prb`      |

---

## 📦 LUART Dataset  
### Unaligned UAV RGBT Tracking Dataset

<p align="center">
  <img src="assets/LUART.jpg" width="60%">
</p>

**LUART** is the first large-scale benchmark focusing on *unaligned* UAV visible–thermal tracking.  
It includes:

- **1,453** RGB–TIR sequence pairs
- **1.02M** dual-modality frames
- **42** object categories
- **22** challenge attributes
- Original UAV resolutions:
  - RGB: **1920×1080**
  - TIR: **640×512**

<p align="center">
  <img src="assets/LUART_statistic.jpg" width="100%">
</p>

### 📥 Download Links

| Resource                   | Baidu Cloud                                                            | Access Code |
| -------------------------- | ---------------------------------------------------------------------- | ----------- |
| **LUART Dataset**          | [`Download`](https://pan.baidu.com/s/168vWYtxPqoagds8WcPuJUA)          | `er4r`      |
| **LUART Repair Package**   | [`Download`](https://pan.baidu.com/s/1L6WzTJCpwLnjTyuXNUBL2Q?pwd=gd4y) | `gd4y`      |
| **LUART Tracking Results** | [`Download`](https://pan.baidu.com/s/1AhY2rOL8PdPXL0MrEaR1Rw?pwd=pi2i) | `pi2i`      |

> [!IMPORTANT]
> Some files may be missing or corrupted after decompression.
> Please download the **LUART Repair Package** and replace the affected files.

#### Known Issues

* **2026.06.16**: Partial sequences may contain missing files or corrupted images.
* **2026.06.18**: `Car_153`–`Car_164` may encounter decompression errors.
* **2026.07.09**: If you cannot find `Truck_5`, it is a naming error; please rename `Truck` to `Truck_5`.

If you encounter problems with other sequences, please contact us.

---

## 📦 LasHeR-Unaligned

We also provide **LasHeR-Unaligned**, a derived benchmark based on  
[LasHeR](https://github.com/BUGPLEASEOUT/LasHeR), where spatial alignment assumptions are explicitly removed to support fair evaluation of unaligned RGBT trackers.

### 📥 Download Links

| Resource                              | Baidu Cloud                                                            | Access Code |
| ------------------------------------- | ---------------------------------------------------------------------- | ----------- |
| **LasHeR-Unaligned Dataset**          | [`Download`](https://pan.baidu.com/s/1OB9BbPQt16CAXwLqfc8hEA)          | `mmic`      |
| **LasHeR-Unaligned Tracking Results** | [`Download`](https://pan.baidu.com/s/1kFmqX65f82d8ijtj8hV_lQ?pwd=dhjx) | `dhjx`      |

---

## 🧪 [Evaluation Toolkit](https://github.com/NOP1224/Unaligned_RGBT_Tracking/tree/main/eval_tracker-ua)

We will release a unified evaluation toolkit for unaligned RGBT tracking based on the standard RGBT evaluation library.

The toolkit supports:

- **MUART244**
- **LasHeR-Unaligned**
- **LUART**
- One Pass Evaluation protocol
- Precision Rate (**PR**)
- Normalized Precision Rate (**NPR**)
- Success Rate (**SR**)
- Unified result format for fair comparison across different unaligned RGBT datasets

**Evaluation Toolkit**  
- Baidu Cloud: `https://pan.baidu.com/s/1gtoEsZPTCz_CDPhuc518jg?pwd=k2hp`
- Access Code: `k2hp`

---

## 📊 Benchmark Results

### ⭐ Overall Comparison on MUART244 / LasHeR-Unaligned / LUART

| Tracker | Publication | MUART244 PR ↑ | MUART244 NPR ↑ | MUART244 SR ↑ | LasHeR-UA PR ↑ | LasHeR-UA NPR ↑ | LasHeR-UA SR ↑ | LUART PR ↑ | LUART NPR ↑ | LUART SR ↑ |
|--------|-------------|---------------|----------------|---------------|----------------|-----------------|---------------|------------|-------------|------------|
| mfDiMP | ICCVW 2019 | - | - | - | - | - | - | 41.6 | 40.1 | 33.5 |
| MANet | ICCVW 2019 | - | - | - | 32.9 | 26.6 | 24.1 | - | - | - |
| MaCNet | Sensors 2020 | - | - | - | 38.4 | 30.7 | 27.0 | - | - | - |
| CAT | ECCV 2020 | - | - | - | 36.3 | 29.9 | 25.3 | 42.8 | 39.8 | 34.4 |
| FANet | TIV 2021 | - | - | - | 32.8 | 26.6 | 22.7 | - | - | - |
| ADRNet | IJCV 2021 | - | - | - | 34.5 | 29.2 | 23.8 | 44.6 | 43.1 | 33.0 |
| MANet++ | TIP 2021 | - | - | - | 30.1 | 23.9 | 20.3 | - | - | - |
| APFNet | AAAI 2022 | - | - | - | 40.3 | 32.4 | 29.1 | - | - | - |
| DMCNet | TNNLS 2022 | - | - | - | 35.1 | 27.7 | 25.7 | - | - | - |
| HMFT | CVPR 2022 | - | - | - | - | - | - | 44.5 | 41.5 | 35.7 |
| ToMP | CVPR 2022 | - | - | - | 46.3 | 41.4 | 36.0 | - | - | - |
| OSTrack | ECCV 2022 | 45.6 | 40.4 | 33.5 | 59.2 | 53.8 | 46.7 | - | - | - |
| Baseline (Single-modal) | ECCV 2022 | - | - | - | - | - | - | 45.4 | 41.7 | 35.6 |
| Baseline (Multi-modal) | ECCV 2022 | - | - | - | - | - | - | 48.6 | 45.3 | 38.3 |
| SeqTrackv2 | CVPR 2023 | - | - | - | - | - | - | 48.3 | 45.2 | 37.5 |
| TBSI | CVPR 2023 | 53.1 | 45.7 | 37.6 | 60.3 | 55.2 | 47.7 | 52.2 | 48.5 | 41.4 |
| ViPT | CVPR 2023 | 53.4 | 47.7 | 39.7 | 55.2 | 51.1 | 44.2 | 52.1 | 48.6 | 41.3 |
| SDSTrack | CVPR 2024 | 46.8 | 41.8 | 34.5 | 57.6 | 52.5 | 45.3 | 50.0 | 46.3 | 39.7 |
| UnTrack | CVPR 2024 | 54.1 | 47.9 | 39.9 | 56.5 | 51.5 | 44.7 | 53.3 | 48.8 | 41.7 |
| BAT | AAAI 2024 | 44.5 | 39.7 | 32.8 | 60.5 | 55.1 | 47.7 | 49.6 | 45.9 | 39.5 |
| GMMT | AAAI 2024 | 51.0 | 44.1 | 36.2 | 58.4 | 53.3 | 45.7 | - | - | - |
| NAT | CISE 2024 | - | - | - | 58.1 | 52.3 | 44.8 | - | - | - |
| AFter | TIP 2025 | 42.5 | 35.5 | 28.4 | 57.5 | 52.3 | 44.8 | - | - | - |
| SUTrack | AAAI 2025 | 49.5 | 40.9 | 33.5 | 57.4 | 52.5 | 45.0 | 54.7 | 49.6 | 42.6 |
| CAFormer | AAAI 2025 | 46.5 | 41.9 | 34.3 | 59.0 | 53.8 | 46.7 | 52.7 | 48.8 | 41.6 |
| AINet | AAAI 2025 | 57.3 | 50.4 | 41.1 | 61.4 | 55.7 | 48.3 | - | - | - |
| STTrack | AAAI 2025 | - | - | - | - | - | - | 53.6 | 49.6 | 42.2 |
| **SFCATrack** | **AAAI 2026** | - | - | - | **60.7** | **55.1** | **47.9** | **57.3** | **51.9** | **44.6** |
| **PMATrack** | **CVPR 2026** | **62.7** | **55.9** | **45.8** | **64.4** | **58.7** | **50.6** | - | - | - |
| **PMRL (Under Review)** | **Under Review** | **70.6** | **61.0** | **49.6** | **71.5** | **66.1** | **55.4** | **65.3** | **59.5** | **50.1** |


---

### ⭐ MUART244

| Tracker | Publication | PR ↑ | NPR ↑ | SR ↑ |
|--------|-------------|------|-------|------|
| OSTrack | ECCV 2022 | 45.6 | 40.4 | 33.5 |
| TBSI | CVPR 2023 | 53.1 | 45.7 | 37.6 |
| ViPT | CVPR 2023 | 53.4 | 47.7 | 39.7 |
| SDSTrack | CVPR 2024 | 46.8 | 41.8 | 34.5 |
| UnTrack | CVPR 2024 | 54.1 | 47.9 | 39.9 |
| BAT | AAAI 2024 | 44.5 | 39.7 | 32.8 |
| GMMT | AAAI 2024 | 51.0 | 44.1 | 36.2 |
| AFter | TIP 2025 | 42.5 | 35.5 | 28.4 |
| SUTrack | AAAI 2025 | 49.5 | 40.9 | 33.5 |
| CAFormer | AAAI 2025 | 46.5 | 41.9 | 34.3 |
| AINet | AAAI 2025 | 57.3 | 50.4 | 41.1 |
| **PMATrack** | **CVPR 2026** | **62.7** | **55.9** | **45.8** |
| **PMRL (Under Review)** | **Under Review** | **70.6** | **61.0** | **49.6** |

---

### ⭐ LasHeR-Unaligned

| Tracker | Publication | PR ↑ | NPR ↑ | SR ↑ | FPS ↑ |
|--------|-------------|------|-------|------|-------|
| MANet | ICCVW 2019 | 32.9 | 26.6 | 24.1 | 1 |
| MaCNet | Sensors 2020 | 38.4 | 30.7 | 27.0 | 0.8 |
| CAT | ECCV 2020 | 36.3 | 29.9 | 25.3 | 20 |
| FANet | TIV 2021 | 32.8 | 26.6 | 22.7 | 19 |
| ADRNet | IJCV 2021 | 34.5 | 29.2 | 23.8 | 25 |
| MANet++ | TIP 2021 | 30.1 | 23.9 | 20.3 | 25.4 |
| APFNet | AAAI 2022 | 40.3 | 32.4 | 29.1 | 1.3 |
| DMCNet | TNNLS 2022 | 35.1 | 27.7 | 25.7 | 2.3 |
| ToMP | CVPR 2022 | 46.3 | 41.4 | 36.0 | 34 |
| OSTrack | ECCV 2022 | 59.2 | 53.8 | 46.7 | 44.4 |
| TBSI | CVPR 2023 | 60.3 | 55.2 | 47.7 | 36.2 |
| ViPT | CVPR 2023 | 55.2 | 51.1 | 44.2 | 24.8 |
| SDSTrack | CVPR 2024 | 57.6 | 52.5 | 45.3 | 20.9 |
| UnTrack | CVPR 2024 | 56.5 | 51.5 | 44.7 | - |
| BAT | AAAI 2024 | 60.5 | 55.1 | 47.7 | - |
| GMMT | AAAI 2024 | 58.4 | 53.3 | 45.7 | - |
| AFter | TIP 2025 | 57.5 | 52.3 | 44.8 | 23.0 |
| SUTrack | AAAI 2025 | 57.4 | 52.5 | 45.0 | 55 |
| CAFormer | AAAI 2025 | 59.0 | 53.8 | 46.7 | 86.3 |
| AINet | AAAI 2025 | 61.4 | 55.7 | 48.3 | 38.1 |
| NAT | CISE 2024 | 58.1 | 52.3 | 44.8 | 19 |
| **SFCATrack** | **AAAI 2026** | **60.7** | **55.1** | **47.9** | - |
| **PMATrack** | **CVPR 2026** | **64.4** | **58.7** | **50.6** | **28.0** |
| **PMRL (Under Review)** | **Under Review** | **71.5** | **66.1** | **55.4** | **20.4** |

---

### ⭐ LUART

| Tracker | Publication | PR ↑ | NPR ↑ | SR ↑ |
|--------|-------------|------|-------|------|
| mfDiMP | ICCVW 2019 | 41.6 | 40.1 | 33.5 |
| CAT | ECCV 2020 | 42.8 | 39.8 | 34.4 |
| ADRNet | IJCV 2021 | 44.6 | 43.1 | 33.0 |
| HMFT | CVPR 2022 | 44.5 | 41.5 | 35.7 |
| SeqTrackv2 | CVPR 2023 | 48.3 | 45.2 | 37.5 |
| ViPT | CVPR 2023 | 52.1 | 48.6 | 41.3 |
| TBSI | CVPR 2023 | 52.2 | 48.5 | 41.4 |
| BAT | AAAI 2024 | 49.6 | 45.9 | 39.5 |
| SDSTrack | CVPR 2024 | 50.0 | 46.3 | 39.7 |
| UnTrack | CVPR 2024 | 53.3 | 48.8 | 41.7 |
| CAFormer | AAAI 2025 | 52.7 | 48.8 | 41.6 |
| STTrack | AAAI 2025 | 53.6 | 49.6 | 42.2 |
| SUTrack | AAAI 2025 | 54.7 | 49.6 | 42.6 |
| Baseline (Single-modal) | ECCV 2022 | 45.4 | 41.7 | 35.6 |
| Baseline (Multi-modal) | ECCV 2022 | 48.6 | 45.3 | 38.3 |
| **SFCATrack** | **AAAI 2026** | **57.3** | **51.9** | **44.6** |
| **PMRL (Under Review)** | **Under Review** | **65.3** | **59.5** | **50.1** |

---

## 💻 Open-source Trackers

We organize open-source trackers according to their alignment strategy and indicate whether each method is trained and optimized **end-to-end**.

> ⭐ **PMRL is currently our only end-to-end UA-RGBT tracker.**  
> The other trackers follow **multi-stage** alignment–tracking pipelines.

### 1. Early-stage Alignment Tracker

Trackers that perform cross-modal alignment before or at the early feature extraction stage.

| Tracker     | Venue     | End-to-End | Code                                                                           | Status         |
| ----------- | --------- | ---------- | ------------------------------------------------------------------------------ | -------------- |
| SFCATrack   | AAAI 2026 | ❌ Multi-stage | [Link](https://github.com/NOP1224/Unaligned_RGBT_Tracking/tree/main/SFCATrack) | ✅ Released     |
| Coming soon | —         | — | —                                                                              | 🚧 Coming Soon |

### 2. Middle-stage Alignment Tracker

Trackers that perform alignment during feature interaction, fusion, or representation learning.

| Tracker     | Venue     | End-to-End | Code                                                                          | Status         |
| ----------- | --------- | ---------- | ----------------------------------------------------------------------------- | -------------- |
| PMATrack    | CVPR 2026 | ❌ Multi-stage | [Link](https://github.com/NOP1224/Unaligned_RGBT_Tracking/tree/main/PMATrack) | ✅ Released     |
|  PMRL (PMATrack Extension) | **Under Review** | **✅ End-to-End** | [Link](https://github.com/NOP1224/Unaligned_RGBT_Tracking/tree/main/PMRL) | **✅ Code Released** |
| Coming soon | —         | — | —                                                                             | 🚧 Coming Soon |

### 3. Post-stage Alignment Tracker

Trackers that defer cross-modal alignment to the late stage of the tracking pipeline rather than aligning modalities before or during feature interaction.

**PHGTrack** is our upcoming **LoRAT-based post-stage alignment tracker** for unaligned RGBT tracking. The implementation and detailed method description will be released soon.

| Tracker  | Backbone | Venue | End-to-End | Code | Status         |
| -------- | -------- | ----- | ---------- | ---- | -------------- |
| PHGTrack | LoRAT    | —     | ❌ Multi-stage | —    | 🚧 Coming Soon |

### 4. Efficient Alignment Tracker

Trackers designed for efficient unaligned RGBT tracking with reduced computation or faster inference.

| Tracker     | Venue | End-to-End | Code | Status         |
| ----------- | ----- | ---------- | ---- | -------------- |
| Coming soon | —     | — | —    | 🚧 Coming Soon |

### 5. Reliable Alignment Tracker

| Tracker     | Venue | End-to-End | Code | Status         |
| ----------- | ----- | ---------- | ---- | -------------- |
| Coming soon | —     | — | —    | 🚧 Coming Soon |


### 5. Alignment-free Tracker

| Tracker     | Venue | End-to-End | Code | Status         |
| ----------- | ----- | ---------- | ---- | -------------- |
| Coming soon | —     | — | —    | 🚧 Coming Soon |


---

## 📚 Citation

If you find this repository or the LUART dataset useful for your research,  
please consider citing our AAAI 2026 paper:

```
@inproceedings{jin2026progressive,
    author    = {Jin, Jiandong and Li, Chenglong and Feng, Hao and Lu, Andong and Huang, Lili and Tang, Jin},
    title     = {Progressive Multi-cue Alignment for Unaligned RGBT Tracking},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
    year      = {2026},
    pages     = {35207-35216}
}

@inproceedings{xiao2026unaligned,
  title={Unaligned UAV RGBT Tracking: A Largescale Benchmark and a Novel Approach},
  author={Xiao, Yun and Wang, Yuhang and Jin, Jiandong and Zhang, Wankang and Li, Chenglong},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  volume={40},
  number={13},
  pages={11014--11022},
  year={2026}
}

@article{li2021lasher,
  title={LasHeR: A large-scale high-diversity benchmark for RGBT tracking},
  author={Li, Chenglong and Xue, Wanlin and Jia, Yaqing and Qu, Zhichen and Luo, Bin and Tang, Jin and Sun, Dengdi},
  journal={IEEE Transactions on Image Processing},
  volume={31},
  pages={392--404},
  year={2021},
  publisher={IEEE}
}
```

