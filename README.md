# Spiking Neural Network-Based Speech Enhancement

> **Energy-efficient speech denoising via ANN → SNN conversion of a Deep Complex U-Net (DCUNet), achieving 97.1% intelligibility retention at ~9.7× theoretical energy savings on the Microsoft DNS Challenge dataset.**

---

## Table of Contents

- [Overview](#overview)
- [Key Results](#key-results)
- [Project Structure](#project-structure)
- [Architecture](#architecture)
- [Phase 1 — ANN Training (DCUNet)](#phase-1--ann-training-dcunet)
- [Phase 2 — ANN → SNN Conversion](#phase-2--ann--snn-conversion)
- [Phase 3 — SNN Fine-Tuning](#phase-3--snn-fine-tuning)
- [Dataset](#dataset)
- [Visualizations](#visualizations)
- [Getting Started](#getting-started)
- [Technologies](#technologies)
- [Citation](#citation)

---

## Overview

This project explores converting a conventional Artificial Neural Network (ANN) for speech enhancement into a **Spiking Neural Network (SNN)** that can run on neuromorphic hardware with drastically lower energy consumption. The work is organized in three phases:

| Phase | Goal | Approach |
|-------|------|----------|
| **Phase 1** | Train a strong ANN baseline | DCUNet with magnitude masking, dual loss (mag MSE + SI-SDR) |
| **Phase 2** | Convert ANN → SNN (zero training) | Weight transfer + P95 threshold calibration + rate coding |
| **Phase 3** | Fine-tune SNN with surrogate gradients | ATan surrogate, compressed magnitude MSE, NaN-safe training |

The core idea: non-firing spiking neurons consume ≈ 0 energy on neuromorphic chips. With a mean firing rate of ~10.3%, roughly 90% of multiply-accumulate operations are skipped, yielding a **~9.7× theoretical energy reduction**.

---

## Key Results

| Model | PESQ ↑ | STOI ↑ | SI-SDR (dB) ↑ | Energy |
|-------|--------|--------|----------------|--------|
| **ANN (Phase 1)** | 2.252 | 0.802 | 16.99 | 1× (baseline) |
| **SNN T=32 (Phase 2)** | 1.932 | 0.774 | 12.28 | **~9.7× saving** |
| **SNN Fine-Tuned (Phase 3)** | 1.790 | 0.765 | 12.99 | **~9.7× saving** |

**Highlights:**
- **97.1% STOI retention** — near-lossless intelligibility after ANN → SNN conversion
- **83.6% PESQ retention** — good perceptual quality at T=32 timesteps
- **+0.71 dB SI-SDR gain** from surrogate gradient fine-tuning (Phase 3)
- **~3.5M parameters** — lightweight U-Net architecture

---

## Project Structure

```
├── Phase1-DCUNET.ipynb              # Phase 1: ANN training (DCUNet, DDP, 2× GPU)
├── Phase2-snnconversion.ipynb       # Phase 2: ANN → SNN conversion & evaluation
├── Phase3_SNN_Finetune.ipynb        # Phase 3: SNN fine-tuning with surrogate gradients
│
├── Phase-1-training-log.csv         # Epoch-level metrics (50 epochs)
├── Phase-2-SNN-performance-across-T.csv  # SNN quality vs timesteps T∈{4,8,16,32,64}
├── Phase-3-Model-Performance-Comparision.csv  # Final ANN vs SNN comparison
│
├── DNS_Dataset_Breakdown_v2.html    # Interactive dataset composition visualization
├── Phase1_ANN_DCUNet.html           # Phase 1 architecture & training pipeline
├── Phase2_SNN_Conversion_green.html # Phase 2 conversion pipeline & results
├── Phase3_SNN_FineTuning.html       # Phase 3 fine-tuning strategy & outcomes
├── SNN_System_Flow.html             # End-to-end 3-phase system flow diagram
│
├── Images/
│   ├── Clean.png                    # Clean speech log-magnitude spectrogram
│   ├── Noisy.png                    # Noisy speech log-magnitude spectrogram
│   ├── DCUNET.png                   # ANN (DCUNet) enhanced spectrogram
│   ├── DCuNETLM.png                 # ANN enhanced log-magnitude spectrogram
│   ├── SNNPREFT.png                 # SNN pre-finetune enhanced spectrogram
│   ├── SNNPREFTLM.png              # SNN pre-finetune log-magnitude spectrogram
│   ├── SNNPOSTFT.png                # SNN post-finetune enhanced spectrogram
│   ├── SNNPOSTFTLM.png             # SNN post-finetune log-magnitude spectrogram
│   ├── Phase-1-metrics.png          # Phase 1 training curves
│   ├── Phase-2-spike_rates-t-32.png # Phase 2 spike rate analysis
│   └── Phase-3-spike_rates_post_ft.png  # Phase 3 post-FT spike rates
│
└── README.md
```

---

## Architecture

### DCUNet (Deep Complex U-Net)

The model operates on STFT magnitude spectrograms and predicts a soft mask $\hat{M} \in [0, 1]$:

$$\hat{S}_{\text{enhanced}} = \hat{M} \cdot |S_{\text{noisy}}| \cdot e^{j\phi_{\text{noisy}}}$$

```
Input: log(1 + |STFT|) — shape (B, 1, 257, T)
│
├── Encoder                          ├── Decoder
│   enc1: Conv→GNorm→ReLU  (1→32)   │   dec5: Deconv→GNorm→ReLU (512→256) + skip
│   enc2: Conv→GNorm→ReLU  (32→64)  │   dec4: Deconv→GNorm→ReLU (512→128) + skip
│   enc3: Conv→GNorm→ReLU  (64→128) │   dec3: Deconv→GNorm→ReLU (256→64)  + skip
│   enc4: Conv→GNorm→ReLU  (128→256)│   dec2: Deconv→GNorm→ReLU (128→32)  + skip
│   enc5: Conv→GNorm→ReLU  (256→512)│   dec1: ConvTranspose2d   (64→1)
│                                     │
└── Bottleneck (512 channels) ───────┘
│
Output: sigmoid(out) → mask M̂ ∈ [0, 1]
```

### SNN Variant (SpikingDCUNet)

Each `ReLU` is replaced with a `ScaledIFNode` (Integrate-and-Fire neuron):

$$V_{t+1} = V_t + x_t \quad;\quad \text{if } V_t \geq \theta: \text{spike} = 1,\; V_t \leftarrow V_t - \theta$$

**Rate-coded inference:** Present static input for $T$ timesteps, accumulate spike-driven outputs:

$$\hat{M} = \sigma\left(\frac{1}{T}\sum_{t=1}^{T} f_{\text{SNN}}(x)\right)$$

---

## Phase 1 — ANN Training (DCUNet)

> 📓 **Notebook:** `Phase1-DCUNET.ipynb` &nbsp;|&nbsp; 📊 **Visualization:** [`Phase1_ANN_DCUNet.html`](Phase1_ANN_DCUNet.html)

**Objective:** Train a high-quality ANN baseline for magnitude-mask speech enhancement.

**Training Configuration:**

| Parameter | Value |
|-----------|-------|
| Optimizer | AdamW (lr=3e-4, weight_decay=1e-2) |
| Scheduler | OneCycleLR (max_lr=1e-3) |
| Loss | 0.5 × Compressed Mag MSE ($c=0.3$) + 1.0 × SI-SDR |
| Batch Size | 16/GPU × 2 GPUs (DDP) |
| Epochs | 50 (early stopping patience=10) |
| Grad Clip | max_norm=5.0 |
| Mixed Precision | Enabled (GradScaler) |

**Training Progression:**

| Epoch | Loss | PESQ | STOI | SI-SDR (dB) |
|-------|------|------|------|-------------|
| 1 | −11.25 | 1.721 | 0.767 | 12.13 |
| 10 | −15.15 | 1.994 | 0.786 | 15.30 |
| 20 | −16.16 | 2.119 | 0.795 | 16.15 |
| 30 | −16.63 | 2.194 | 0.800 | 16.55 |
| **46 ★** | **−16.89** | **2.252** | **0.802** | **16.99** |

Best checkpoint saved at epoch 46.

### Training Curves

![Phase 1 Training Metrics](Images/Phase-1-metrics.png)

---

## Phase 2 — ANN → SNN Conversion

> 📓 **Notebook:** `Phase2-snnconversion.ipynb` &nbsp;|&nbsp; 📊 **Visualization:** [`Phase2_SNN_Conversion_green.html`](Phase2_SNN_Conversion_green.html)

**Objective:** Convert the trained ANN into an equivalent SNN — **zero retraining**.

### Conversion Pipeline

1. **Load ANN weights** — copy all Conv/Deconv parameters directly
2. **P95 threshold calibration** — hook ReLU activations over 50 batches, compute 95th percentile per layer
3. **Replace activation** — each ReLU → `ScaledIFNode(v_threshold=θ_layer)`
4. **Auto-tune thresholds** — target 2–20% mean firing rate per layer
5. **Rate-coded evaluation** — repeat static input for $T$ timesteps

### Performance vs. Timesteps

| Model | T | PESQ | STOI | SI-SDR (dB) | Inference Time |
|-------|---|------|------|-------------|----------------|
| ANN | 1 | 2.312 | 0.797 | 17.17 | 128.9 s |
| SNN | 4 | 1.403 | 0.667 | 4.71 | 132.7 s |
| SNN | 8 | 1.629 | 0.723 | 7.66 | 144.6 s |
| SNN | 16 | 1.858 | 0.761 | 10.75 | 177.4 s |
| **SNN** | **32 ★** | **1.932** | **0.774** | **12.28** | **253.9 s** |
| SNN | 64 | 1.895 | 0.777 | 12.56 | 410.3 s |

**T=32** is the optimal trade-off. Beyond T=64, quality saturates while compute scales linearly.

### Spike Rate Analysis (T=32)

| Layer | Firing Rate | Layer | Firing Rate |
|-------|------------|-------|------------|
| enc1 | 10.8% | dec5 | 8.2% |
| enc2 | 23.6% | dec4 | 7.5% |
| enc3 | 6.1% | dec3 | 9.4% |
| enc4 | 4.2% | dec2 | 13.1% |
| enc5 | 3.5% | **Mean** | **10.3%** |

> **~9.7× energy saving** — at 10.3% mean firing rate, ~90% of MACs are skipped on neuromorphic hardware.

### Spike Rates (T=32)

![Phase 2 Spike Rates](Images/Phase-2-spike_rates-t-32.png)

---

## Phase 3 — SNN Fine-Tuning

> 📓 **Notebook:** `Phase3_SNN_Finetune.ipynb` &nbsp;|&nbsp; 📊 **Visualization:** [`Phase3_SNN_FineTuning.html`](Phase3_SNN_FineTuning.html)

**Objective:** Improve SNN quality via learnable surrogate gradient backpropagation.

### The NaN Problem & Solution

| Version | Loss | Result |
|---------|------|--------|
| **v1 (Failed)** | SI-SDR (requires ISTFT backprop through T-step unrolled graph) | Gradient explosion → NaN at epoch 1 |
| **v2 (Adopted)** | Compressed Magnitude MSE only (frequency domain, no ISTFT) | Stable training across 25 epochs |

### Training Configuration

| Parameter | Value |
|-----------|-------|
| Loss | Compressed Mag MSE: $\text{MSE}(|S|^{0.3}, |S_{\text{clean}}|^{0.3})$ |
| Surrogate Gradient | ATan (smooth for stable backprop) |
| T (train / eval) | 4 / 32 |
| Optimizer | AdamW (lr=3e-5, weight_decay=1e-4) |
| Batch Size | 4 (eff. 8 with grad accum) |
| Warmup | 3 epochs linear |
| Schedule | CosineAnnealingLR after warmup |
| Grad Clip | max_norm=1.0 |
| Epochs | 25 (early stopping patience=7) |

### Results

| Checkpoint | PESQ | STOI | SI-SDR (dB) |
|-----------|------|------|-------------|
| Pre-Finetune (Phase 2) | 1.932 | 0.774 | 12.28 |
| Epoch 5 | 1.829 | 0.766 | 13.25 |
| Epoch 10 | 1.793 | 0.763 | 12.98 |
| Epoch 15 | 1.794 | 0.763 | 12.91 |
| Epoch 20 | 1.799 | 0.764 | 12.94 |
| **Epoch 25 (Final)** | **1.790** | **0.765** | **12.99** |

**Key Findings:**
- ✅ **SI-SDR improved +0.71 dB** — validates training objective (waveform fidelity)
- ⚠️ **PESQ decreased −0.142** — magnitude MSE ≠ perceptual quality (loss-metric mismatch)
- 💡 **Future work:** Multi-resolution STFT loss or learned perceptual proxy (DNSMOS/UTMOS)

### Post Fine-Tuning Spike Rates

![Phase 3 Spike Rates](Images/Phase-3-spike_rates_post_ft.png)

---

## Dataset

> 📊 **Visualization:** [`DNS_Dataset_Breakdown_v2.html`](DNS_Dataset_Breakdown_v2.html)

**Microsoft DNS Challenge** — 25 GB subset (~5% of the full DNS5 corpus)

| Component | Size | Files | Description |
|-----------|------|-------|-------------|
| Clean Speech (Read) | 16.0 GB | 7,200 | English read speech from DNS5 |
| Noise Recordings | 3.5 GB | 1,969 | 150+ noise types (urban, nature, machine, etc.) |
| Room Impulse Responses | 3.0 GB | 60,000 | Simulated RIRs (OpenSLR26) |
| Emotional Speech | 1.5 GB | ~7,440 | CREMA-D corpus (91 actors, 6 emotions) |
| VocalSet | 974 MB | 3,530 | 20 professional singers, 10.1 hours |

**Data Pipeline:**
- Audio: 16 kHz, mono, 2-second segments
- On-the-fly mixing: clean + noise at SNR ∈ {0, 5, 10, 15, 20} dB
- 30% probability of RIR convolution
- Random gain augmentation [0.3, 0.9]
- Train: 17,173 samples &nbsp;|&nbsp; Validation: 1,000 samples (seed=42)

**Feature Extraction:**
- STFT: N_FFT=512, hop=256, Hann window
- Input: $F = \log(1 + |S_{\text{noisy}}|)$ — shape (B, 1, 257, T)

---

## Spectrogram Comparison

Visual comparison of speech enhancement quality across models:

### Log-Magnitude Spectrograms

| Clean | Noisy |
|:-----:|:-----:|
| ![Clean](Images/Clean.png) | ![Noisy](Images/Noisy.png) |

| ANN (DCUNet) | SNN Pre-Finetune | SNN Post-Finetune |
|:------------:|:----------------:|:------------------:|
| ![DCUNet LM](Images/DCuNETLM.png) | ![SNN Pre-FT LM](Images/SNNPREFTLM.png) | ![SNN Post-FT LM](Images/SNNPOSTFTLM.png) |

### Enhanced Waveform Spectrograms

| ANN (DCUNet) | SNN Pre-Finetune | SNN Post-Finetune |
|:------------:|:----------------:|:------------------:|
| ![DCUNet](Images/DCUNET.png) | ![SNN Pre-FT](Images/SNNPREFT.png) | ![SNN Post-FT](Images/SNNPOSTFT.png) |

---

## Visualizations

The project includes five interactive HTML visualizations. Open them in any browser:

| File | Description | Preview |
|------|-------------|---------|
| [`DNS_Dataset_Breakdown_v2.html`](DNS_Dataset_Breakdown_v2.html) | Dataset composition — donut chart, bar charts, file counts, train/val split | 🟢 Green theme |
| [`Phase1_ANN_DCUNet.html`](Phase1_ANN_DCUNet.html) | Phase 1 architecture diagram, training pipeline, epoch-by-epoch metrics | 🟢 Dark green theme |
| [`Phase2_SNN_Conversion_green.html`](Phase2_SNN_Conversion_green.html) | ANN→SNN conversion pipeline (8 stages), T-sweep results, energy analysis | 🔵 Blue theme |
| [`Phase3_SNN_FineTuning.html`](Phase3_SNN_FineTuning.html) | Fine-tuning strategy (v1 vs v2), checkpoint table, NaN-safe training details | 🟠 Orange theme |
| [`SNN_System_Flow.html`](SNN_System_Flow.html) | End-to-end 3-phase system flow diagram with parallel architecture comparison | 🎨 Multi-color |

> **Note:** These HTML files are self-contained (no external dependencies) and render correctly when opened directly in a browser.

---

## Getting Started

### Prerequisites

```bash
pip install torch torchaudio pesq pystoi spikingjelly matplotlib numpy tqdm
```

### Running the Notebooks

The notebooks are designed to run on **Kaggle** with GPU acceleration.

1. **Phase 1 — Train ANN:**
   ```
   Open Phase1-DCUNET.ipynb on Kaggle (2× T4 GPUs recommended)
   → Outputs: dcunet_best.pth
   ```

2. **Phase 2 — Convert to SNN:**
   ```
   Upload dcunet_best.pth as a Kaggle dataset
   Open Phase2-snnconversion.ipynb
   → Outputs: dcunet_snn.pth
   ```

3. **Phase 3 — Fine-Tune SNN:**
   ```
   Upload dcunet_snn.pth as a Kaggle dataset
   Open Phase3_SNN_Finetune.ipynb
   → Outputs: dcunet_snn_finetuned.pth
   ```

### Dataset Setup

The notebooks expect the DNS dataset uploaded as a Kaggle dataset at:
```
/kaggle/input/datasets/prasannajagannath/dns-read-speech/DNS_Dataset/datasets_fullband/
```

---

## Technologies

| Category | Tools |
|----------|-------|
| **Deep Learning** | PyTorch, torchaudio |
| **SNN Framework** | SpikingJelly (IF neurons, surrogate gradients) |
| **Speech Metrics** | PESQ, STOI, SI-SDR |
| **Training** | DDP (multi-GPU), mixed precision (AMP), gradient accumulation |
| **Visualization** | Matplotlib, custom HTML/CSS/JS dashboards |
| **Hardware** | Kaggle T4 GPUs (Phase 1: 2× DDP, Phase 2–3: 1× GPU) |

---

## Citation

If you use this work, please cite:

```bibtex
@misc{snn-speech-enhancement-2026,
  title   = {Spiking Neural Network-Based Speech Enhancement using Deep Complex U-Net},
  year    = {2026},
  note    = {First SpikingDCUNet benchmark on the Microsoft DNS Challenge dataset}
}
```

---

<p align="center">
  <b>End-to-end system flow:</b> <a href="SNN_System_Flow.html">View interactive diagram →</a>
</p>
