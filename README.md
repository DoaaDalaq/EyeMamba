# EyeMamba

Official TensorFlow implementation of **EyeMamba**, a domain-generalized diabetic retinopathy (DR) grading model that combines a convolutional backbone (EfficientNet) with a bidirectional, Mamba-inspired state-space module (BSSM).

> **Status:** this repository currently contains the source code only. The experiment configuration files and the trained model weights will be released upon publication.

## Method

<img width="700" height="700" alt="BSSM" src="https://github.com/user-attachments/assets/5de73a96-b936-4a05-8ddf-7b4348b75956" />

Diabetic retinopathy (DR) screening from fundus images is a cornerstone application of medical imaging, yet deploying DR classifiers across hospitals, cameras, and acquisition protocols remains hindered by domain shift. Models trained on curated datasets often overfit to acquisition-related biases, particularly camera/device differences and illumination–color variability, leading to degraded performance when evaluated on unseen domains. Moreover, severe class imbalance and over-confident predictions further impair robustness and calibration under distribution shift. To address these challenges, this work proposes EyeMamba, a problem-oriented domain-generalization framework that couples a convolutional foundation with a lightweight bidirectional state-space integration module tailored for DR grading. EyeMamba first enforces domain-invariant input structure through deterministic retinal region isolation and illumination stabilization, reducing reliance on peripheral acquisition cues and mitigating inter-device photometric variability. It then leverages a convolutional backbone to capture local lesion morphology while introducing a bidirectional state-space block that aggregates long-range spatial evidence across the feature lattice with stable per-channel dynamics. This mechanism improves global context reasoning for diffuse DR patterns with reduced ordering bias via forward–backward scanning without the quadratic cost of the attention mechanism. Finally, EyeMamba strengthens optimization under imbalance and noisy inter-domain labeling by combining an effective class reweighting technique with a label-smoothed hybrid focal–cross-entropy objective. The proposed model is evaluated on eight benchmark datasets using two evaluation protocols, domain generalization and single-domain generalization, and achieves state-of-the-art performance under both settings.

## Repository structure

```
train.py            # training with leave-one-domain-out evaluation on the held-out target domain
evaluate.py         # evaluates a trained model on a test list
src/
  config.py         # YAML configuration loading
  data.py           # preprocessing (retina cropping, resizing, CLAHE) and augmentation
  model.py          # EyeMamba: backbone, BSSM (forward/backward), VMamba-style SS2D block, grading head
  losses.py         # focal + label-smoothed cross-entropy with effective-number class weights
  metrics.py        # AUC (macro one-vs-one), macro F1, accuracy
  scheduler.py      # warm-up + cosine learning-rate schedule
tools/
  posthoc.py        # test-time augmentation (horizontal flip) for a trained run
  benchmark.py      # parameter count and inference throughput
```

## Requirements

Python 3.10, TensorFlow 2.15 and TensorFlow Addons 0.23 (see `requirements.txt`; the exact environment used for the experiments is listed in `environment_lock.txt`). A CUDA-capable GPU is required for training.

```bash
pip install -r requirements.txt
```

## Data

The experiments use public DR datasets (APTOS, DeepDR, FGADR, IDRiD, Messidor-2, RLDR, Messidor-1, and EyePACS), which must be downloaded from their original sources. Training, validation, and test images are passed to the code as text lists (one image path and grade per line), referenced from the configuration file. The target domain is used neither for training nor for model selection.

## Usage

```bash
# train (and evaluate on the held-out target domain)
python train.py --config <config.yaml>

# evaluate a trained model
python evaluate.py --config <config.yaml> --weights <weights.h5>

# test-time augmentation for a finished run
python tools/posthoc.py --run runs/<run_name>

# parameter count and inference throughput
python tools/benchmark.py --config <config.yaml>
```

## License

This project is released under the MIT License (see `LICENSE`).

## Citation

The citation will be added upon publication.
