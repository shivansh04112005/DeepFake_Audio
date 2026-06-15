# 🎙️ Deepfake Audio Detection

## MARS Open Projects 2026

### Machine Learning | Deep Learning | Audio Processing

## Overview

Advancements in generative AI have enabled the creation of highly realistic synthetic speech capable of impersonation, fraud, misinformation, and social engineering attacks. Detecting AI-generated audio has therefore become an increasingly important cybersecurity and AI challenge.

This project presents an end-to-end Deepfake Audio Detection system capable of classifying speech recordings as either:

* ✅ Genuine (Human)
* 🤖 Deepfake (AI-Generated)

The system combines deep learning with advanced audio feature engineering to learn subtle spectral and temporal artifacts commonly introduced by modern voice synthesis and voice conversion systems.

---

# Key Features

* Deep learning based audio classification
* CNN + BiLSTM hybrid architecture
* Mel-Spectrogram and MFCC feature extraction
* Audio preprocessing and normalization
* Single audio prediction
* Batch inference from CSV
* Interactive Streamlit web application
* Confidence score generation
* Audio visualization
* Performance evaluation
* Modular training and inference pipeline

---

# Problem Statement

The objective is to develop a robust machine learning system capable of distinguishing genuine human speech from AI-generated deepfake audio.

The model should generalize well to unseen recordings while maintaining high accuracy and balanced performance across both classes.

---

# Dataset

## Primary Dataset

**Fake-or-Real Dataset**

https://www.kaggle.com/datasets/mohammedabdeldayem/the-fake-or-real-dataset

## Supplementary Dataset

**ASVspoof 2019**

https://www.asvspoof.org/index2019.html

Expected dataset structure:

```
data/
└── for-norm/
    ├── training/
    │   ├── real/
    │   └── fake/
    └── testing/
        ├── real/
        └── fake/
```

---

# System Pipeline

```
Audio Input
     │
     ▼
Audio Preprocessing
     │
     ▼
Feature Extraction
(Mel + MFCC Δ + MFCC ΔΔ)
     │
     ▼
CNN Feature Encoder
     │
     ▼
BiLSTM Temporal Modeling
     │
     ▼
Classification Head
     │
     ▼
Prediction
     │
     ▼
Confidence Score
```

---

# Audio Preprocessing

The input audio undergoes several preprocessing steps:

* Resampling to 16 kHz
* Mono conversion
* Fixed-length clipping
* Padding or trimming
* Normalization

---

# Feature Extraction

The model constructs a three-channel representation:

### Channel 1

Mel-Spectrogram

Captures spectral energy distribution.

### Channel 2

MFCC Delta

Captures temporal changes in speech.

### Channel 3

MFCC Delta-Delta

Captures acceleration patterns and dynamic speech characteristics.

These features are combined into a unified tensor representation.

---

# Model Architecture

## CNN Encoder

Learns local spectral and temporal patterns from audio representations.

Multiple convolutional blocks extract hierarchical features.

---

## BiLSTM Layer

Captures long-range temporal dependencies and speech dynamics.

Helps identify inconsistencies commonly found in synthetic speech.

---

## Classification Head

Fully connected layers produce probabilities for:

* Genuine
* Deepfake

Softmax outputs provide confidence scores.

---

# Training Strategy

## Optimizer

AdamW

## Learning Rate Scheduler

Cosine Annealing

## Data Augmentation

* Frequency masking
* Time masking
* Random noise injection

## Class Imbalance Handling

Weighted Cross Entropy Loss

---

# Evaluation Metrics

The model is evaluated using:

* Overall Accuracy
* Macro F1 Score
* Equal Error Rate (EER)
* Per-Class Accuracy
* Confusion Matrix

Performance reports are automatically generated after training.

---

# Project Structure

```
deepfake_audio_detector/

├── notebook.ipynb
├── train_pipeline.py
├── predict.py
├── app.py
├── requirements.txt
├── models/
├── data/
└── outputs/
```

---

# Streamlit Web Application

The web interface allows users to:

## Single Audio Prediction

Upload an audio file and obtain:

* Prediction
* Confidence score
* Waveform visualization
* Spectrogram visualization

---

## Batch Prediction

Upload CSV containing multiple audio files.

Generate predictions automatically.

Export results.

---

# Installation

Clone the repository:

```bash
git clone <repository-url>
cd deepfake_audio_detector
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

# Training

Train the model:

```bash
python train_pipeline.py --data_root data/for-norm --epochs 30
```

---

# Run Streamlit Application

```bash
streamlit run app.py
```

---

# Single Audio Prediction

```bash
python predict.py --input sample.wav --model models/deepfake_detector.pt
```

---

# Batch Prediction

```bash
python predict.py --csv files.csv --output outputs/predictions.csv
```

---

# Outputs

The project generates:

* Trained model
* Performance report
* Prediction CSV
* Training curves
* Evaluation plots
* Streamlit predictions

---

# Technologies Used

* Python
* PyTorch
* Librosa
* NumPy
* Pandas
* Scikit-learn
* Streamlit
* Matplotlib
* SciPy

---

# Future Improvements

Potential extensions include:

* Transformer-based architectures
* Self-supervised audio embeddings
* Cross-dataset generalization
* Explainable AI for audio decisions
* Real-time microphone detection
* Multi-language support

---

# Applications

* Voice authentication
* Financial fraud prevention
* Media verification
* Cybersecurity
* Call center security
* Digital forensics
* Social media content moderation

---

# Repository Contents

✔ Reproducible notebook

✔ Standalone training pipeline

✔ Inference script

✔ Interactive Streamlit application

✔ Performance evaluation

✔ Model checkpoint generation

✔ Batch prediction support

✔ Documentation

---

# Author

Developed as part of the **MARS Open Projects 2026** initiative for advancing robust AI-based deepfake audio detection systems.

---

## License

This project is intended for educational and research purposes.
