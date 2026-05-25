# Bilingual Speech Emotion Recognition System

A multi-task deep learning system that classifies speech into six emotion categories while simultaneously detecting language (English vs. Urdu).

## Overview

Given a short audio clip (3 to 5 seconds), the system predicts the speaker's emotion (calm, happy, sad, stressed, excited, or angry) and identifies whether they are speaking English or Urdu. Both tasks share a single CNN backbone with two separate output heads, trained end-to-end.

## Dataset

We built our own dataset from scratch. No existing SER dataset was used.

Audio was crowdsourced through [DataForge](https://dataforge-pk.vercel.app), a custom web platform that lets participants self-report their mood and record a short clip in their browser. All submissions were anonymous.

| | English | Urdu | Total |
|---|---|---|---|
| angry | 31 | 40 | 71 |
| calm | 51 | 46 | 97 |
| excited | 40 | 21 | 61 |
| happy | 49 | 52 | 101 |
| sad | 38 | 53 | 91 |
| stressed | 37 | 46 | 83 |
| **Total** | **246** | **258** | **504** |

After augmentation (pitch shift, time stretch, Gaussian noise), the dataset expands to **1,908 samples** with 318 per class.

## Models

Three architectures were trained, each at three learning rates, giving 9 models total.

| Architecture | Type | Layers Unfrozen |
|---|---|---|
| Custom CNN | From scratch | n/a |
| MobileNetV2 | Transfer learning | Last 30 |
| ResNet50 | Transfer learning | Last 60 |

All models take 224x224 RGB Mel spectrogram images as input.

**Best model: ResNet50 (lr=5e-4)** with 26.3% emotion accuracy and 67.1% language accuracy on the test set. The emotion numbers look modest, but this is a 6-class problem on a small real-world dataset where random chance sits at 16.7%.

## Pipeline

```
raw .webm recordings
    format conversion + normalization (pydub, ffmpeg)
    silence trimming + augmentation
    Mel spectrogram extraction (librosa, 224x224 RGB)
    model training (TensorFlow/Keras)
    dual-output prediction
```

Five independent modules handle each stage:

```
preprocess.py       format conversion, normalization, silence trimming
augment.py          pitch shift, time stretch, noise injection
metadata.py         builds processed_metadata.xlsx
eda.py              exploratory analysis and plots
features.py         Mel spectrogram extraction to .npy arrays
main.ipynb          orchestrates the full pipeline
train_model.ipynb   model training and evaluation
```

## Training Setup

| Parameter | Value |
|---|---|
| Optimizer | Adam |
| Emotion loss | sparse categorical cross-entropy (weight 1.0) |
| Language loss | binary cross-entropy (weight 0.1) |
| Batch size | 32 |
| Max epochs | 50 |
| Early stopping | patience 10, restores best weights |
| Split | 70/15/15, augmentation-aware |

Augmented files are always assigned to the same partition as their source clip to prevent data leakage.

## Running the Project

The project runs in Google Colab with a GPU runtime.

1. Upload the project folder to Google Drive
2. Open `main.ipynb` for the full preprocessing pipeline
3. Open `train_model.ipynb` for model training
4. Run the last cell to launch the interactive predictor — it loads the best saved model automatically, no retraining needed. 

Note: You will have to run the pipeline first then the training notebook as github does'nt allow >100 mbs to be pushed to the repo.

The predictor accepts a `.wav` or `.webm` file path, or live microphone input via the built-in `record_and_predict` interface.

## Limitations and Next Steps

Current accuracy is mainly bottlenecked by dataset size. The most promising directions forward are collecting more original data (particularly for Urdu/excited, which had only 21 samples), applying SpecAugment (frequency and time masking), switching to a lighter backbone like EfficientNet-B0 which handles small datasets better than ResNet50, and running k-fold cross-validation for more reliable estimates.
