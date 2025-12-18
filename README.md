# RSNA Bone Age Regression using EfficientNet-B3

## Overview
This project implements a deep learning–based regression system to predict **bone age (in months)** from pediatric hand X-ray images using the **RSNA Bone Age dataset**. The model leverages **transfer learning with EfficientNet-B3**, advanced image preprocessing, and robust training strategies to achieve accurate predictions.

The project follows real-world machine learning practices and is suitable for **ML / Deep Learning internship portfolios**.

---

## Key Features
- End-to-end **PyTorch** training pipeline
- **EfficientNet-B3** with ImageNet pretraining
- **CLAHE (Contrast Limited Adaptive Histogram Equalization)** for bone contrast enhancement
- Extensive **data augmentation**
- **Gender-specific models** (male and female)
- Optimized training using **AdamW**, learning-rate scheduling, and gradient clipping
- Evaluation using **MAE, RMSE, and R²** metrics

---

## Dataset
- **Source:** RSNA Pediatric Bone Age Dataset (Kaggle)
- **Input:** Hand X-ray images (.png)
- **Target:** Bone age (continuous value in months)
- **Data Split:**
  - 70% Training
  - 15% Validation
  - 15% Testing
- Models are trained separately for **male** and **female** subjects.

---

## Model Architecture
- **Backbone:** EfficientNet-B3 (pretrained on ImageNet)
- **Regression Head:**
  - Fully connected layers
  - SiLU (Swish) activation
  - Dropout regularization
- **Loss Function:** Mean Absolute Error (L1 Loss)

---

## Image Preprocessing & Augmentation

### Preprocessing
- Grayscale conversion
- CLAHE for contrast enhancement
- Conversion back to RGB for CNN compatibility

### Data Augmentation (Training Only)
- Random affine transformations (rotation, translation, scaling)
- Horizontal flipping
- Brightness and contrast jitter

### Normalization
- ImageNet mean and standard deviation

---

## Training Configuration
- **Image Size:** 384 × 384
- **Batch Size:** 16
- **Optimizer:** AdamW
- **Learning Rate:** 2e-4
- **Epochs:** 35
- **Scheduler:** ReduceLROnPlateau
- **Gradient Clipping:** Max norm = 1.0

---

## Evaluation Metrics
Model performance is evaluated using:
- **MAE (Mean Absolute Error)**
- **RMSE (Root Mean Squared Error)**
- **R² Score**




