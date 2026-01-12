# Bone Age Assessment with EfficientNet + Sex Embedding

This project implements a **deep learning pipeline for bone age prediction** using **segmented hand X‑ray images** and **sex information** as an auxiliary input. The model is trained with PyTorch and is optimized for accurate regression performance measured in months.

The notebook is designed to be **Kaggle‑ready** and follows best practices for medical imaging workflows, including stratified splits, strong augmentation, and robust evaluation metrics.

---

## 🧠 Key Idea

Bone age estimation benefits from both:

* **Visual features** extracted from hand X‑ray images
* **Biological sex information**, which strongly correlates with skeletal development

This project combines both by:

* Using an **EfficientNet‑B3 backbone** for image feature extraction
* Adding a **learned sex embedding** that is concatenated with image features
* Training a **regression head** to predict bone age in months

---

## 📌 Features

* Pre‑segmented & CLAHE‑enhanced hand X‑ray images
* EfficientNet‑B3 backbone with ImageNet pretrained weights
* Sex embedding (male / female) fused with image features
* Smooth L1 loss tuned for medical regression
* Stratified train/validation/test split
* Automatic learning rate scheduling
* Final evaluation with MAE, RMSE, and R²

---

## 📂 Project Structure

```
seg-model-on-basic.ipynb        # Main training & evaluation notebook
README.md                      # Project documentation
```

---

## ⚙️ Configuration

Key training parameters:

* Image size: **384 × 384**
* Batch size: **16**
* Epochs: **45**
* Optimizer: **AdamW**
* Learning rate: **1.5e‑4**
* Loss: **SmoothL1Loss (β = 6.0)**

The model automatically uses **GPU if available**, otherwise falls back to CPU.

---

## 📊 Dataset

* **Images**: Pre‑segmented PNG hand X‑ray images
* **CSV labels**:

  * `id` → image identifier
  * `boneage` → target value (months)
  * `male` → sex label (0 = female, 1 = male)

Only samples with **available segmented images** are used.

### Data Splits

* **80%** Training
* **10%** Validation
* **10%** Test

Splits are **stratified by sex** to maintain consistent class distribution.

---

## 🔄 Data Augmentation

Applied only to training data:

* Random affine transformations (rotation, translation, scaling)
* Horizontal flip
* Color jitter (brightness & contrast)
* ImageNet normalization

Validation and test data use deterministic preprocessing only.

---

## 🏗️ Model Architecture

1. **EfficientNet‑B3 backbone** (classifier removed)
2. **Sex embedding layer** (2 classes → 64‑dim vector)
3. **Feature concatenation** (image + sex)
4. **Regression head**:

   * Linear → SiLU → Dropout → Linear

The final output is a **single continuous value** representing bone age in months.

---

## 🚀 Training Pipeline

1. Load and filter dataset
2. Stratified train/val/test split
3. Initialize datasets and dataloaders
4. Train model with gradient clipping
5. Monitor validation MAE and R²
6. Reduce learning rate on plateau
7. Save best model checkpoint

---

## 📈 Evaluation Metrics

Final test performance is reported using:

* **MAE (Mean Absolute Error)** – primary metric
* **RMSE (Root Mean Squared Error)**
* **R² Score**

All metrics are computed on the **held‑out test set**.

---

## 💾 Model Checkpoint

The best model (based on validation MAE) is saved as:

```
best_bone_age_model_with_sex_embedding.pth
```

---

## ▶️ How to Run

1. Open the notebook in Kaggle or Jupyter
2. Update dataset paths if needed
3. Run cells sequentially
4. Best model is saved automatically
5. Final test metrics are printed at the end

---
