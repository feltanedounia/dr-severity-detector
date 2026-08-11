# Diabetic Retinopathy Severity Detector

AI-powered app that analyzes retinal fundus photos and predicts diabetic retinopathy severity, with Grad-CAM explainability showing which regions of the eye drove the prediction.

Built for the UnivaBio hackathon (Theme: Technology for Human Health).

## Problem

Diabetic retinopathy is a leading cause of preventable blindness, especially among people with diabetes. Early detection dramatically improves outcomes, but access to specialist screening is limited in many areas. This project explores whether a CNN trained on retinal fundus images can help flag severity early and explain its reasoning.

## What It Does

- User uploads a retinal fundus photo.
- Model predicts severity stage: None, Mild, Moderate, Severe, or Proliferative DR.
- Grad-CAM heatmap overlay shows which regions of the retina most influenced the prediction.
- Plain-language explanation of what the predicted stage means and general next-step guidance.
- Clear disclaimer: this is an educational/screening-support tool, not a diagnostic device — always consult an ophthalmologist.

## Dataset

[APTOS 2019 Blindness Detection](https://www.kaggle.com/c/aptos2019-blindness-detection) (Kaggle) — ~3,700 labeled retinal fundus images, 5-class severity labels.

## Tech Stack

- **Model:** PyTorch, transfer learning (EfficientNet-B0 / ResNet18 pretrained on ImageNet, fine-tuned on APTOS)
- **Explainability:** `pytorch-grad-cam`
- **App:** Streamlit
- **Training environment:** Google Colab (GPU)

## Project Structure

```
dr-severity-detector/
├── data/               # dataset (not committed — see data/README.md)
├── notebooks/          # exploration, training, evaluation notebooks
├── src/                # reusable python modules (data loading, model, training loop, gradcam)
├── models/             # saved model weights (or download instructions if too large for git)
├── app/                # Streamlit app code
├── assets/             # sample images, screenshots, demo gifs for README/submission
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup

```bash
git clone <your-repo-url>
cd dr-severity-detector
pip install -r requirements.txt
```

Download the APTOS dataset from Kaggle and place it in `data/` (see `data/README.md` for the exact layout expected by the code).

## Training

```bash
python src/train.py --config configs/default.yaml
```
(or run `notebooks/02_train_model.ipynb` in Colab for GPU access)

## Running the App

```bash
streamlit run app/app.py
```

## Results

_(Fill in after training: accuracy, quadratic weighted kappa, per-class F1, confusion matrix screenshot.)_

## Limitations

_(Fill in honestly: dataset size/diversity, generalization to different camera types, not a certified diagnostic tool, etc.)_

## Author

doun — UnivaBio Hackathon submission
