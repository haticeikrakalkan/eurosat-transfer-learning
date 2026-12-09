# EuroSAT Satellite Image Classification (Transfer Learning)

A transfer learning project that classifies satellite images into 10 land-cover classes using ResNet18 pretrained on ImageNet.

## Results

| Model | Val Accuracy | Val Loss | Test Accuracy | Test Loss |
|---|---|---|---|---|
| Feature extraction (v1) | 92.11% | 0.2245 | not measured | not measured |
| Fine-tuning (v2) | **97.46%** | **0.0761** | **96.52%** | **0.0909** |

The test set was used only once, for the selected final model (v2): 2606 / 2700 correct.

## Deployed API

The final model (v2) is served as a web API built with FastAPI, packaged with Docker, tested with pytest and GitHub Actions CI, and deployed on Render:

- **Live demo:** https://eurosat-api-cxs0.onrender.com
- **Source code:** [eurosat-api](https://github.com/haticeikrakalkan/eurosat-api)

## Data

- Source: [nielsr/eurosat-demo](https://huggingface.co/datasets/nielsr/eurosat-demo) (Hugging Face)
- 27,000 RGB images, 64x64 pixels, 10 classes
- Stratified split (seed=42): 21,600 train / 2,700 validation / 2,700 test

## Method

- Images were resized to 224x224 and normalized with ImageNet statistics.
- Horizontal and vertical flips (p=0.3) were applied to the training set.
- Batch size 32, loss `CrossEntropyLoss`, optimizer Adam.

| Stage | Trained layers | Trainable parameters | Learning rate | Epochs |
|---|---|---|---|---|
| 1. Feature extraction | `fc` | 5,130 | 1e-3 | 3 |
| 2. Fine-tuning | `layer4` + `fc` | 8,398,858 | 1e-4 | 3 |

## Training Curves

![Training and validation curves](training_curves.png)

## Test Set Analysis

![Confusion matrix](confusion_matrix.png)

| Class | Accuracy | Correct / Total |
|---|---|---|
| Forest | 99.67% | 299 / 300 |
| SeaLake | 99.33% | 298 / 300 |
| Industrial | 98.40% | 246 / 250 |
| Residential | 97.33% | 292 / 300 |
| AnnualCrop | 96.67% | 290 / 300 |
| River | 96.00% | 240 / 250 |
| Highway | 95.20% | 238 / 250 |
| Pasture | 95.00% | 190 / 200 |
| PermanentCrop | 94.80% | 237 / 250 |
| HerbaceousVegetation | 92.00% | 276 / 300 |

Most frequently confused class pairs (sum of errors in both directions):

- HerbaceousVegetation and PermanentCrop: 15
- Highway and River: 13
- HerbaceousVegetation and Pasture: 11

## Notebooks

- `01_resnet18_feature_extraction.ipynb`: data preparation and feature extraction
- `02_resnet18_finetuning.ipynb`: fine-tuning, test evaluation and plots

## Notes

- The notebooks were run on Kaggle with a T4 GPU.
- The seed of the data split is fixed (42), but the training seed is not; results may differ slightly when retraining.
- The model weights (`.pth`) are not stored in this repository. The v2 weights are published as a release asset in the [eurosat-api](https://github.com/haticeikrakalkan/eurosat-api/releases) repository.

## Next Steps

- Add a model registry or experiment tracking (for example MLflow)
- Retrain with a fixed training seed and compare runs
