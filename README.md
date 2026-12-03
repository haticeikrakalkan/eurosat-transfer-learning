# EuroSAT Land Use Classification with Transfer Learning

Classifying satellite images into 10 land use / land cover classes by fine-tuning a pretrained ResNet18 (PyTorch).

## Dataset

- **EuroSAT** (Sentinel-2 satellite images): 27,000 RGB images, 64x64 px, 10 classes
  (AnnualCrop, Forest, HerbaceousVegetation, Highway, Industrial, Pasture, PermanentCrop, Residential, River, SeaLake)
- Loaded from Hugging Face: `nielsr/eurosat-demo` (a copy of the original dataset)
- Original source: Helber et al., *EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification*, IEEE JSTARS, 2019
- License: see the original EuroSAT repository

## Method

- **Split:** 80% train / 10% validation / 10% test (21,600 / 2,700 / 2,700), stratified by class, `seed=42`
- **Preprocessing:** resize to 224x224, ImageNet mean/std normalization
- **Augmentation (train only):** random horizontal and vertical flips (p=0.3)
- **Model:** ResNet18 pretrained on ImageNet, final layer replaced with a 10-class linear layer
- **Training:** Adam (lr=0.001), CrossEntropyLoss, batch size 32, GPU (Kaggle)
- The test set is kept untouched until the final evaluation.

## Results

| Experiment | Trainable params | Epochs | Val accuracy |
|---|---|---|---|
| Feature extraction (backbone frozen) | 5,130 | 3 | 0.9211 |
| Fine-tuning (last block unfrozen) | TBD | TBD | TBD |

Final test accuracy: TBD

## Notebooks

- `01_resnet18_feature_extraction.ipynb`: data pipeline, model setup, training loop, first results

## Next Steps

- Fine-tune `layer4` with a low learning rate and compare with feature extraction
- Evaluate on the test set (confusion matrix, per-class accuracy)
- Serve the model with FastAPI

## Tech Stack

Python, PyTorch, torchvision, Hugging Face Datasets, torchinfo
