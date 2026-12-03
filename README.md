# EuroSAT Uydu Görüntüsü Sınıflandırma (Transfer Learning)

ImageNet ağırlıklı ResNet18 ile uydu görüntülerini 10 arazi sınıfına ayıran bir transfer learning projesi.

## Sonuçlar

| Model | Val Accuracy | Val Loss | Test Accuracy | Test Loss |
|---|---|---|---|---|
| Feature extraction (v1) | %92,11 | 0,2245 | ölçülmedi | ölçülmedi |
| Fine-tuning (v2) | **%97,46** | **0,0761** | **%96,52** | **0,0909** |

Test seti yalnızca seçilen final model (v2) için, bir kez kullanıldı (2606 / 2700 doğru).

## Veri

- Kaynak: [nielsr/eurosat-demo](https://huggingface.co/datasets/nielsr/eurosat-demo) (Hugging Face)
- 27.000 RGB görüntü, 64x64 piksel, 10 sınıf
- Stratified bölme (seed=42): 21.600 train / 2.700 validation / 2.700 test

## Yöntem

- Görüntüler 224x224 boyutuna getirildi ve ImageNet istatistikleriyle normalize edildi.
- Eğitim setinde yatay ve dikey flip (p=0.3) uygulandı.
- Batch size 32, loss `CrossEntropyLoss`, optimizer Adam.

| Aşama | Eğitilen katmanlar | Eğitilebilir parametre | Learning rate | Epoch |
|---|---|---|---|---|
| 1. Feature extraction | `fc` | 5.130 | 1e-3 | 3 |
| 2. Fine-tuning | `layer4` + `fc` | 8.398.858 | 1e-4 | 3 |

## Eğitim Grafikleri

![Eğitim ve validation eğrileri](training_curves.png)

## Test Seti Analizi

![Confusion matrix](confusion_matrix.png)

| Sınıf | Doğruluk | Doğru / Toplam |
|---|---|---|
| Forest | %99,67 | 299 / 300 |
| SeaLake | %99,33 | 298 / 300 |
| Industrial | %98,40 | 246 / 250 |
| Residential | %97,33 | 292 / 300 |
| AnnualCrop | %96,67 | 290 / 300 |
| River | %96,00 | 240 / 250 |
| Highway | %95,20 | 238 / 250 |
| Pasture | %95,00 | 190 / 200 |
| PermanentCrop | %94,80 | 237 / 250 |
| HerbaceousVegetation | %92,00 | 276 / 300 |

En sık karışan sınıf çiftleri (iki yöndeki hataların toplamı):

- HerbaceousVegetation ve PermanentCrop: 15
- Highway ve River: 13
- HerbaceousVegetation ve Pasture: 11

## Notebook'lar

- `01_resnet18_feature_extraction.ipynb`: veri hazırlığı ve feature extraction
- `02_resnet18_finetuning.ipynb`: fine-tuning, test ölçümü ve grafikler

## Notlar

- Notebook'lar Kaggle üzerinde T4 GPU ile çalıştırıldı.
- Veri bölmesinin seed'i sabit (42), eğitim seed'i sabitlenmedi; yeniden eğitimde sonuçlar biraz farklı çıkabilir.
- Model ağırlıkları (`.pth`) repoya eklenmedi.

## Sıradaki Adımlar

- Modeli FastAPI ile servis etmek
- Docker ile paketlemek
