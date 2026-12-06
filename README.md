# Göğüs BT görüntülerinde akciğer kanseri sınıflandırma

DATASET-6 (Chest CT-Scan images).

Dört sınıf: adenocarcinoma, large cell carcinoma, squamous cell carcinoma, normal.

## Defterler

| Defter | İçerik |
|---|---|
| `01_veri_hazirlama.ipynb` | Kopyaların temizlenmesi, %70/10/20 bölme |
| `02_cnn.ipynb` | Kendi CNN modelimiz |
| `03_hiperparametre.ipynb` | Optuna ile hiperparametre araması, en iyi ayarlarla yeniden eğitim |
| `04_transfer_learning.ipynb` | ResNet50V2, DenseNet121, EfficientNetB0, MobileNetV2 ve bütün modellerin karşılaştırması |

Ortak kod `ortak.py` içinde. Bölme sonucu `bolme.csv` dosyasında, bütün defterler aynı bölmeyi kullanır.

Veri seti depoda yok. Zip dosyasını `veri.zip` adıyla proje klasörüne koyun.
Colab'de çalıştırma adımları ve veriyle ilgili kararlar `NOTLAR.md` dosyasında.
