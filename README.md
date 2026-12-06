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

Colab'deki çalıştırmanın sonuçları depoda: grafikler `sekiller/`, metrikler `sonuclar/` klasöründe
(`karsilastirma.csv` bütün modelleri bir arada gösterir).

Ortak kod `ortak.py` içinde. Bölme sonucu `bolme.csv` dosyasında, bütün defterler aynı bölmeyi kullanır.

## Uygulama

`uygulama.py`, 03'te eğitilen `modeller/cnn_optuna.keras` modeliyle çalışan bir Streamlit uygulaması. BT görüntüsü
yüklenince (ya da `ornek_bt/` klasöründeki örneklerden biri seçilince) tahmini, dört sınıfın olasılıklarını ve
modelin karar verirken baktığı bölgeleri gösteren Grad-CAM ısı haritasını gösterir. Görünüm ayarları
`.streamlit/config.toml` içinde. Model dosyası depoda yok; Drive'daki
`modeller/cnn_optuna.keras` dosyası proje klasöründeki `modeller/` klasörüne konmalı.

```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\streamlit run uygulama.py
```

Veri seti depoda yok. Zip dosyasını `veri.zip` adıyla proje klasörüne koyun.
Colab'de çalıştırma adımları ve veriyle ilgili kararlar `NOTLAR.md` dosyasında.
