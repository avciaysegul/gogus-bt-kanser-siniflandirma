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

`sunucu.py`, 03'te eğitilen `modeller/cnn_optuna.keras` modeliyle çalışan operatör ekranını açar. Arayüz `web/`
klasöründe (HTML, CSS, JavaScript); internet gerekmez.

### İlk kurulum (bir kez)

Python 3.13 gerekir (proje bu sürümle denendi; TensorFlow her Python sürümünü desteklemez).

1. Depoyu klonlayın ve klasörüne girin:

   ```
   git clone https://github.com/avciaysegul/gogus-bt-kanser-siniflandirma.git
   cd gogus-bt-kanser-siniflandirma
   ```

2. Model dosyasını indirin. Model (53 MB) depoda değil, sürüm ekinde duruyor:
   [cnn_optuna.keras](https://github.com/avciaysegul/gogus-bt-kanser-siniflandirma/releases/download/model-v1/cnn_optuna.keras).
   Proje klasöründe `modeller` adında bir klasör açıp dosyayı içine koyun: `modeller/cnn_optuna.keras`.
   GitHub CLI kuruluysa tek komutla da indirilebilir:

   ```
   gh release download model-v1 -D modeller
   ```

3. Kütüphaneleri kurun:

   Windows:

   ```
   python -m venv .venv
   .venv\Scripts\pip install -r requirements.txt
   ```

   macOS / Linux:

   ```
   python3 -m venv .venv
   .venv/bin/pip install -r requirements.txt
   ```

### Çalıştırma

Ekranı açmak için terminale bir şey yazmak gerekmez:

- **Windows:** proje klasöründeki `baslat.bat` dosyasına çift tıklayın. Model yüklenirken ekran tarayıcıda
  kendiliğinden açılır (http://127.0.0.1:8000). Açılan siyah pencere açık kaldıkça ekran çalışır; kapatınca durur.
  Ekran zaten açıksa yeniden çift tıklamak yalnızca tarayıcıyı açar.
- **VS Code:** soldaki "Çalıştır ve Hata Ayıkla" panelinde "Operatör ekranını aç" seçiliyken yeşil ▶ düğmesine
  basın (ya da Ctrl+F5). Durdurmak için üstteki kırmızı kare düğmesi.

Terminalden açmak isterseniz: `.venv\Scripts\python sunucu.py` (macOS / Linux: `.venv/bin/python sunucu.py`;
tarayıcıyı açmasın diye `--tarayicisiz`). Ekran http://127.0.0.1:8000 adresinde açılır.

İki ekran var:

- **İnceleme:** PNG ya da JPG BT kesitleri sürüklenir ya da "Görüntü ekle" ile seçilir (`ornek_bt/` klasöründeki
  test görüntüleri "Örnek görüntüleri ekle" ile eklenir). Model görüntüleri sırayla inceler. Her görüntü için
  tahmin, dört sınıfın skorları ve modelin odağı gösterilir. Odak, Grad-CAM haritasından (28×28 ızgara) çıkarılır
  ve sarı kesikli bir çizgiyle çevrilir; tümörün yeri ya da sınırı değildir. Klasik ısı haritası da seçilebilir. Skoru uyarı eşiğinin altında kalan ve Normal çıkan kararlar "Uzman kontrolü gerekli" diye
  işaretlenir. Sonuçlar CSV olarak indirilebilir (Türkçe Excel biçiminde).
- **Model bilgisi:** Metrikler, classification report, karmaşıklık matrisi, ROC eğrileri, altı modelin
  karşılaştırması, modelin odağının ölçümü, mimari, Optuna araması ve veri bölmesi.

`harita_olcumu.py` modelin odağını doğrulama ve test kümelerinde ölçer (odak kararı gerçekten taşıyor mu, akciğerin
içine düşüyor mu) ve odak sınırını doğrulama kümesinden seçer. Sonuç `sonuclar/harita_olcumu.json` dosyasında;
sunucu sınırı buradan okur. CPU'da yaklaşık yarım saat sürer.

Uyarı eşiği açılışta doğrulama kümesinden seçilir; bunun için veri setinin `veri/Data/` klasörüne açılmış olması
gerekir. Veri yoksa eşik %60 alınır ve model bilgisi ekranındaki sınıf bazında sonuçlar gösterilmez.

Testler: `.venv\Scripts\python -m unittest discover -s tests`

`uygulama.py` projenin ilk, basit Streamlit uygulamasıdır (`.venv\Scripts\streamlit run uygulama.py`).

Veri seti depoda yok. Zip dosyasını `veri.zip` adıyla proje klasörüne koyun.
Colab'de çalıştırma adımları ve veriyle ilgili kararlar `NOTLAR.md` dosyasında.
