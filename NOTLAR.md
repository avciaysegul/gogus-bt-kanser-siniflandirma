# Proje notları (Dataset 6, Chest CT-Scan)

Raporda kullanmak için verdiğimiz kararlar ve nedenleri.

## Colab'de çalıştırma

1. Google Drive'da `MyDrive` altına `derin-ogrenme-projesi` klasörü açın. İçine şunları yükleyin:
   `veri.zip`, `ortak.py`, `bolme.csv` ve `.ipynb` defterleri. `veri` klasörünü yüklemeyin, defter
   zip'i Colab'in kendi diskine açıyor (Drive'dan tek tek görüntü okumak çok yavaş).
2. Defteri açın: Drive'da çift tıklayıp "Google Colaboratory ile aç".
3. Çalışma zamanı → Çalışma zamanı türünü değiştir → **T4 GPU**.
4. Çalışma zamanı → Tümünü çalıştır. İlk hücre Drive izni ister.

Sonuçlar Drive'daki proje klasörüne yazılır: `modeller/`, `sekiller/` (rapor için grafikler), `sonuclar/`.

## Veri setindeki sorunlar

Zip'teki hazır bölme (train/valid/test) kullanılmadı. 1000 dosyayı birlikte inceledik:

- 1000 dosyanın 847'si birbirinden farklı. 153 dosya birebir kopya (MD5 aynı), çoğu "- Copy" adlı.
- Kopyaların çoğu normal sınıfında: 215 dosya var ama yalnızca 66 farklı görüntü.
- 22 kopya grubu hem train hem test klasöründe. Hazır bölmeyle test etmek, modelin eğitimde
  gördüğü görüntüyü yeniden sormak demek (proje belgesindeki 2. kurala aykırı).
- `train/large.cell.carcinoma.../l4.png` ile `train/squamous.cell.carcinoma.../sq2.png` aynı dosya ama
  farklı sınıflarda. Hangisinin doğru olduğunu bilemediğimiz için ikisi de çıkarıldı.
- Bazı görüntüler birebir aynı değil ama çok benzer (büyük ihtimalle aynı hastanın art arda kesitleri).
  Bunları algısal özetle (perceptual hash, Hamming uzaklığı ≤ 4) gruplayıp her grubu tek bir parçaya koyduk.

## Yapılan işlem

1. Birebir kopyalardan biri bırakıldı, etiketi çelişen görüntü çıkarıldı.
2. Çok benzer görüntüler aynı gruba alındı.
3. `StratifiedGroupKFold` ile önce %20 test, kalan veriden %10 doğrulama ayrıldı (sınıf oranları korunarak,
   bir grup yalnızca bir parçada).
4. Sonuç `bolme.csv` dosyasında. Bütün defterler aynı bölmeyi kullanır.

Temizlikten sonra 846 görüntü kaldı (723 grup, bunların 71'i birden fazla görüntülü):

| Sınıf | Eğitim | Doğrulama | Test | Toplam |
|---|---|---|---|---|
| adenocarcinoma | 236 | 34 | 67 | 337 |
| large.cell.carcinoma | 130 | 19 | 37 | 186 |
| normal | 44 | 7 | 15 | 66 |
| squamous.cell.carcinoma | 181 | 25 | 51 | 257 |
| **Toplam** | 591 (%69,9) | 85 (%10,0) | 170 (%20,1) | 846 |

Bu yüzden sonuçlarımız internette bu veri seti için verilen sonuçlardan düşük çıkabilir; onlarda test
kümesinde eğitimdeki görüntülerin kopyaları var.

## Diğer seçimler

- **Giriş boyutu 224×224:** Transfer learning modelleri bu boyutta eğitilmiş. Karşılaştırma adil olsun diye
  kendi CNN'imizde de aynı boyutu kullandık.
- **Renk:** Görüntülerin çoğu RGBA kaydedilmiş. Alfa kanalı atılıp 3 kanala (RGB) çevrildi.
- **Veri artırma:** Yalnızca eğitimde. Küçük döndürme, yakınlaştırma, kaydırma ve kontrast. Yatay çevirme
  kullanılmadı, çünkü BT'de sağ ve sol akciğer farklıdır ve sınıf adlarında konum bilgisi var (left lobe).
- **Sınıf dengesizliği:** Normal sınıfında görüntü az. Eğitimde `class_weight` kullanıldı. Metriklerde
  accuracy'nin yanında balanced accuracy ve MCC'ye bakılmalı.
- **Precision, recall, F1:** Macro ortalama (her sınıf eşit ağırlıkta).
