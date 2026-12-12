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

Bir defter bitince "Çalışma zamanı → Çalışma zamanının bağlantısını kes ve sil" ile oturumu kapatın;
ücretsiz Colab'de aynı anda tek GPU oturumu açık kalabiliyor.

03 uzun sürer (arama en fazla 75 dakika, sonra son eğitim). Bağlantı koparsa defteri yeniden çalıştırın,
arama `optuna.db` sayesinde kaldığı yerden devam eder.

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
3. Gruplar büyükten küçüğe dolaşılıp her grup, o sınıf için hedef oranına göre en boş kalan parçaya
   (eğitim %70, doğrulama %10, test %20) konuldu. Böylece sınıf oranları korunuyor ve bir grup yalnızca
   bir parçada oluyor. Eşit boyuttaki grupların sırası sabit tohumla (42) karıştırıldı.
   İlk denemede scikit-learn `StratifiedGroupKFold` kullanıldı ama Colab'deki sürüm farklı bölme üretti
   (oranlar %71,5 / %9,6 / %18,9 oldu). Kendi yöntemimiz kütüphane sürümünden etkilenmiyor; pandas 2.2 ve
   3.1 ile aynı sonucu verdiği denendi.
4. Sonuç `bolme.csv` dosyasında. Bütün defterler aynı bölmeyi kullanır.

Temizlikten sonra 846 görüntü kaldı (723 grup, bunların 71'i birden fazla görüntülü):

| Sınıf | Eğitim | Doğrulama | Test | Toplam |
|---|---|---|---|---|
| adenocarcinoma | 237 | 33 | 67 | 337 |
| large.cell.carcinoma | 131 | 18 | 37 | 186 |
| normal | 47 | 6 | 13 | 66 |
| squamous.cell.carcinoma | 181 | 25 | 51 | 257 |
| **Toplam** | 596 (%70,4) | 82 (%9,7) | 168 (%19,9) | 846 |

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
- **BatchNormalization momentum = 0.9:** İlk Colab eğitiminde (Keras varsayılanı 0.99) doğrulama doğruluğu
  13 epoch boyunca 0,305'te sabit kaldı; model her görüntüye "squamous" diyordu. Aynı eğitimde BN eğitim
  modunda çalıştırılınca doğrulama doğruluğu 0,41–0,54 çıkıyordu, yani model öğreniyor ama tahmin modu
  bozuktu. Sebep: tahminde kullanılan hareketli ortalama/varyans her adımda %1 güncelleniyor, epoch başına
  yalnızca 19 adım var ve başlangıç varyansı (1) uzun süre etkisini koruyor. 0.9 ile 3. epoch'ta tahmin
  modunda doğrulama doğruluğu 0,55'e çıktı.
- **Hiperparametre araması (03):** Optuna, TPE örnekleyici (Bayesian optimizasyon), 25 deneme, deneme başına
  en fazla 40 epoch. Yedi hiperparametre aranıyor: learning rate, batch size, optimizer, dropout, kernel
  size, filtre sayısı, dense nöron. Puan: doğrulama kaybının en düşük değeri. Accuracy yerine kaybı
  seçtik, çünkü 82 görüntülük doğrulama kümesinde accuracy bir görüntüyle 1,2 puan oynuyor; kayıp
  olasılıkları da hesaba kattığı için daha az gürültülü. Test verisi aramada kullanılmıyor.
  Kötü denemeler MedianPruner ile 10. epoch'tan sonra kesiliyor.
- **Arama sonucu (5 Ara 2026, Colab T4):** 25 deneme planlandı; 75 dakikalık süre sınırında 19 denemede
  durdu (17 tamamlandı, 2 erken kesildi). En iyi deneme 11: val_loss 0,726, learning rate 0,0019,
  batch 32, Adam, dropout 0,2, kernel 5×5, ilk blok 64 filtre, dense katmanda 256 nöron
  (`sonuclar/cnn_optuna_parametreler.json`). İlk üç denemenin hepsi Adam, dropout 0,2, 5×5 kernel ve 64 filtre kullanıyor; elle seçtiğimiz
  ayar 32 filtre ve 3×3 kernel idi. Son eğitim 56. epoch'ta Colab GPU kotası dolduğu için kesildi; bu
  yüzden 03'e `ARAMAYA_DEVAM = False` ayarı eklendi, yeniden çalıştırınca arama tekrarlanmadan yalnızca
  son eğitim yapılıyor.
- **Optuna ayarlarıyla son eğitim (6 Ara 2026, Colab T4):** Arama tekrarlanmadan yalnızca son eğitim yapıldı.
  Elle seçilen ayarlara (02) göre her metrik yükseldi:

  | Model | Train acc | Val acc | Test acc | Balanced acc | MCC | F1 (macro) | ROC AUC |
  |---|---|---|---|---|---|---|---|
  | cnn (02) | 0,659 | 0,646 | 0,649 | 0,717 | 0,514 | 0,652 | 0,877 |
  | cnn_optuna (03) | 0,866 | 0,829 | 0,851 | 0,882 | 0,791 | 0,839 | 0,960 |

  Eğitim, doğrulama ve test doğrulukları birbirine yakın, belirgin aşırı öğrenme yok. Test kümesinde
  sınıf başına recall: adenocarcinoma 54/67, large cell 31/37, normal 13/13, squamous 45/51. 02'deki
  en zayıf sınıf olan squamous 0,35'ten 0,88'e çıktı. Zayıf nokta: 8 kanserli görüntü "normal" tahmin
  edildi (normal precision 13/21). Sınıf ağırlığı normal sınıfını öne çıkarıyor; tıbbi açıdan kanseri
  kaçırmak en kötü hata olduğu için raporda belirtilmeli. En karışan sınıf adenocarcinoma (ROC AUC 0,908);
  diğerleri 0,95'in üstünde.
- **Transfer learning (04):** ResNet50V2, DenseNet121, EfficientNetB0, MobileNetV2 (ImageNet ağırlıkları).
  Belgeye göre optimize edilmiyorlar: gövde donduruldu, üstüne yalnızca GAP → Dropout 0.3 → Dense(4)
  eklendi. Eğitim düzeni 02 ile aynı (Adam 0.001, batch 32, 100 epoch, sabır 20, sınıf ağırlıkları) ki
  karşılaştırma adil olsun. Her modelin ImageNet ölçeklemesi modelin içine katman olarak eklendi; VGG16 ve
  ResNet50 gibi kanal sırasını BGR'ye çeviren modeller bu yüzden seçilmedi. Uygulamaya konacak model test
  değil doğrulama doğruluğuna göre seçiliyor.
- **Bütün modellerin sonuçları (6 Ara 2026, Colab T4):**

  | Model | Train acc | Val acc | Test acc | Balanced acc | MCC | F1 (macro) | ROC AUC |
  |---|---|---|---|---|---|---|---|
  | cnn (02) | 0,659 | 0,646 | 0,649 | 0,717 | 0,514 | 0,652 | 0,877 |
  | cnn_optuna (03) | 0,866 | **0,829** | **0,851** | **0,882** | **0,791** | **0,839** | **0,960** |
  | resnet50v2 | 0,851 | 0,793 | 0,714 | 0,759 | 0,590 | 0,736 | 0,917 |
  | densenet121 | 0,826 | 0,707 | 0,696 | 0,760 | 0,570 | 0,723 | 0,904 |
  | efficientnetb0 | 0,842 | 0,744 | 0,786 | 0,837 | 0,700 | 0,834 | 0,942 |
  | mobilenetv2 | 0,916 | 0,756 | 0,774 | 0,806 | 0,674 | 0,805 | 0,939 |

  Uygulama için doğrulama doğruluğu en yüksek model seçildi: **cnn_optuna**. Test sonuçlarında da en iyisi.
  Transfer learning modellerinin geride kalmasının nedenleri: gövdeleri ImageNet'teki doğal fotoğraflarla
  eğitildi ve donduruldu (belgeye göre optimize edilmiyorlar, ince ayar yapılmadı); BT kesitleri bu
  görüntülere benzemiyor. Bizim CNN'imiz ise doğrudan bu veriyle eğitildi ve ayarları Optuna ile seçildi.
  Hazır modeller arasında en iyisi EfficientNetB0 (en az parametreli olanlardan biri). MobileNetV2'de eğitim
  (0,916) ile test (0,774) arasındaki fark en büyük, ezberlemeye en yatkın olan o. ResNet50V2 doğrulamada
  hazır modellerin en iyisi ama testte sondan ikinci: 82 görüntülük doğrulama kümesi küçük olduğu için
  doğrulama sonuçları gürültülü, raporda belirtilmeli.
- **Uygulama:** Operatör ekranı (`sunucu.py` + `web/`), bilgisayarda internetsiz çalışan yerel web uygulaması.
  İlk sürüm Streamlit'ti (`uygulama.py`); iş listesi, görüntüleyici ve rapor yan yana olsun diye kendi arayüzümüze
  geçtik. Model: cnn_optuna. Görüntü eğitimdekiyle aynı fonksiyonla (`ortak.goruntu_hazirla`) hazırlanıyor;
  16 bit PNG'ler 8 bite indiriliyor, EXIF ile döndürülmüş JPG'ler düzeltiliyor, sıradan dosyalara dokunulmuyor.
  Uzman kontrolü uyarısı iki durumda çıkıyor: skor eşiğin altındaysa (eşik doğrulama kümesinden seçiliyor:
  üstündeki kararların en az %90'ı doğru olan en küçük eşik, 0,60) ve karar Normal ise (testte 21 Normal kararının
  8'i aslında kanserli görüntüydü). Grad-CAM son evrişim bloğunun çıktısından, son MaxPooling'den önce alınıyor
  (28×28; ilk sürümde MaxPooling'den sonra 14×14'tü). Ekranda hastane yazılımlarındaki gibi görüntü boyanmıyor,
  "modelin odağı" (haritada en yüksek değerin en az yarısı olan alan) sarı kesikli çizgiyle çevriliyor; kesikli,
  çünkü kesin bir sınır değil. Normal kararda odak çizilmiyor, klasik ısı haritası ayrıca seçilebiliyor. Odak tümör
  sınırı değil, model segmentasyon için eğitilmedi ve veri setinde tümörün yeri işaretli değil.
- **Odağın ölçümü (`harita_olcumu.py`):** Tümörün yeri bilinmediği için iki şey ölçüldü. (1) Odak
  bulanıklaştırılınca skor testte ortalama 0,175 düşüyor, aynı büyüklükte rastgele alanda 0,034; görüntülerin
  %85'inde odak rastgele alandan etkili. Yani odak kararı gerçekten taşıyor. (2) Odağın ortalama ancak yarısı
  akciğerin içinde (akciğer Otsu eşiklemesiyle bulundu, mediasten dahil değil). Ama odağı akciğer dışında kalan
  kararların doğruluğu diğerleriyle aynı (testte 0,852 ve 0,850), bu yüzden uyarı kuralı yapılmadı; odak akciğere
  kırpılmadı da, çünkü bu modelin gerçekte baktığı yeri gizlerdi. Odak sınırı doğrulama kümesinden seçildi:
  birim alan başına fazladan skor düşüşü en yüksek olan sınır 0,5. Geliştirme önerisi: modeli yalnızca akciğer
  bölgesi kırpılmış görüntülerle eğitmek. Grad-CAM XLA ile derleniyor: derlenmeden bu bilgisayarın CPU'sunda bir görüntü 190 saniye, derlenince
  0,3–1,5 saniye sürdü. Sunumda kolaylık olsun diye test kümesinden 8 örnek görüntü düğmeyle eklenebiliyor;
  örneklerde tahminin doğru olup olmadığı da yazıyor. Drive'dan indirilen modelin yerelde de doğrulama 0,8293,
  test 0,8512 verdiği kontrol edildi.
- **Early Stopping sabrı 20:** Doğrulama kümesi küçük olduğu için kayıp çok oynuyor; 12 epoch'luk sabırla
  eğitim, model öğrenmeden kesiliyordu.
