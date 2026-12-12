"""Operatör ekranının sunucusu: modeli çalıştırır, arayüzü (web/ klasörü) sunar.

Çalıştırmak için: python sunucu.py   ->   http://127.0.0.1:8000

Açılışta arka planda:
1. Model yüklenir ve ilk çağrı için derlenir.
2. Model doğrulama ve test kümelerinde çalıştırılır (veri/ klasörü varsa). Uyarı eşiği doğrulama
   kümesinden seçilir; test kümesi yalnızca ekranda gösterilen başarı rakamları için kullanılır.
Arayüz bu sırada "Model yükleniyor" gösterir. İnternet gerekmez.
"""
import base64
import contextlib
import datetime
import hashlib
import io
import json
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import uvicorn
from PIL import Image, ImageOps
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles


class ArayuzDosyalari(StaticFiles):
    """Arayüz dosyaları her açılışta yeniden doğrulanır; güncellenen stil ya da kod eski sürümle karışmaz."""

    def file_response(self, *args, **kwargs):
        yanit = super().file_response(*args, **kwargs)
        yanit.headers["Cache-Control"] = "no-cache"
        return yanit

PROJE = Path(__file__).parent
MODEL_YOLU = PROJE / "modeller" / "cnn_optuna.keras"
VERI_KOKU = PROJE / "veri" / "Data"
SONUCLAR = PROJE / "sonuclar"

SINIFLAR = ["adenocarcinoma", "large.cell.carcinoma", "normal", "squamous.cell.carcinoma"]
SINIF_ADLARI = {
    "adenocarcinoma": "Adenokarsinom",
    "large.cell.carcinoma": "Büyük hücreli karsinom",
    "normal": "Normal",
    "squamous.cell.carcinoma": "Skuamöz hücreli karsinom",
}

# Uyarı eşiği: eşiğin üstündeki kararların doğrulama kümesinde en az bu kadarı doğru olmalı.
HEDEF_KESINLIK = 0.90
ESIK_ADAYLARI = np.round(np.arange(0.50, 0.951, 0.05), 2)
VARSAYILAN_ESIK = 0.60  # veri/ klasörü yoksa
# Modelin odağı: Grad-CAM haritasında en yüksek değerin en az BOLGE_ESIGI katı olan alan kesikli çizgiyle çevrilir.
# Eşik doğrulama kümesinden seçilir (harita_olcumu.py -> sonuclar/harita_olcumu.json); dosya yoksa 0,5.
BOLGE_RENGI = (255, 210, 63)

# Ham veri setiyle ilgili sabit bilgiler (01_veri_hazirlama.ipynb). Model yeniden eğitilse de değişmez.
VERI_TEMIZLIGI = {"zip_dosya": 1000, "birebir_kopya": 153, "celisen_etiket": 1}

# 03_hiperparametre.ipynb'deki arama uzayı ve son eğitim ayarları
ARAMA_UZAYI = [
    {"ad": "Learning rate", "anahtar": "ogrenme_orani", "aranan": "0,0001 – 0,01 (logaritmik ölçek)"},
    {"ad": "Batch size", "anahtar": "batch", "aranan": "16 / 32 / 64"},
    {"ad": "Optimizer", "anahtar": "optimizer", "aranan": "Adam / SGD (momentum 0,9) / RMSprop"},
    {"ad": "Dropout", "anahtar": "dropout", "aranan": "0,2 / 0,3 / 0,5"},
    {"ad": "Kernel size", "anahtar": "cekirdek", "aranan": "3×3 / 5×5"},
    {"ad": "Filtre sayısı (ilk blok)", "anahtar": "filtre", "aranan": "16 / 32 / 64"},
    {"ad": "Dense katman nöronu", "anahtar": "noron", "aranan": "64 / 128 / 256"},
]
EGITIM_AYARLARI = [
    ("Giriş boyutu", "224×224×3. Transfer learning modelleri bu boyutta eğitildiği için karşılaştırma adil olsun diye seçildi."),
    ("Loss", "Sparse categorical cross-entropy"),
    ("Epoch", "En fazla 100"),
    ("Early Stopping", "val_loss izleniyor, sabır 20, en iyi ağırlıklar geri yükleniyor"),
    ("Model Checkpoint", "En düşük val_loss'taki model kaydediliyor"),
    ("ReduceLROnPlateau", "8 epoch iyileşme yoksa learning rate yarıya iniyor"),
    ("Sınıf ağırlıkları", "Normal sınıfı az olduğu için class_weight = balanced"),
    ("Veri artırma", "Yalnızca eğitimde: küçük döndürme, yakınlaştırma, kaydırma, kontrast. Yatay çevirme yok (sağ ve sol akciğer farklı)."),
]


# ---------- Uyarı kuralları (TensorFlow'suz, test edilebilir) ----------

def esik_sec(olasilik, gercek, hedef=HEDEF_KESINLIK, adaylar=ESIK_ADAYLARI):
    """Üstündeki kararların en az `hedef` oranında doğru olduğu en küçük skor eşiği."""
    skor = olasilik.max(axis=1)
    dogru = olasilik.argmax(axis=1) == gercek
    for esik in adaylar:
        secilen = skor >= esik
        if secilen.any() and dogru[secilen].mean() >= hedef:
            return float(esik)
    return float(adaylar[-1])


def kontrol_nedenleri(sinif, skor, esik):
    """Bir kararın neden uzman kontrolüne gönderildiği. Boş liste: kontrol önerilmez."""
    nedenler = []
    if skor < esik:
        nedenler.append("dusuk_skor")
    if sinif == "normal":
        # Yanlış bir Normal kararı kanserin kaçırılması demek; skorla güvenilir biçimde ayrılamıyor.
        nedenler.append("normal")
    return nedenler


def kural_basarisi(olasilik, gercek, esik):
    """Kuralların bir kümedeki etkisi: kaç karar kontrole gidiyor, hataların kaçını yakalıyor."""
    tahmin = olasilik.argmax(axis=1)
    skor = olasilik.max(axis=1)
    kontrol = np.array([bool(kontrol_nedenleri(SINIFLAR[t], s, esik)) for t, s in zip(tahmin, skor)])
    hata = tahmin != gercek
    return {"toplam": int(len(gercek)), "kontrol": int(kontrol.sum()), "hata": int(hata.sum()),
            "yakalanan_hata": int((hata & kontrol).sum()),
            "kontrolsuz_dogruluk": float((~hata[~kontrol]).mean()) if (~kontrol).any() else None}


def sinif_kesinligi(olasilik, gercek):
    """Her sınıf için: model o sınıfı dediğinde kaç kez haklıydı."""
    tahmin = olasilik.argmax(axis=1)
    return {s: {"dogru": int(((tahmin == i) & (gercek == i)).sum()), "toplam": int((tahmin == i).sum())}
            for i, s in enumerate(SINIFLAR)}


def uyari_metinleri(nedenler, skor, kurallar):
    metinler = []
    if "dusuk_skor" in nedenler:
        k = kurallar.get("esik_ustu_dogrulama")
        ek = f" Eşiğin üstündeki kararlarda doğrulama doğruluğu %{k * 100:.0f}." if k else ""
        metinler.append(f"Model kararsız: skor %{skor * 100:.0f}, eşik %{kurallar['esik'] * 100:.0f}.{ek}")
    if "normal" in nedenler:
        k = kurallar.get("kesinlik_test", {}).get("normal")
        if k and k["toplam"]:
            metinler.append(f"Normal kararı kanseri kaçırmış olabilir: testteki {k['toplam']} Normal kararından "
                            f"{k['toplam'] - k['dogru']} tanesi aslında kanserli görüntüydü.")
        else:
            metinler.append("Normal kararı kanseri kaçırmış olabilir; Normal kararları her zaman kontrol edilmeli.")
    return metinler


# ---------- Model (arka planda yüklenir) ----------

class Model:
    def __init__(self):
        self.durum = "yukleniyor"  # yukleniyor | hazir | yok | hata
        self.adim = "Model yükleniyor"
        self.hata = None
        self.model = None
        self.grad_cam = None
        self.kimlik = None
        self.kurallar = {"esik": VARSAYILAN_ESIK, "kaynak": "varsayilan"}
        self.rapor = None
        self.harita_cozunurlugu = None  # Grad-CAM ızgarası, modelden okunur
        self.kilit = threading.Lock()  # TensorFlow çağrıları sırayla

    def yukle(self):
        if not MODEL_YOLU.exists():
            self.durum = "yok"
            return
        try:
            import ortak
            from tensorflow import keras

            self.kimlik = model_kimligi(MODEL_YOLU)
            self.model = keras.models.load_model(MODEL_YOLU)
            self.grad_cam = ortak.grad_cam_hazirla(self.model)
            bos = np.zeros((224, 224, 3), "float32")  # XLA derlemesi ilk görüntüde beklenmesin
            self.model.predict(bos[None], verbose=0)
            self.harita_cozunurlugu = int(self.grad_cam(bos, 0).shape[0])
            bolge_png(np.ones((8, 8), "float32"))  # matplotlib ilk görüntüde yüklenmesin
            if (VERI_KOKU / "test").exists():
                self.adim = "Uyarı eşiği doğrulama kümesinden hesaplanıyor"
                self.degerlendir()
            self.durum = "hazir"
        except Exception as e:  # arayüz hatayı gösterir
            self.durum, self.hata = "hata", str(e)

    def degerlendir(self):
        import ortak
        from sklearn.metrics import classification_report, confusion_matrix

        df = ortak.bolmeyi_oku(PROJE)
        gv, ov = ortak.tahmin_et(self.model, ortak.veri_kumesi(df, VERI_KOKU, "dogrulama"))
        gt, ot = ortak.tahmin_et(self.model, ortak.veri_kumesi(df, VERI_KOKU, "test"))
        esik = esik_sec(ov, gv)
        ust = ov.max(axis=1) >= esik
        self.kurallar = {
            "esik": esik,
            "kaynak": "dogrulama",
            "hedef": HEDEF_KESINLIK,
            "esik_ustu_dogrulama": float((ov.argmax(1) == gv)[ust].mean()),
            "kesinlik_dogrulama": sinif_kesinligi(ov, gv),
            "kesinlik_test": sinif_kesinligi(ot, gt),
            "basari_dogrulama": kural_basarisi(ov, gv, esik),
            "basari_test": kural_basarisi(ot, gt, esik),
        }
        tahmin = ot.argmax(axis=1)
        r = classification_report(gt, tahmin, target_names=SINIFLAR, output_dict=True, zero_division=0)
        alanlar = ("precision", "recall", "f1-score", "support")
        self.rapor = {
            "siniflar": [{"sinif": s, "ad": SINIF_ADLARI[s], **{k: r[s][k] for k in alanlar}} for s in SINIFLAR],
            "ozet": [{"ad": ad, **{k: r[a][k] for k in alanlar}}
                     for ad, a in (("Macro ortalama", "macro avg"), ("Ağırlıklı ortalama", "weighted avg"))],
            "accuracy": r["accuracy"],
            "karmasiklik": confusion_matrix(gt, tahmin).tolist(),
        }

    def tahmin(self, veri: bytes):
        import ortak

        with self.kilit:
            resim = ortak.goruntu_hazirla(veri)
            olasilik = self.model.predict(resim[None], verbose=0)[0]
            cam = self.grad_cam(resim, int(olasilik.argmax()))
        return olasilik, cam


MODEL = Model()


# ---------- Yardımcılar ----------

def model_kimligi(yol):
    """CSV'de ve ekranda hangi model dosyasının kullanıldığı görünsün diye."""
    ozet = hashlib.sha256(yol.read_bytes()).hexdigest()[:12]
    tarih = datetime.datetime.fromtimestamp(yol.stat().st_mtime).strftime("%Y-%m-%d")
    return {"ad": "CNN (Optuna)", "dosya": yol.name, "sha256": ozet, "tarih": tarih}


def json_oku(ad):
    yol = SONUCLAR / f"{ad}.json"
    return json.loads(yol.read_text(encoding="utf-8")) if yol.exists() else None


HARITA_OLCUMU = json_oku("harita_olcumu")
BOLGE_ESIGI = HARITA_OLCUMU["secilen_esik"] if HARITA_OLCUMU else 0.5


def png_adresi(resim):
    tampon = io.BytesIO()
    resim.save(tampon, format="PNG")
    return "data:image/png;base64," + base64.b64encode(tampon.getvalue()).decode()


def haritayi_buyut(cam, genislik, yukseklik):
    harita = Image.fromarray((cam * 255).astype("uint8")).resize((genislik, yukseklik), Image.BICUBIC)
    return np.clip(np.asarray(harita, dtype="float32") / 255, 0, 1)


def isi_haritasi_png(h):
    """Klasik Grad-CAM gösterimi: inferno renkleri, etkisi az bölgeler saydam."""
    from matplotlib import colormaps

    rgba = colormaps["inferno"](h)
    rgba[..., 3] = np.clip(h * 1.15, 0, 1) ** 0.9
    return png_adresi(Image.fromarray((rgba * 255).astype("uint8"), "RGBA"))


def bolge_png(h):
    """Radyoloji yazılımlarındaki gibi: BT kesiti boyanmaz, modelin odağı kesikli bir çizgiyle çevrilir ve çok hafif
    doldurulur. Kesikli çizgi bunun kesin bir sınır değil, yaklaşık bir alan olduğunu anlatır.
    Çizgi kalınlığı görüntü boyutuyla ölçeklenir."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    yukseklik, genislik = h.shape
    if not (h >= BOLGE_ESIGI).any():
        return png_adresi(Image.new("RGBA", (genislik, yukseklik)))
    sekil = Figure(figsize=(genislik / 100, yukseklik / 100), dpi=100)
    sekil.patch.set_alpha(0)
    ax = sekil.add_axes((0, 0, 1, 1))
    ax.set_axis_off()
    ax.set_xlim(-0.5, genislik - 0.5)
    ax.set_ylim(yukseklik - 0.5, -0.5)
    renk = tuple(c / 255 for c in BOLGE_RENGI)
    ax.contourf(h, levels=[BOLGE_ESIGI, 1.001], colors=[renk], alpha=0.16)
    kalinlik = max(2.0, min(genislik, yukseklik) / 220) * 0.72  # piksel -> punto
    ax.contour(h, levels=[BOLGE_ESIGI], colors=[renk], linewidths=kalinlik, linestyles=[(0, (4, 2.5))])
    tuval = FigureCanvasAgg(sekil)
    tuval.draw()
    resim = Image.fromarray(np.asarray(tuval.buffer_rgba()), "RGBA")
    if resim.size != (genislik, yukseklik):
        resim = resim.resize((genislik, yukseklik))
    return png_adresi(resim)


def goruntuyu_oku(veri):
    """Dosyayı modelin eğitimde gördüğü biçime (8 bit, doğru yönde) getirir.
    Sıradan 8 bit PNG ve JPG'ler olduğu gibi kalır; böylece eğitimdeki okuma ile birebir aynı olur.
    16 bit PNG'ler 8 bite indirilir, telefon fotoğraflarındaki EXIF yönü uygulanır (tarayıcı da öyle gösterir).
    Dönüştürülen görüntü ekranda da gösterilir ki ısı haritası ile görüntü aynı olsun."""
    with Image.open(io.BytesIO(veri)) as resim:
        resim.load()
        yon = resim.getexif().get(0x0112, 1)
        sekiz_bit = resim.mode in ("1", "L", "LA", "P", "PA", "RGB", "RGBA")
        if sekiz_bit and yon == 1:
            return veri, resim.size, None
        resim = ImageOps.exif_transpose(resim)
        if resim.mode.startswith(("I", "F")):
            # 16 bit ya da kayan noktalı gri: kullanılan aralık 0-255'e yayılır
            d = np.asarray(resim, dtype="float64")
            alt, ust = float(d.min()), float(d.max())
            d = (d - alt) / (ust - alt) * 255 if ust > alt else np.zeros_like(d)
            resim = Image.fromarray(np.round(d).astype("uint8"), "L")
        resim = resim.convert("RGB")
        tampon = io.BytesIO()
        resim.save(tampon, format="PNG")
        return tampon.getvalue(), resim.size, png_adresi(resim)


def _tahmin(veri):
    veri, (genislik, yukseklik), goruntu = goruntuyu_oku(veri)
    olasilik, cam = MODEL.tahmin(veri)
    h = haritayi_buyut(cam, genislik, yukseklik)
    en_olasi = int(olasilik.argmax())
    sinif, skor = SINIFLAR[en_olasi], float(olasilik[en_olasi])
    nedenler = kontrol_nedenleri(sinif, skor, MODEL.kurallar["esik"])
    return {
        "sinif": sinif,
        "ad": SINIF_ADLARI[sinif],
        "skor": skor,
        "olasiliklar": [{"sinif": s, "ad": SINIF_ADLARI[s], "olasilik": float(p)} for s, p in zip(SINIFLAR, olasilik)],
        "kontrol": nedenler,
        "uyarilar": uyari_metinleri(nedenler, skor, MODEL.kurallar),
        "harita": isi_haritasi_png(h),
        # Normal kararda gösterilecek bir bulgu yok, bölge çizilmez
        "bolge": None if sinif == "normal" else bolge_png(h),
        "goruntu": goruntu,
        "zaman": datetime.datetime.now().isoformat(timespec="seconds"),
        "model": MODEL.kimlik,
        "esik": MODEL.kurallar["esik"],
    }


# ---------- Uç noktalar ----------

async def ana_sayfa(istek):
    return FileResponse(PROJE / "web" / "index.html", headers={"Cache-Control": "no-cache"})


async def durum(istek):
    return JSONResponse({
        "durum": MODEL.durum,
        "adim": MODEL.adim,
        "hata": MODEL.hata,
        "model": MODEL.kimlik,
        "metrikler": json_oku("cnn_optuna"),
        "kurallar": MODEL.kurallar,
        "harita_cozunurlugu": MODEL.harita_cozunurlugu,
        "bolge_esigi": BOLGE_ESIGI,
        "bolge_esigi_kaynagi": "dogrulama" if HARITA_OLCUMU else "varsayilan",
    })


async def ornekler(istek):
    klasor = PROJE / "ornek_bt"
    liste = []
    for yol in sorted(klasor.glob("*.png")) if klasor.exists() else []:
        sinif = yol.stem.rsplit("_", 1)[0]
        liste.append({"ad": yol.name, "url": f"/ornek/{yol.name}",
                      "gercek": sinif if sinif in SINIFLAR else None})
    return JSONResponse(liste)


async def tahmin(istek):
    if MODEL.durum != "hazir":
        return JSONResponse({"hata": "Model henüz hazır değil."}, status_code=503)
    form = await istek.form()
    dosya = form.get("dosya")
    if dosya is None or isinstance(dosya, str):
        return JSONResponse({"hata": "Dosya gönderilmedi."}, status_code=400)
    veri = await dosya.read()
    await dosya.close()
    try:
        sonuc = await run_in_threadpool(_tahmin, veri)
    except Exception:
        return JSONResponse({"hata": "Dosya bir görüntü olarak okunamadı. PNG ya da JPG biçiminde bir BT kesiti ekleyin."},
                            status_code=422)
    return JSONResponse(sonuc)


async def model_bilgisi(istek):
    karsilastirma = pd.read_csv(SONUCLAR / "karsilastirma.csv").to_dict(orient="records")
    bolme = pd.read_csv(PROJE / "bolme.csv")
    dagilim = bolme.pivot_table(index="sinif", columns="bolum", values="dosya", aggfunc="count", fill_value=0)
    katmanlar = []
    if MODEL.durum == "hazir":
        for k in MODEL.model.layers:
            sekil = k.output.shape if hasattr(k, "output") else None
            katmanlar.append({"ad": k.name, "tur": type(k).__name__,
                              "cikti": "×".join(str(b) for b in sekil[1:]) if sekil else "",
                              "parametre": int(k.count_params())})
    return JSONResponse({
        "karsilastirma": karsilastirma,
        "parametreler": json_oku("cnn_optuna_parametreler"),
        "arama_uzayi": ARAMA_UZAYI,
        "egitim_ayarlari": [{"ad": a, "deger": d} for a, d in EGITIM_AYARLARI],
        "katmanlar": katmanlar,
        "veri_temizligi": VERI_TEMIZLIGI,
        "harita_olcumu": HARITA_OLCUMU,
        "bolme": [{"sinif": s, "ad": SINIF_ADLARI[s], "egitim": int(dagilim.loc[s, "egitim"]),
                   "dogrulama": int(dagilim.loc[s, "dogrulama"]), "test": int(dagilim.loc[s, "test"])}
                  for s in SINIFLAR],
    })


async def rapor(istek):
    if MODEL.durum != "hazir":
        return JSONResponse({"hata": "Model henüz hazır değil."}, status_code=503)
    if MODEL.rapor is None:
        return JSONResponse({"hata": "Veri seti bulunamadı. veri.zip'i proje klasöründeki veri/ klasörüne açın, "
                                     "sonra sunucuyu yeniden başlatın."}, status_code=404)
    return JSONResponse(MODEL.rapor)


@contextlib.asynccontextmanager
async def omur(app):
    threading.Thread(target=MODEL.yukle, daemon=True).start()
    yield


uygulama = Starlette(
    routes=[
        Route("/", ana_sayfa),
        Route("/api/durum", durum),
        Route("/api/ornekler", ornekler),
        Route("/api/tahmin", tahmin, methods=["POST"]),
        Route("/api/model", model_bilgisi),
        Route("/api/rapor", rapor),
        Mount("/web", ArayuzDosyalari(directory=PROJE / "web"), name="web"),
        Mount("/sekiller", StaticFiles(directory=PROJE / "sekiller"), name="sekiller"),
        Mount("/ornek", StaticFiles(directory=PROJE / "ornek_bt", check_dir=False), name="ornek"),
    ],
    lifespan=omur,
)

ADRES = "http://127.0.0.1:8000"


def sunucu_acik_mi():
    import urllib.request
    try:
        with urllib.request.urlopen(ADRES + "/api/durum", timeout=1):
            return True
    except OSError:
        return False


def tarayicida_ac():
    """Sunucu istekleri kabul etmeye başlayınca ekranı varsayılan tarayıcıda açar (en fazla 60 saniye bekler)."""
    import time
    import webbrowser

    for _ in range(120):
        if sunucu_acik_mi():
            webbrowser.open(ADRES)
            return
        time.sleep(0.5)


if __name__ == "__main__":
    import sys

    # Ekran tarayıcıda kendiliğinden açılır (baslat.bat, VS Code'daki Run düğmesi); istenmezse --tarayicisiz
    tarayici = "--tarayicisiz" not in sys.argv
    if sunucu_acik_mi():
        print(f"Operatör ekranı zaten açık: {ADRES}")
        if tarayici:
            import webbrowser
            webbrowser.open(ADRES)
        sys.exit(0)
    print(f"Operatör ekranı: {ADRES}  (kapatmak için bu pencerede Ctrl+C)")
    if tarayici:
        threading.Thread(target=tarayicida_ac, daemon=True).start()
    uvicorn.run(uygulama, host="127.0.0.1", port=8000, log_level="warning")
