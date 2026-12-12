"""Operatör ekranı sunucusunun testleri.

Çalıştırmak için (proje klasöründe):  .venv\\Scripts\\python -m unittest discover -s tests -v

Kural testleri modelsiz çalışır. Uçtan uca testler modeller/cnn_optuna.keras ve ornek_bt/ yoksa atlanır;
varsa sunucuyu gerçekten açar, model yüklenene kadar bekler (birkaç dakika sürebilir).
"""
import json
import socket
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request
import uuid
from pathlib import Path

import numpy as np

PROJE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJE))
import sunucu  # noqa: E402


class EsikSecimi(unittest.TestCase):
    def test_hedefi_saglayan_en_kucuk_esik_secilir(self):
        # skor 0,55'teki iki karar yanlış; 0,60 ve üstü hep doğru
        olasilik = np.array([[0.55, 0.45], [0.55, 0.45], [0.65, 0.35], [0.9, 0.1], [0.95, 0.05]])
        gercek = np.array([1, 1, 0, 0, 0])
        self.assertEqual(sunucu.esik_sec(olasilik, gercek, hedef=0.9, adaylar=np.array([0.5, 0.6, 0.7])), 0.6)

    def test_hedef_hic_saglanmazsa_en_buyuk_aday(self):
        olasilik = np.array([[0.8, 0.2], [0.8, 0.2]])
        gercek = np.array([1, 1])
        self.assertEqual(sunucu.esik_sec(olasilik, gercek, hedef=0.9, adaylar=np.array([0.5, 0.7])), 0.7)


class KontrolKurallari(unittest.TestCase):
    def test_yuksek_skorlu_kanser_karari_kontrole_gitmez(self):
        self.assertEqual(sunucu.kontrol_nedenleri("adenocarcinoma", 0.9, 0.6), [])

    def test_dusuk_skor_kontrole_gider(self):
        self.assertEqual(sunucu.kontrol_nedenleri("adenocarcinoma", 0.59, 0.6), ["dusuk_skor"])

    def test_normal_karari_skordan_bagimsiz_kontrole_gider(self):
        self.assertEqual(sunucu.kontrol_nedenleri("normal", 0.99, 0.6), ["normal"])
        self.assertEqual(sunucu.kontrol_nedenleri("normal", 0.4, 0.6), ["dusuk_skor", "normal"])

    def test_kural_basarisi_sayilari(self):
        n = sunucu.SINIFLAR.index("normal")
        # 0: doğru ve emin -> kontrolsüz; 1: yanlış ve emin değil -> yakalanır; 2: yanlış Normal -> yakalanır
        olasilik = np.zeros((3, 4))
        olasilik[0, 0] = 0.9; olasilik[0, 1] = 0.1
        olasilik[1, 0] = 0.4; olasilik[1, 1] = 0.35; olasilik[1, 3] = 0.25
        olasilik[2, n] = 0.95; olasilik[2, 0] = 0.05
        gercek = np.array([0, 3, 0])
        b = sunucu.kural_basarisi(olasilik, gercek, 0.6)
        self.assertEqual((b["toplam"], b["kontrol"], b["hata"], b["yakalanan_hata"]), (3, 2, 2, 2))
        self.assertEqual(b["kontrolsuz_dogruluk"], 1.0)

    def test_uyari_metni_veriden_gelir(self):
        kurallar = {"esik": 0.6, "esik_ustu_dogrulama": 0.93,
                    "kesinlik_test": {"normal": {"dogru": 13, "toplam": 21}}}
        metinler = sunucu.uyari_metinleri(["dusuk_skor", "normal"], 0.55, kurallar)
        self.assertIn("%55", metinler[0])
        self.assertIn("%93", metinler[0])
        self.assertIn("21 Normal kararından 8 tanesi", metinler[1])


def _png(resim, **kw):
    import io
    t = io.BytesIO()
    resim.save(t, format=kw.pop("format", "PNG"), **kw)
    return t.getvalue()


def _png_coz(adres):
    import base64
    import io
    from PIL import Image
    return Image.open(io.BytesIO(base64.b64decode(adres.split(",", 1)[1])))


class GoruntuOkuma(unittest.TestCase):
    """Zor dosyalar: 16 bit PNG ve EXIF ile döndürülmüş JPG."""

    def test_sekiz_bit_png_oldugu_gibi_kalir(self):
        from PIL import Image
        veri = _png(Image.new("RGB", (40, 30), (10, 20, 30)))
        yeni, boyut, goruntu = sunucu.goruntuyu_oku(veri)
        self.assertEqual(yeni, veri)
        self.assertEqual(boyut, (40, 30))
        self.assertIsNone(goruntu)

    def test_on_alti_bit_png_sekiz_bite_yayilir(self):
        from PIL import Image
        d = np.linspace(1000, 4000, 40 * 30).reshape(30, 40).astype("uint16")  # 12 bit BT gibi dar aralık
        yeni, boyut, goruntu = sunucu.goruntuyu_oku(_png(Image.fromarray(d)))
        r = np.asarray(_png_coz("data:x;base64," + __import__("base64").b64encode(yeni).decode()))
        self.assertEqual(r.dtype, np.uint8)
        self.assertEqual((r.min(), r.max()), (0, 255))
        self.assertEqual(boyut, (40, 30))
        self.assertIsNotNone(goruntu)

    def test_exif_ile_dondurulmus_jpg_dogru_yonde_okunur(self):
        from PIL import Image
        resim = Image.new("RGB", (40, 30), (200, 200, 200))
        exif = resim.getexif()
        exif[0x0112] = 6  # 90 derece döndürülmüş çekim
        _, boyut, goruntu = sunucu.goruntuyu_oku(_png(resim, format="JPEG", exif=exif.tobytes()))
        self.assertEqual(boyut, (30, 40))
        self.assertEqual(_png_coz(goruntu).size, (30, 40))


class BolgeCizimi(unittest.TestCase):
    def test_odak_kesikli_cizgiyle_cevrilir(self):
        from scipy import ndimage as ndi
        h = np.zeros((200, 240), "float32")
        h[60:140, 80:180] = 1.0
        resim = _png_coz(sunucu.bolge_png(h))
        self.assertEqual(resim.size, (240, 200))
        a = np.asarray(resim)[..., 3]
        self.assertTrue(20 < a[100, 130] < 80)  # iç: hafif dolgu
        self.assertEqual(a[10, 10], 0)  # dışarısı saydam
        maske = h >= sunucu.BOLGE_ESIGI
        kenar = ndi.binary_dilation(maske, iterations=2) & ~ndi.binary_erosion(maske, iterations=2)
        self.assertGreater((a[kenar] > 200).sum(), 50)  # çizgi var
        self.assertGreater((a[kenar] < 120).sum(), 50)  # ve kesikli: aralarda boşluk

    def test_bos_haritada_cizgi_yok(self):
        a = np.asarray(_png_coz(sunucu.bolge_png(np.zeros((50, 50), "float32"))))[..., 3]
        self.assertEqual(a.max(), 0)


def _bos_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _istek(adres, veri=None, basliklar=None):
    try:
        with urllib.request.urlopen(urllib.request.Request(adres, data=veri, headers=basliklar or {}), timeout=120) as y:
            return y.status, json.loads(y.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def _dosya_gonder(adres, ad, icerik):
    sinir = uuid.uuid4().hex
    govde = (f"--{sinir}\r\nContent-Disposition: form-data; name=\"dosya\"; filename=\"{ad}\"\r\n"
             f"Content-Type: application/octet-stream\r\n\r\n").encode() + icerik + f"\r\n--{sinir}--\r\n".encode()
    return _istek(adres, govde, {"Content-Type": f"multipart/form-data; boundary={sinir}"})


@unittest.skipUnless(sunucu.MODEL_YOLU.exists() and (PROJE / "ornek_bt").exists(), "model ya da örnek görüntüler yok")
class UctanUca(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import uvicorn

        port = _bos_port()
        cls.adres = f"http://127.0.0.1:{port}"
        cls.sunucu = uvicorn.Server(uvicorn.Config(sunucu.uygulama, host="127.0.0.1", port=port, log_level="error"))
        threading.Thread(target=cls.sunucu.run, daemon=True).start()
        bitis = time.time() + 600
        while time.time() < bitis:
            try:
                _, d = _istek(cls.adres + "/api/durum")
                if d["durum"] != "yukleniyor":
                    break
            except OSError:
                pass
            time.sleep(1)
        cls.durum = d

    @classmethod
    def tearDownClass(cls):
        cls.sunucu.should_exit = True

    def test_model_hazir(self):
        self.assertEqual(self.durum["durum"], "hazir", self.durum.get("hata"))
        self.assertEqual(len(self.durum["model"]["sha256"]), 12)

    def test_ornek_tahmin(self):
        yol = PROJE / "ornek_bt" / "normal_5.png"
        kod, s = _dosya_gonder(self.adres + "/api/tahmin", yol.name, yol.read_bytes())
        self.assertEqual(kod, 200)
        self.assertAlmostEqual(sum(p["olasilik"] for p in s["olasiliklar"]), 1.0, places=4)
        self.assertEqual(s["skor"], max(p["olasilik"] for p in s["olasiliklar"]))
        self.assertTrue(s["harita"].startswith("data:image/png;base64,"))
        if s["sinif"] == "normal":
            self.assertIn("normal", s["kontrol"])
            self.assertIsNone(s["bolge"])  # normal kararda bölge çizilmez

    def test_kanser_kararinda_bolge_cizilir(self):
        yol = PROJE / "ornek_bt" / "adenocarcinoma_1.png"
        kod, s = _dosya_gonder(self.adres + "/api/tahmin", yol.name, yol.read_bytes())
        self.assertEqual(kod, 200)
        self.assertNotEqual(s["sinif"], "normal")
        from PIL import Image
        bolge = _png_coz(s["bolge"])
        with Image.open(yol) as resim:
            self.assertEqual(bolge.size, resim.size)
        self.assertEqual(np.asarray(bolge)[..., 3].max(), 255)
        self.assertEqual(self.durum["harita_cozunurlugu"], 28)

    @unittest.skipUnless((PROJE / "sonuclar" / "harita_olcumu.json").exists(), "odak ölçümü yok")
    def test_odak_siniri_dogrulama_olcumunden_gelir(self):
        olcum = json.loads((PROJE / "sonuclar" / "harita_olcumu.json").read_text(encoding="utf-8"))
        self.assertEqual(self.durum["bolge_esigi"], olcum["secilen_esik"])
        self.assertEqual(self.durum["bolge_esigi_kaynagi"], "dogrulama")
        en_iyi = max(olcum["kumeler"]["dogrulama"]["satirlar"], key=lambda r: r["alan_basina_etki"])
        self.assertEqual(en_iyi["esik"], olcum["secilen_esik"])
        _, bilgi = _istek(self.adres + "/api/model")
        self.assertEqual(bilgi["harita_olcumu"]["secilen_esik"], olcum["secilen_esik"])

    def test_on_alti_bit_kopya_ayni_sonucu_verir(self):
        from PIL import Image
        yol = PROJE / "ornek_bt" / "adenocarcinoma_1.png"
        with Image.open(yol) as resim:
            gri = np.asarray(resim.convert("L")).astype("uint16") * 257
        _, sekiz = _dosya_gonder(self.adres + "/api/tahmin", yol.name, yol.read_bytes())
        kod, on_alti = _dosya_gonder(self.adres + "/api/tahmin", "16bit.png", _png(Image.fromarray(gri)))
        self.assertEqual(kod, 200)
        self.assertEqual(on_alti["sinif"], sekiz["sinif"])
        self.assertIsNotNone(on_alti["goruntu"])

    def test_bozuk_dosya_anlasilir_hata_verir(self):
        kod, s = _dosya_gonder(self.adres + "/api/tahmin", "bozuk.png", b"bu bir goruntu degil")
        self.assertEqual(kod, 422)
        self.assertIn("PNG ya da JPG", s["hata"])

    @unittest.skipUnless((sunucu.VERI_KOKU / "test").exists(), "veri seti yok")
    def test_rapor_kayitli_sonuclarla_ayni(self):
        kod, r = _istek(self.adres + "/api/rapor")
        self.assertEqual(kod, 200)
        kayitli = json.loads((PROJE / "sonuclar" / "cnn_optuna.json").read_text(encoding="utf-8"))
        self.assertAlmostEqual(r["accuracy"], kayitli["accuracy"], places=6)
        self.assertAlmostEqual(r["ozet"][0]["f1-score"], kayitli["f1"], places=6)
        self.assertEqual(self.durum["kurallar"]["kaynak"], "dogrulama")


if __name__ == "__main__":
    unittest.main()
