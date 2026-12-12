"""Operatör ekranındaki "modelin odağı" bölgesinin ölçümü. Sonuç: sonuclar/harita_olcumu.json

Çalıştırmak için:  python harita_olcumu.py   (veri/Data ve modeller/cnn_optuna.keras gerekir, CPU'da ~30 dakika)

Bölge, Grad-CAM haritasında en yüksek değerin en az `esik` katı olan alandır. Her doğrulama ve test
görüntüsünde, modelin seçtiği sınıf için şunlar ölçülür:

1. Sadakat: bölge bulanıklaştırılınca (Gauss, sigma 10 piksel) modelin skoru ne kadar düşüyor? Aynı şekil ve
   büyüklükteki bölge görüntüde rastgele kaydırılıp bulanıklaştırılarak karşılaştırılır (4 tekrar).
   Bölge kararı gerçekten taşıyorsa düşüş rastgele bölgeninkinden büyük olur.
2. Akciğer içi payı: bölgenin ne kadarı akciğerin (8 piksellik çevresiyle) içinde. Akciğer, basit eşikleme ile
   bulunur (aşağıda). Mediasten ve akciğer kökü maskeye dahil değildir.

Eşik doğrulama kümesinden seçilir: rastgeleye göre fazladan skor düşüşünün bölge alanına oranı en yüksek olan
eşik (bölgenin birim alan başına karara etkisi). Test kümesi yalnızca raporlanır.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

PROJE = Path(__file__).parent
ESIKLER = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
TEKRAR = 4
BULANIKLIK = 10
AKCIGER_PAYI = 8  # piksel, 224×224 görüntüde


def otsu(d):
    """Otsu eşiği: gri değerleri iki gruba en iyi ayıran değer."""
    h, _ = np.histogram(d, 256, (0, 256))
    p = h / max(h.sum(), 1)
    w, m = np.cumsum(p), np.cumsum(p * np.arange(256))
    return float(np.argmax((m[-1] * w - m) ** 2 / (w * (1 - w) + 1e-12)))


def akciger_maskesi(gri):
    """gri: 224×224, 0-255. Vücut = parlak dokunun en büyük parçası ve içi; akciğer = vücudun içindeki koyu alanlar."""
    g = ndi.gaussian_filter(gri.astype("float32"), 1)
    doku = ndi.binary_opening(g > otsu(g), iterations=2)
    etiket, n = ndi.label(doku)
    if n == 0:
        return np.zeros_like(doku)
    boyut = ndi.sum(doku, etiket, range(1, n + 1))
    govde = ndi.binary_fill_holes(etiket == (np.argmax(boyut) + 1))
    koyu = ndi.binary_opening((g < otsu(g[govde])) & govde, iterations=2)
    etiket, n = ndi.label(koyu)
    if n == 0:
        return koyu
    boyut = ndi.sum(koyu, etiket, range(1, n + 1))
    akciger = np.isin(etiket, 1 + np.flatnonzero(boyut > 0.01 * koyu.size))
    return ndi.binary_fill_holes(ndi.binary_closing(akciger, iterations=3))


def olc(model, cam_f, yollar, siniflar):
    """Ham ölçümler: her görüntü × eşik için skor düşüşü, rastgele düşüş, akciğer içi payı, alan."""
    import tensorflow as tf
    import ortak

    rng = np.random.default_rng(0)
    ham = {k: [] for k in ["dus", "dus_r", "ic", "alan", "gercek", "tahmin"]}
    for yol, sinif in zip(yollar, siniflar):
        r = ortak.goruntu_hazirla(Path(yol).read_bytes()).numpy()
        p = model.predict(r[None], verbose=0)[0]
        k = int(p.argmax())
        h = tf.image.resize(cam_f(r, k)[..., None], (224, 224), "bicubic").numpy()[..., 0].clip(0, 1)
        akc = ndi.binary_dilation(akciger_maskesi(r.mean(-1)), iterations=AKCIGER_PAYI)
        bulanik = ndi.gaussian_filter(r, (BULANIKLIK, BULANIKLIK, 0))
        girdiler, ic, alan = [], [], []
        for t in ESIKLER:
            m = h >= t
            alan.append(m.mean())
            ic.append((m & akc).sum() / max(m.sum(), 1))
            girdiler.append(np.where(m[..., None], bulanik, r))
            for _ in range(TEKRAR):
                kay = np.roll(m, (rng.integers(224), rng.integers(224)), (0, 1))
                girdiler.append(np.where(kay[..., None], bulanik, r))
        q = model.predict(np.stack(girdiler), verbose=0, batch_size=64)[:, k].reshape(len(ESIKLER), 1 + TEKRAR)
        ham["dus"].append(p[k] - q[:, 0])
        ham["dus_r"].append(p[k] - q[:, 1:].mean(1))
        ham["ic"].append(ic)
        ham["alan"].append(alan)
        ham["gercek"].append(sinif)
        ham["tahmin"].append(k)
    return {a: np.array(b) for a, b in ham.items()}


def ozetle(ham):
    """Ham ölçümlerden eşik başına özet ve akciğer dışı odak ile doğruluk ilişkisi."""
    dus, dr, ic, alan = ham["dus"], ham["dus_r"], ham["ic"], ham["alan"]
    satirlar = []
    for i, e in enumerate(ESIKLER):
        satirlar.append({
            "esik": e,
            "alan": float(alan[:, i].mean()),
            "dusus": float(dus[:, i].mean()),
            "rastgele_dusus": float(dr[:, i].mean()),
            "rastgeleden_etkili": float(np.mean(dus[:, i] > dr[:, i])),
            "alan_basina_etki": float((dus[:, i] - dr[:, i]).mean() / alan[:, i].mean()),
            "akciger_ici": float(ic[:, i].mean()),
            "cogu_akcigerde": float(np.mean(ic[:, i] >= 0.5)),
        })
    return {"n": int(len(dus)), "dogruluk": float(np.mean(ham["gercek"] == ham["tahmin"])), "satirlar": satirlar}


def akciger_disi(ham, esik):
    """Bölgesinin çoğu akciğer dışında kalan kararlar daha mı sık yanlış?"""
    i = ESIKLER.index(esik)
    dis = ham["ic"][:, i] < 0.5
    dogru = ham["gercek"] == ham["tahmin"]
    return {"dis_sayi": int(dis.sum()), "dis_dogruluk": float(dogru[dis].mean()),
            "ic_sayi": int((~dis).sum()), "ic_dogruluk": float(dogru[~dis].mean())}


def sonuc_yaz(hamlar, kayit=PROJE / "sonuclar" / "harita_olcumu.json"):
    dogrulama = ozetle(hamlar["dogrulama"])
    secilen = max(dogrulama["satirlar"], key=lambda s: s["alan_basina_etki"])["esik"]
    sonuc = {
        "secilen_esik": secilen,
        "ayarlar": {"esikler": ESIKLER, "tekrar": TEKRAR, "bulaniklik_sigma": BULANIKLIK, "akciger_payi_piksel": AKCIGER_PAYI},
        "kumeler": {b: {**ozetle(h), "akciger_disi": akciger_disi(h, secilen)} for b, h in hamlar.items()},
    }
    kayit.write_text(json.dumps(sonuc, ensure_ascii=False, indent=2), encoding="utf-8")
    return sonuc


def main():
    import pandas as pd
    from tensorflow import keras
    sys.path.insert(0, str(PROJE))
    import ortak

    model = keras.models.load_model(PROJE / "modeller" / "cnn_optuna.keras")
    cam_f = ortak.grad_cam_hazirla(model)
    df = pd.read_csv(PROJE / "bolme.csv")
    hamlar = {}
    for bolum in ("dogrulama", "test"):
        parca = df[df.bolum == bolum]
        hamlar[bolum] = olc(model, cam_f, [PROJE / "veri" / "Data" / d for d in parca.dosya],
                            [ortak.SINIFLAR.index(s) for s in parca.sinif])
        print(bolum, "ölçüldü:", len(parca), "görüntü", flush=True)
    s = sonuc_yaz(hamlar)
    print("Seçilen eşik:", s["secilen_esik"])


if __name__ == "__main__":
    main()
