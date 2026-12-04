"""Bütün defterlerin kullandığı veri yükleme fonksiyonları."""
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight
from tensorflow import keras
from tensorflow.keras import layers

SINIFLAR = ["adenocarcinoma", "large.cell.carcinoma", "normal", "squamous.cell.carcinoma"]
BOYUT = 224


def bolmeyi_oku(proje):
    df = pd.read_csv(Path(proje) / "bolme.csv")
    df["etiket"] = df["sinif"].map(SINIFLAR.index)
    return df


def _goruntu_oku(yol, etiket, boyut):
    veri = tf.io.read_file(yol)
    # png ve jpg ikisi de var; RGBA olanların alfa kanalı atılıyor
    resim = tf.io.decode_image(veri, channels=3, expand_animations=False)
    resim = tf.image.resize(resim, (boyut, boyut))
    return resim, etiket


artirma = keras.Sequential([
    layers.RandomRotation(0.05),
    layers.RandomZoom(0.1),
    layers.RandomTranslation(0.05, 0.05),
    layers.RandomContrast(0.1),
], name="artirma")


def veri_kumesi(df, veri_koku, bolum, batch=32, boyut=BOYUT, egitim=False):
    """Bölümün görüntülerini tf.data olarak döndürür. Değerler 0-255 aralığında kalır,
    ölçekleme her modelin kendi içinde yapılır."""
    parca = df[df["bolum"] == bolum]
    yollar = [str(Path(veri_koku) / d) for d in parca["dosya"]]
    ds = tf.data.Dataset.from_tensor_slices((yollar, parca["etiket"].values))
    if egitim:
        ds = ds.shuffle(len(parca), seed=42, reshuffle_each_iteration=True)
    ds = ds.map(lambda y, e: _goruntu_oku(y, e, boyut), num_parallel_calls=tf.data.AUTOTUNE)
    if not egitim:
        ds = ds.cache()
    ds = ds.batch(batch)
    if egitim:
        ds = ds.map(lambda x, y: (artirma(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


def sinif_agirliklari(df):
    y = df[df["bolum"] == "egitim"]["etiket"].values
    agirlik = compute_class_weight("balanced", classes=np.arange(len(SINIFLAR)), y=y)
    return dict(enumerate(agirlik))

