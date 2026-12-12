"""Bütün defterlerin kullandığı veri yükleme, değerlendirme ve grafik fonksiyonları."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score, matthews_corrcoef, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.utils.class_weight import compute_class_weight
from tensorflow import keras
from tensorflow.keras import layers

SINIFLAR = ["adenocarcinoma", "large.cell.carcinoma", "normal", "squamous.cell.carcinoma"]
BOYUT = 224


def bolmeyi_oku(proje):
    df = pd.read_csv(Path(proje) / "bolme.csv")
    df["etiket"] = df["sinif"].map(SINIFLAR.index)
    return df


def goruntu_hazirla(veri, boyut=BOYUT):
    """Dosyanın baytlarını modele girecek hale getirir. Uygulama da bunu kullanır."""
    # png ve jpg ikisi de var; RGBA olanların alfa kanalı atılıyor
    resim = tf.io.decode_image(veri, channels=3, expand_animations=False)
    return tf.image.resize(resim, (boyut, boyut))


def _goruntu_oku(yol, etiket, boyut):
    return goruntu_hazirla(tf.io.read_file(yol), boyut), etiket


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
    # çözülmüş görüntüler bellekte tutulur, dosyalar yalnızca ilk epoch'ta okunur
    ds = ds.map(lambda y, e: _goruntu_oku(y, e, boyut), num_parallel_calls=tf.data.AUTOTUNE).cache()
    if egitim:
        ds = ds.shuffle(len(parca), seed=42, reshuffle_each_iteration=True)
    ds = ds.batch(batch)
    if egitim:
        ds = ds.map(lambda x, y: (artirma(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


def cnn_kur(filtre=32, cekirdek=3, dropout=0.3, noron=128, blok=4):
    """Kendi CNN modelimiz. Her blok: Conv -> BatchNorm -> ReLU -> MaxPooling, filtre sayısı her blokta iki katı."""
    girdi = keras.Input((BOYUT, BOYUT, 3))
    x = layers.Rescaling(1 / 255)(girdi)
    for i in range(blok):
        x = layers.Conv2D(filtre * 2**i, cekirdek, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization(momentum=0.9)(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(noron, activation="relu")(x)
    x = layers.Dropout(dropout)(x)
    cikti = layers.Dense(len(SINIFLAR), activation="softmax")(x)
    return keras.Model(girdi, cikti, name="cnn")


def sinif_agirliklari(df):
    y = df[df["bolum"] == "egitim"]["etiket"].values
    agirlik = compute_class_weight("balanced", classes=np.arange(len(SINIFLAR)), y=y)
    return dict(enumerate(agirlik))


def egitim_grafigi(gecmis, baslik, kayit=None):
    g = gecmis.history
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
    a1.plot(g["accuracy"], label="train")
    a1.plot(g["val_accuracy"], label="validation")
    a1.set_title(f"{baslik} - accuracy")
    a1.set_xlabel("epoch")
    a1.legend()
    a2.plot(g["loss"], label="train")
    a2.plot(g["val_loss"], label="validation")
    a2.set_title(f"{baslik} - loss")
    a2.set_xlabel("epoch")
    a2.legend()
    plt.tight_layout()
    if kayit:
        plt.savefig(kayit, dpi=150)
    plt.show()


def grad_cam_hazirla(model):
    """Grad-CAM: modelin bir sınıfa karar verirken görüntünün hangi bölgelerine baktığını gösteren harita (0-1).
    Son evrişim bloğunun çıktısı, sınıf puanının bu çıktıya göre türeviyle ağırlıklandırılır. Çıktı son
    MaxPooling'den önce alınır: 224×224 girişte harita 14×14 yerine 28×28 olur, anlamı aynı kalır.
    Döndürülen fonksiyon (resim, sinif) alır. XLA ile derleniyor; derlenmeden CPU'da bir görüntü 3 dakika sürdü."""
    k = next(i for i, k in enumerate(model.layers) if isinstance(k, layers.GlobalAveragePooling2D)) - 1
    while isinstance(model.layers[k], layers.MaxPooling2D):
        k -= 1
    ara_model = keras.Model(model.inputs, [model.layers[k].output, model.output])

    @tf.function(jit_compile=True)
    def hesapla(x, sinif):
        with tf.GradientTape() as bant:
            harita, cikti = ara_model(x, training=False)
            puan = tf.gather(cikti, sinif, axis=1)
        agirlik = tf.reduce_mean(bant.gradient(puan, harita), axis=(0, 1, 2))
        cam = tf.nn.relu(tf.reduce_sum(harita[0] * agirlik, axis=-1))
        return cam / (tf.reduce_max(cam) + 1e-8)

    return lambda resim, sinif: hesapla(resim[None], tf.constant(sinif)).numpy()


def tahmin_et(model, ds):
    olasilik = model.predict(ds, verbose=0)
    gercek = np.concatenate([y.numpy() for _, y in ds])
    return gercek, olasilik


def metrikler(gercek, olasilik):
    tahmin = olasilik.argmax(axis=1)
    return {
        "accuracy": accuracy_score(gercek, tahmin),
        "balanced_accuracy": balanced_accuracy_score(gercek, tahmin),
        "mcc": matthews_corrcoef(gercek, tahmin),
        "precision": precision_score(gercek, tahmin, average="macro", zero_division=0),
        "recall": recall_score(gercek, tahmin, average="macro", zero_division=0),
        "f1": f1_score(gercek, tahmin, average="macro", zero_division=0),
        "roc_auc": roc_auc_score(gercek, olasilik, multi_class="ovr", average="macro"),
    }


def karmasiklik_matrisi(gercek, olasilik, baslik, kayit=None):
    cm = confusion_matrix(gercek, olasilik.argmax(axis=1), labels=range(len(SINIFLAR)))
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=SINIFLAR, yticklabels=SINIFLAR)
    plt.xlabel("Tahmin")
    plt.ylabel("Gerçek")
    plt.title(baslik)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    if kayit:
        plt.savefig(kayit, dpi=150)
    plt.show()


def roc_egrileri(gercek, olasilik, baslik, kayit=None):
    plt.figure(figsize=(6, 5))
    for i, ad in enumerate(SINIFLAR):
        fpr, tpr, _ = roc_curve(gercek == i, olasilik[:, i])
        auc = roc_auc_score(gercek == i, olasilik[:, i])
        plt.plot(fpr, tpr, label=f"{ad} (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", linewidth=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(baslik)
    plt.legend(fontsize=8)
    plt.tight_layout()
    if kayit:
        plt.savefig(kayit, dpi=150)
    plt.show()


def tam_degerlendirme(model, df, veri_koku, ad, proje):
    """Train/val/test accuracy, test metrikleri, confusion matrix, classification report ve ROC."""
    proje = Path(proje)
    (proje / "sekiller").mkdir(exist_ok=True)
    (proje / "sonuclar").mkdir(exist_ok=True)

    dogruluk = {}
    for bolum in ["egitim", "dogrulama", "test"]:
        g, o = tahmin_et(model, veri_kumesi(df, veri_koku, bolum))
        dogruluk[bolum] = accuracy_score(g, o.argmax(axis=1))
        if bolum == "test":
            g_test, o_test = g, o
    print(f"Train accuracy: {dogruluk['egitim']:.4f}")
    print(f"Validation accuracy: {dogruluk['dogrulama']:.4f}")
    print(f"Test accuracy: {dogruluk['test']:.4f}\n")

    g, o = g_test, o_test
    m = metrikler(g, o)
    for k, v in m.items():
        print(f"{k:>18}: {v:.4f}")
    print()
    print(classification_report(g, o.argmax(axis=1), target_names=SINIFLAR, digits=4, zero_division=0))

    karmasiklik_matrisi(g, o, f"{ad} - Confusion Matrix", proje / "sekiller" / f"{ad}_cm.png")
    roc_egrileri(g, o, f"{ad} - ROC", proje / "sekiller" / f"{ad}_roc.png")

    sonuc = {"model": ad, "train_accuracy": dogruluk["egitim"],
             "val_accuracy": dogruluk["dogrulama"], **m}
    with open(proje / "sonuclar" / f"{ad}.json", "w", encoding="utf-8") as f:
        json.dump(sonuc, f, indent=2)
    return sonuc
