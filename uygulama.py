"""Göğüs BT görüntüsünü dört sınıftan birine ayıran uygulama.

Çalıştırmak için: streamlit run uygulama.py
"""
from pathlib import Path

import pandas as pd
import streamlit as st
from tensorflow import keras

import ortak

MODEL = Path(__file__).parent / "modeller" / "cnn_optuna.keras"
ADLAR = {
    "adenocarcinoma": "Adenokarsinom",
    "large.cell.carcinoma": "Büyük hücreli karsinom",
    "normal": "Normal",
    "squamous.cell.carcinoma": "Skuamöz hücreli karsinom",
}


@st.cache_resource
def model_yukle():
    return keras.models.load_model(MODEL)


def siniflandir(model, veri):
    resim = ortak.goruntu_hazirla(veri)
    olasilik = model.predict(resim[None], verbose=0)[0]
    return pd.Series(olasilik, index=[ADLAR[s] for s in ortak.SINIFLAR])


st.set_page_config(page_title="Göğüs BT sınıflandırma")
st.title("Göğüs BT görüntüsünde akciğer kanseri sınıflandırma")
st.write("Bir BT kesiti yükleyin; model görüntünün dört sınıftan hangisine ait olduğunu tahmin eder. "
         "Model: Optuna ile ayarlanmış kendi CNN modelimiz (test doğruluğu %85).")
st.warning("Bu bir ders projesidir. Sonuçlar tıbbi teşhis yerine kullanılamaz.")

if not MODEL.exists():
    st.error(f"Model dosyası bulunamadı: {MODEL}")
    st.stop()

dosya = st.file_uploader("BT görüntüsü", type=["png", "jpg", "jpeg"])
if dosya is not None:
    olasilik = siniflandir(model_yukle(), dosya.getvalue())
    tahmin = olasilik.idxmax()

    sol, sag = st.columns(2)
    sol.image(dosya, width="stretch", alt="Yüklenen göğüs BT kesiti")
    sag.subheader(f"Tahmin: {tahmin}")
    sag.write(f"Olasılık: %{olasilik.max() * 100:.1f}")
    if olasilik.max() < 0.6:
        sag.info("Model bu görüntüden emin değil; olasılıklar birbirine yakın.")
    tablo = (olasilik * 100).sort_values(ascending=False).rename_axis("Sınıf").reset_index(name="Olasılık")
    sag.dataframe(tablo, hide_index=True, column_config={
        "Olasılık": st.column_config.ProgressColumn(format="%%%.1f", min_value=0, max_value=100),
    })
