"""Göğüs BT görüntüsünü dört sınıftan birine ayıran uygulama.

Çalıştırmak için: streamlit run uygulama.py
"""
import json
from pathlib import Path

import pandas as pd
import streamlit as st
import tensorflow as tf
from matplotlib import colormaps
from tensorflow import keras

import ortak

PROJE = Path(__file__).parent
MODEL = PROJE / "modeller" / "cnn_optuna.keras"
SONUC = PROJE / "sonuclar" / "cnn_optuna.json"
ORNEKLER = PROJE / "ornek_bt"

# Türkçe ad ve kısa açıklama
SINIF_BILGI = {
    "adenocarcinoma": ("Adenokarsinom", "En sık görülen akciğer kanseri türü. Genellikle akciğerin dış kısımlarında başlar."),
    "large.cell.carcinoma": ("Büyük hücreli karsinom", "Akciğerin herhangi bir yerinde görülebilen, hızlı büyüyen bir kanser türü."),
    "normal": ("Normal", "Kanser bulgusu olmayan göğüs BT kesiti."),
    "squamous.cell.carcinoma": ("Skuamöz hücreli karsinom", "Genellikle büyük hava yollarının yakınında, akciğerin orta kısmında başlar."),
}


def turkce(sinif):
    return SINIF_BILGI[sinif][0]


def ingilizce(sinif):
    return sinif.replace(".", " ")


@st.cache_resource
def model_yukle():
    return keras.models.load_model(MODEL)


@st.cache_resource
def grad_cam():
    return ortak.grad_cam_hazirla(model_yukle())


@st.cache_data
def model_sonuclari():
    return json.loads(SONUC.read_text(encoding="utf-8")) if SONUC.exists() else None


def isi_haritasi(veri, cam):
    """Grad-CAM haritasını renklendirip görüntünün üstüne bindirir."""
    resim = tf.io.decode_image(veri, channels=3, expand_animations=False).numpy()
    harita = tf.image.resize(cam[..., None], resim.shape[:2]).numpy()[..., 0]
    renkli = colormaps["jet"](harita)[..., :3] * 255
    return (0.6 * resim + 0.4 * renkli).astype("uint8")


st.set_page_config(page_title="Göğüs BT sınıflandırma", page_icon=":material/pulmonology:", layout="wide")

with st.sidebar:
    st.header("Model hakkında", icon=":material/model_training:")
    st.write("Optuna ile ayarlanmış kendi CNN modelimiz. Sonuçlar modelin eğitimde hiç görmediği "
             "168 test görüntüsünde ölçüldü.")
    sonuc = model_sonuclari()
    if sonuc:
        a, b = st.columns(2)
        a.metric("Accuracy", f"%{sonuc['accuracy'] * 100:.1f}")
        b.metric("Balanced accuracy", f"%{sonuc['balanced_accuracy'] * 100:.1f}")
        a.metric("MCC", f"{sonuc['mcc']:.3f}")
        b.metric("ROC AUC", f"{sonuc['roc_auc']:.3f}")
    st.subheader("Sınıflar")
    for sinif, (ad, aciklama) in SINIF_BILGI.items():
        st.markdown(f"**{ad}** ({ingilizce(sinif)})")
        st.caption(aciklama)
    st.caption("YAZ20411 Derin Öğrenme dönem projesi, DATASET-6")

st.title("Göğüs BT görüntüsünde akciğer kanseri sınıflandırma", icon=":material/pulmonology:")
st.write("Bir BT kesiti seçin. Model görüntünün dört sınıftan hangisine ait olduğunu tahmin eder ve karar "
         "verirken görüntünün hangi bölgelerine baktığını gösterir.")
st.warning("Bu bir ders projesidir. Sonuçlar tıbbi teşhis yerine kullanılamaz.", icon=":material/warning:")

if not MODEL.exists():
    st.error(f"Model dosyası bulunamadı: {MODEL}", icon=":material/error:")
    st.stop()

# ornek_bt klasöründeki dosyaların adı gerçek sınıfı gösteriyor (ör. normal_5.png)
ornekler = {f"Örnek {i}": f for i, f in enumerate(sorted(ORNEKLER.glob("*.png")), 1)} if ORNEKLER.exists() else {}
kaynaklar = ["Örnek görüntü", "Dosya yükle"] if ornekler else ["Dosya yükle"]
kaynak = st.segmented_control("Görüntü kaynağı", kaynaklar, default=kaynaklar[0], required=True, key="kaynak")

veri = gercek = None
if kaynak == "Örnek görüntü":
    secim = st.pills("Test kümesinden örnekler", list(ornekler), required=True, default="Örnek 1", key="ornek")
    veri = ornekler[secim].read_bytes()
    gercek = ornekler[secim].stem.rsplit("_", 1)[0]
else:
    dosya = st.file_uploader("BT görüntüsü", type=["png", "jpg", "jpeg"])
    if dosya is not None:
        veri = dosya.getvalue()

if veri is None:
    st.info("Başlamak için bir BT görüntüsü yükleyin.", icon=":material/image_search:")
    st.stop()

model = model_yukle()
resim = ortak.goruntu_hazirla(veri)
olasilik = model.predict(resim[None], verbose=0)[0]
en_olasi = int(olasilik.argmax())
tahmin = ortak.SINIFLAR[en_olasi]
cam = grad_cam()(resim, en_olasi)

sol, orta, sag = st.columns([1, 1, 1.1], gap="medium")
with sol:
    st.subheader("Görüntü", icon=":material/radiology:")
    st.image(veri, width="stretch", alt="Seçilen göğüs BT kesiti")
with orta:
    st.subheader("Isı haritası", icon=":material/visibility:")
    st.image(isi_haritasi(veri, cam), width="stretch",
             alt=f"Grad-CAM ısı haritası: modelin {turkce(tahmin)} kararında dikkate aldığı bölgeler")
    st.caption("Grad-CAM ısı haritası. Kırmızı ve sarı bölgeler modelin bu kararı verirken en çok "
               "dikkate aldığı yerler, mavi bölgelerin etkisi az.")
with sag:
    with st.container(border=True):
        st.caption("Tahmin")
        st.subheader(turkce(tahmin))
        st.caption(ingilizce(tahmin))
        if tahmin == "normal":
            st.badge("Kanser bulgusu yok", icon=":material/check_circle:", color="green")
        else:
            st.badge("Kanser bulgusu", icon=":material/error:", color="red")
        st.metric("Olasılık", f"%{olasilik[en_olasi] * 100:.1f}")
        if olasilik[en_olasi] < 0.6:
            st.info("Model bu görüntüden emin değil, olasılıklar birbirine yakın.", icon=":material/help:")
        if gercek == tahmin:
            st.success(f"Doğru tahmin. Gerçek sınıf: {turkce(gercek)}", icon=":material/check_circle:")
        elif gercek:
            st.error(f"Yanlış tahmin. Gerçek sınıf: {turkce(gercek)}", icon=":material/cancel:")

st.subheader("Sınıf olasılıkları", icon=":material/analytics:")
tablo = pd.DataFrame({
    "Sınıf": [turkce(s) for s in ortak.SINIFLAR],
    "İngilizce adı": [ingilizce(s) for s in ortak.SINIFLAR],
    "Olasılık": olasilik * 100,
}).sort_values("Olasılık", ascending=False)
st.dataframe(tablo, hide_index=True, width="stretch",
             alt=f"Dört sınıfın olasılıkları; en yüksek olasılık {turkce(tahmin)}",
             column_config={
                 "Olasılık": st.column_config.ProgressColumn(format="%%%.1f", min_value=0, max_value=100,
                                                             width="large"),
             })
