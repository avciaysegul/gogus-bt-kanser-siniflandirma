"use strict";

/* Göğüs BT sınıflandırma, operatör ekranı.
   Görüntüler sırayla tek tek sunucuya gönderilir; sonuçlar yalnızca bu sayfada tutulur. */

const $ = (s, k = document) => k.querySelector(s);
const yuzde = new Intl.NumberFormat("tr-TR", { style: "percent", minimumFractionDigits: 1, maximumFractionDigits: 1 });
const ondalik = new Intl.NumberFormat("tr-TR", { minimumFractionDigits: 3, maximumFractionDigits: 3 });
const tamsayi = new Intl.NumberFormat("tr-TR");

const SINIFLAR = ["adenocarcinoma", "large.cell.carcinoma", "normal", "squamous.cell.carcinoma"];
const ADLAR = {
  "adenocarcinoma": "Adenokarsinom",
  "large.cell.carcinoma": "Büyük hücreli karsinom",
  "normal": "Normal",
  "squamous.cell.carcinoma": "Skuamöz hücreli karsinom",
};
const KISA = {
  "adenocarcinoma": "Adenokarsinom",
  "large.cell.carcinoma": "Büyük hücreli",
  "normal": "Normal",
  "squamous.cell.carcinoma": "Skuamöz hücreli",
};
const ACIKLAMA = {
  "adenocarcinoma": "En sık görülen akciğer kanseri türü. Genellikle akciğerin dış kısımlarında başlar.",
  "large.cell.carcinoma": "Akciğerin herhangi bir yerinde görülebilen, hızlı büyüyen bir kanser türü.",
  "normal": "Kanser bulgusu olmayan göğüs BT kesiti.",
  "squamous.cell.carcinoma": "Genellikle büyük hava yollarının yakınında, akciğerin orta kısmında başlar.",
};
const MODELLER = {
  cnn: "CNN (elle ayar)", cnn_optuna: "CNN (Optuna)", resnet50v2: "ResNet50V2",
  densenet121: "DenseNet121", efficientnetb0: "EfficientNetB0", mobilenetv2: "MobileNetV2",
};
const KABUL = ["image/png", "image/jpeg"];

const durum = {
  ogeler: [],
  seciliId: null,
  gorunum: "bolge",
  model: "yukleniyor",
  isliyor: false,
  sayac: 0,
  modelEkrani: null, // "tam" ya da "katmansiz": model bilgisi bir kez çizilir
};

const kacis = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const secili = () => durum.ogeler.find((o) => o.id === durum.seciliId) || null;

/* ---------- Sistem durumu ---------- */

async function durumuYokla() {
  try {
    const j = await (await fetch("/api/durum")).json();
    durum.model = j.durum;
    durum.kimlik = j.model;
    durum.kurallar = j.kurallar;
    if (j.harita_cozunurlugu) {
      const n = j.harita_cozunurlugu, e = Math.round(j.bolge_esigi * 100);
      $("#olcek-not").innerHTML = `Modelin odağı ve ısı haritası Grad-CAM haritasından (${n}×${n} ızgara) gelir. Odak, haritanın en yüksek `
        + `değerinin en az %${e}'si olan kısmıdır. Kararı en çok etkileyen yerleri gösterir; tümörün yeri ya da sınırı değildir. `
        + `<a href="#m-odak">Ölçüm sonuçları</a>`;
    }
    const metin = { yukleniyor: j.adim, hazir: "Model hazır", yok: "Model dosyası bulunamadı", hata: "Model açılamadı" }[j.durum];
    $("#sistem-metin").dataset.durum = j.durum;
    $("#sistem-metin").textContent = metin;
    if (j.metrikler) $("#model-ozet").textContent = `CNN (Optuna), test doğruluğu ${yuzde.format(j.metrikler.accuracy)}`;
    if (j.durum === "yukleniyor") setTimeout(durumuYokla, 1500);
    if (j.durum === "hazir") {
      isle();
      goruntuyuCiz();
      // model ekranı model yüklenirken açıldıysa katmanlar ve kurallarla yeniden çiz
      if (!$("#ekran-model").hidden && durum.modelEkrani !== "tam") modelEkraniniCiz();
    }
    if (j.durum === "yok") {
      $(".film-bos-baslik").textContent = "Model dosyası bulunamadı";
      $(".film-bos-baslik + p").innerHTML = "<b>modeller/cnn_optuna.keras</b> dosyasını Drive'dan indirip proje klasörüne koyun, sonra sunucuyu yeniden başlatın.";
    }
  } catch {
    $("#sistem-metin").dataset.durum = "hata";
    $("#sistem-metin").textContent = "Sunucuya ulaşılamıyor";
    setTimeout(durumuYokla, 3000);
  }
}

/* ---------- Görüntü ekleme ve sıra ---------- */

function ekle(dosya, gercek = null) {
  const uygun = KABUL.includes(dosya.type) || /\.(png|jpe?g)$/i.test(dosya.name);
  const oge = {
    id: ++durum.sayac, ad: dosya.name, dosya, gercek,
    url: uygun ? URL.createObjectURL(dosya) : null,
    durum: uygun ? "bekliyor" : "hata",
    hata: uygun ? null : "Yalnızca PNG ve JPG dosyaları eklenebilir.",
    sonuc: null,
  };
  durum.ogeler.push(oge);
  if (durum.seciliId === null) durum.seciliId = oge.id;
  return oge;
}

function dosyalariEkle(dosyalar) {
  const liste = [...dosyalar];
  if (!liste.length) return;
  const ilkYeni = durum.ogeler.length;
  liste.forEach((d) => ekle(d));
  // operatör yeni eklediği ilk görüntüyü görsün
  durum.seciliId = durum.ogeler[ilkYeni].id;
  hepsiniCiz();
  isle();
}

async function isle() {
  if (durum.isliyor || durum.model !== "hazir") return;
  const oge = durum.ogeler.find((o) => o.durum === "bekliyor");
  if (!oge) return;
  durum.isliyor = true;
  oge.durum = "isleniyor";
  guncelle(oge);
  try {
    const form = new FormData();
    form.append("dosya", oge.dosya, oge.ad);
    const yanit = await fetch("/api/tahmin", { method: "POST", body: form });
    const j = await yanit.json();
    if (yanit.ok) {
      oge.sonuc = j;
      oge.durum = j.kontrol.length ? "kontrol" : "tamam";
    } else if (yanit.status === 503) {
      oge.durum = "bekliyor";
      durum.isliyor = false;
      setTimeout(isle, 1500);
      return;
    } else {
      oge.durum = "hata";
      oge.hata = j.hata;
    }
  } catch {
    oge.durum = "hata";
    oge.hata = "Sunucuya ulaşılamadı. Sunucunun açık olduğunu kontrol edip görüntüyü yeniden ekleyin.";
  }
  durum.isliyor = false;
  guncelle(oge);
  isle();
}

function guncelle(oge) {
  listeyiCiz();
  if (oge.id === durum.seciliId) { goruntuyuCiz(); kararCiz(); }
}

// Kaldırılan son görüntü bir süre saklanır; "Geri al" ile listeye döner.
let sonKaldirilan = null;

function kaldir(id) {
  const i = durum.ogeler.findIndex((o) => o.id === id);
  if (i < 0) return;
  const [oge] = durum.ogeler.splice(i, 1);
  if (sonKaldirilan?.oge.url) URL.revokeObjectURL(sonKaldirilan.oge.url);
  sonKaldirilan = { oge, sira: i };
  if (durum.seciliId === id) {
    const sonraki = durum.ogeler[i] || durum.ogeler[i - 1];
    durum.seciliId = sonraki ? sonraki.id : null;
  }
  hepsiniCiz();
  bildir(`${oge.ad} listeden kaldırıldı.`, { geriAl: true });
}

function geriAl() {
  if (!sonKaldirilan) return;
  const { oge, sira } = sonKaldirilan;
  sonKaldirilan = null;
  durum.ogeler.splice(Math.min(sira, durum.ogeler.length), 0, oge);
  durum.seciliId = oge.id;
  hepsiniCiz();
  bildir(`${oge.ad} listeye geri alındı.`);
  isle();
}

/* ---------- Bildirim ---------- */

let bildirimZamani = null;

function bildir(metin, { geriAl: geriAlinabilir = false } = {}) {
  const kutu = $("#bildirim");
  $("#bildirim-metin").textContent = metin;
  $("#geri-al").hidden = !geriAlinabilir;
  kutu.hidden = false;
  clearTimeout(bildirimZamani);
  bildirimZamani = setTimeout(() => { kutu.hidden = true; }, geriAlinabilir ? 8000 : 3500);
}

async function ornekleriEkle() {
  const dugmeler = [$("#ornek-ekle"), $("#ornek-ekle-bos")];
  dugmeler.forEach((d) => { d.disabled = true; });
  try {
    const liste = await (await fetch("/api/ornekler")).json();
    const yeni = liste.filter((o) => !durum.ogeler.some((x) => x.ad === o.ad && x.gercek === o.gercek));
    const ilkYeni = durum.ogeler.length;
    for (const o of yeni) {
      const blob = await (await fetch(o.url)).blob();
      ekle(new File([blob], o.ad, { type: blob.type || "image/png" }), o.gercek);
    }
    if (yeni.length) durum.seciliId = durum.ogeler[ilkYeni].id;
    else bildir("Örnek görüntüler zaten listede.");
    hepsiniCiz();
    isle();
  } catch {
    bildir("Örnek görüntüler alınamadı. Sunucunun açık olduğunu kontrol edin.");
  } finally {
    dugmeler.forEach((d) => { d.disabled = false; });
  }
}

/* ---------- Liste ---------- */

// İş listesindeki bir satırın Sonuç ve Skor sütunları
function satirSonucu(o) {
  const s = o.sonuc;
  switch (o.durum) {
    case "bekliyor": return [`<span class="bekliyor">Sırada</span>`, ""];
    case "isleniyor": return [`<span class="bekliyor">İnceleniyor</span>`, ""];
    case "hata": return ["Okunamadı", ""];
    default: return [KISA[s.sinif], yuzde.format(s.skor)];
  }
}

function listeyiCiz() {
  const ul = $("#kuyruk");
  ul.innerHTML = durum.ogeler.map((o) => {
    const [sonuc, skor] = satirSonucu(o);
    const ek = o.durum === "kontrol" ? ", uzman kontrolü gerekli" : "";
    return `
    <li role="option" id="oge-${o.id}" data-id="${o.id}" data-durum="${o.durum}" aria-selected="${o.id === durum.seciliId}"
        ${o.durum === "kontrol" ? 'title="Uzman kontrolü gerekli"' : ""}>
      <span class="ad">${kacis(o.ad).replace(/([._])/g, "$1<wbr>")}</span>
      <span class="sonuc">${sonuc}</span>
      <span class="skor">${skor}<span class="ekran-okuyucu">${ek}</span></span>
    </li>`;
  }).join("");
  if (durum.seciliId) ul.setAttribute("aria-activedescendant", `oge-${durum.seciliId}`);
  else ul.removeAttribute("aria-activedescendant");
  $("#kuyruk-bos").hidden = durum.ogeler.length > 0;

  const n = durum.ogeler.length;
  const say = (...d) => durum.ogeler.filter((o) => d.includes(o.durum)).length;
  const kontrol = say("kontrol"), bekleyen = say("bekliyor", "isleniyor"), hata = say("hata");
  const parcalar = [];
  if (kontrol) parcalar.push(`<span class="kontrol">${kontrol} görüntü uzman kontrolü bekliyor</span>`);
  if (bekleyen) parcalar.push(`${bekleyen} görüntü sırada`);
  if (hata) parcalar.push(`${hata} dosya okunamadı`);
  if (n && !parcalar.length) parcalar.push(`${n} görüntünün hiçbiri kontrol gerektirmiyor`);
  $("#liste-ozet").innerHTML = parcalar.join("<br>");
  $("#csv").disabled = !durum.ogeler.some((o) => o.sonuc);
  ul.querySelector('[aria-selected="true"]')?.scrollIntoView({ block: "nearest" });
}

/* ---------- Görüntüleyici ---------- */

function goruntuyuCiz() {
  const o = secili();
  const sahne = $("#sahne"), filmDurum = $("#film-durum"), alt = $("#film-alt");
  const koseDosya = $("#kose-dosya"), koseModel = $("#kose-model");
  $("#film-bos").hidden = !!o;
  sahne.hidden = !o || !o.url;
  filmDurum.hidden = true;
  koseDosya.hidden = koseModel.hidden = !o;
  if (!o) { alt.dataset.pasif = ""; return; }

  const sira = durum.ogeler.indexOf(o) + 1;
  koseDosya.innerHTML = `<span><b>${kacis(o.ad)}</b></span><span>${sira} / ${durum.ogeler.length}</span>`;
  koseModel.innerHTML = o.sonuc
    ? `<span>${o.sonuc.model ? kacis(o.sonuc.model.ad) : "CNN (Optuna)"}</span><span>${o.sonuc.zaman ? `Tahmin ${kacis(o.sonuc.zaman.slice(11, 16))}` : ""}</span>`
    : "";
  if (!o.url) { filmDurum.hidden = false; filmDurum.textContent = o.hata; alt.dataset.pasif = ""; return; }

  const bt = $("#bt"), bolge = $("#bolge"), harita = $("#harita");
  // 16 bit ya da döndürülmüş dosyalarda sunucu modelin gördüğü görüntüyü geri gönderir
  const kaynak = o.sonuc?.goruntu || o.url;
  if (bt.getAttribute("src") !== kaynak) bt.src = kaynak;
  bt.alt = `BT kesiti: ${o.ad}`;
  if (o.sonuc) {
    harita.src = o.sonuc.harita;
    harita.alt = `Isı haritası: modelin ${o.sonuc.ad} kararında ağırlık verdiği yerler`;
    if (o.sonuc.bolge) {
      bolge.src = o.sonuc.bolge;
      bolge.alt = `Sarı kesikli çizgi: modelin ${o.sonuc.ad} kararındaki odağı`;
    } else {
      bolge.removeAttribute("src");
      bolge.alt = "";
    }
    $("#bolge-metin").textContent = o.sonuc.bolge
      ? "Modelin odağı (yaklaşık alan)"
      : "Normal kararda odak işaretlenmez. Modelin baktığı yerler için ısı haritasına bakın.";
    alt.dataset.normal = String(!o.sonuc.bolge);
    sahne.dataset.gorunum = durum.gorunum;
    delete alt.dataset.pasif;
  } else {
    harita.removeAttribute("src");
    bolge.removeAttribute("src");
    sahne.dataset.gorunum = "bt";
    alt.dataset.pasif = "";
    filmDurum.hidden = false;
    filmDurum.textContent = o.durum === "isleniyor" ? "Görüntü inceleniyor…"
      : durum.model === "hazir" ? "Sırada" : "Model hazırlanıyor, görüntü sırada bekliyor";
  }
  if (bt.complete) boyutla();
}

function boyutla() {
  const bt = $("#bt"), film = $("#film"), sahne = $("#sahne");
  if (!bt.naturalWidth) return;
  const stil = getComputedStyle(film);
  const g = film.clientWidth - parseFloat(stil.paddingLeft) - parseFloat(stil.paddingRight);
  const y = film.clientHeight - parseFloat(stil.paddingTop) - parseFloat(stil.paddingBottom);
  const olcek = Math.min(g / bt.naturalWidth, y / bt.naturalHeight);
  sahne.style.width = `${Math.floor(bt.naturalWidth * olcek)}px`;
  sahne.style.height = `${Math.floor(bt.naturalHeight * olcek)}px`;
}

function gorunumSec(g) {
  durum.gorunum = g;
  document.querySelectorAll("#gorunum button").forEach((b) => b.setAttribute("aria-checked", String(b.dataset.gorunum === g)));
  $("#film-alt").dataset.gorunum = g;
  if (secili()?.sonuc) $("#sahne").dataset.gorunum = g;
}

function yogunlukAyarla(deger) {
  const v = Math.max(0, Math.min(100, deger));
  $("#yogunluk").value = v;
  $("#sahne").style.setProperty("--yogunluk", v / 100);
}

/* ---------- Karar paneli ---------- */

function kararCiz() {
  const k = $("#karar");
  const o = secili();
  if (!o) {
    k.innerHTML = '<p class="soluk">Bir görüntü seçildiğinde modelin sonucu burada yazılır.</p>';
    return;
  }
  const dosya = `<p class="rapor-dosya">${kacis(o.ad)}</p>`;
  if (o.durum === "hata") {
    k.innerHTML = `${dosya}
      <h2 class="sinif">Dosya okunamadı</h2>
      <p class="ozet">${kacis(o.hata)}</p>
      <p style="margin-top:16px"><button class="metin-dugme" type="button" data-kaldir="${o.id}">Listeden kaldır</button></p>`;
    return;
  }
  if (!o.sonuc) {
    k.innerHTML = `${dosya}
      <div class="iskelet" style="width:70%;height:30px;margin-top:12px"></div>
      <div class="iskelet" style="width:50%"></div>
      <p class="soluk" style="margin-top:16px">${o.durum === "isleniyor" ? "Görüntü inceleniyor…" : "Görüntü sırada."}</p>`;
    return;
  }

  const s = o.sonuc;
  const esik = Math.round(s.esik * 100);
  const kontrol = s.kontrol.length
    ? `<div class="kontrol" role="note"><p>Uzman kontrolü gerekli</p>${s.uyarilar.map((u) => `<p>${kacis(u)}</p>`).join("")}</div>`
    : `<p class="kontrol-yok">Uzman kontrolü gerekmiyor: skor eşiğin (%${esik}) üstünde ve karar Normal değil.</p>`;
  const gercek = o.gercek
    ? `<p class="gercek">Örnek görüntü, gerçek sınıfı ${ADLAR[o.gercek]}. ${o.gercek === s.sinif
        ? '<b class="dogru">Tahmin doğru.</b>' : '<b class="yanlis">Tahmin yanlış.</b>'}</p>`
    : "";

  k.innerHTML = `${dosya}
    <h2 class="sinif">${s.ad}</h2>
    <p class="ozet">${s.sinif === "normal" ? "Kanser sınıfı değil." : "Kanser sınıflarından biri."} Model skoru <b>${yuzde.format(s.skor)}</b>.</p>
    ${kontrol}
    ${gercek}
    <h3>Dört sınıfın skorları</h3>
    <table class="skorlar">
      <tbody>${s.olasiliklar.map((p) => `
        <tr${p.sinif === s.sinif ? ' class="en"' : ""}>
          <td>${p.ad}</td>
          <td><span class="cubuk"><span style="width:${(p.olasilik * 100).toFixed(1)}%"></span></span></td>
          <td>${yuzde.format(p.olasilik)}</td>
        </tr>`).join("")}</tbody>
    </table>
    <p class="skor-notu">Skor modelin çıktısıdır, gerçek olasılık değildir. Uyarı eşiği (%${esik}) ${durum.kurallar?.kaynak === "dogrulama" ? "doğrulama kümesinden seçildi" : "varsayılan değerdir"}.</p>
    <h3>${s.ad}</h3>
    <p class="aciklama">${ACIKLAMA[s.sinif]}</p>`;
}

function hepsiniCiz() {
  listeyiCiz();
  goruntuyuCiz();
  kararCiz();
}

function secimiKaydir(adim) {
  if (!durum.ogeler.length) return;
  const i = durum.ogeler.findIndex((o) => o.id === durum.seciliId);
  const yeni = Math.max(0, Math.min(durum.ogeler.length - 1, (i < 0 ? 0 : i + adim)));
  durum.seciliId = durum.ogeler[yeni].id;
  hepsiniCiz();
}

/* ---------- CSV ---------- */

function csvIndir() {
  // Türkçe Excel ondalık virgül ve noktalı virgül ayraç kullanır
  const sayi = (p) => (p * 100).toFixed(1).replace(".", ",");
  const alan = (v) => `"${String(v).replaceAll('"', '""')}"`;
  const baslik = ["Dosya", "Tahmin", "Model skoru (%)", ...SINIFLAR.map((s) => `${ADLAR[s]} (%)`),
    "Uzman kontrolü gerekli", "Uyarılar", "Gerçek sınıf (örnekler)", "Tahmin zamanı", "Model", "Model dosyası SHA-256", "Uyarı eşiği (%)"];
  const satirlar = durum.ogeler.filter((o) => o.sonuc).map((o) => {
    const s = o.sonuc;
    return [o.ad, s.ad, sayi(s.skor), ...s.olasiliklar.map((p) => sayi(p.olasilik)),
      s.kontrol.length ? "Evet" : "Hayır", s.uyarilar.join(" "), o.gercek ? ADLAR[o.gercek] : "",
      s.zaman, s.model ? `${s.model.ad} (${s.model.dosya}, ${s.model.tarih})` : "", s.model ? s.model.sha256 : "", sayi(s.esik)];
  });
  const metin = String.fromCharCode(0xFEFF) + [baslik, ...satirlar].map((r) => r.map(alan).join(";")).join(String.fromCharCode(13, 10));
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([metin], { type: "text/csv;charset=utf-8" }));
  // dosya adında yerel saat (toISOString UTC verir, Türkiye'de 3 saat geri kalırdı)
  const t = new Date(), iki = (n) => String(n).padStart(2, "0");
  a.download = `bt_sonuclari_${t.getFullYear()}-${iki(t.getMonth() + 1)}-${iki(t.getDate())}_${iki(t.getHours())}-${iki(t.getMinutes())}.csv`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  bildir(`${satirlar.length} sonuç CSV olarak indirildi.`);
}

/* ---------- Ekranlar ---------- */

function ekranGoster() {
  const h = location.hash;
  const model = h === "#model" || h.startsWith("#m-");
  $("#ekran-inceleme").hidden = model;
  $("#ekran-model").hidden = !model;
  document.querySelectorAll(".ekranlar a").forEach((a) => {
    if ((a.dataset.ekran === "model") === model) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  });
  document.title = `${model ? "Model bilgisi" : "İnceleme"}: Göğüs BT sınıflandırma`;
  if (model) {
    modelEkraniniCiz().then(() => { if (h.startsWith("#m-")) document.getElementById(h.slice(1))?.scrollIntoView(); });
  } else {
    requestAnimationFrame(boyutla);
  }
}

async function modelEkraniniCiz() {
  const tam = durum.model === "hazir";
  if (durum.modelEkrani === "tam" || (durum.modelEkrani === "katmansiz" && !tam)) return;
  const alan = $("#model-icerik");
  let bilgi, ozet;
  try {
    [bilgi, ozet] = await Promise.all([fetch("/api/model").then((r) => r.json()), fetch("/api/durum").then((r) => r.json())]);
  } catch {
    alan.innerHTML = '<p class="not">Model bilgileri alınamadı. Sunucunun açık olduğunu kontrol edip sayfayı yenileyin.</p>';
    return;
  }
  durum.modelEkrani = bilgi.katmanlar.length ? "tam" : "katmansiz";
  const m = ozet.metrikler;
  const p = bilgi.parametreler;
  const kur = ozet.kurallar;
  const testSayisi = bilgi.bolme.reduce((t, r) => t + r.test, 0);

  const ozetHtml = `
    <section id="m-ozet">
      <h2>Kullanılan model: CNN (Optuna)</h2>
      <p class="giris">Uygulama, hiperparametreleri Optuna ile seçilmiş kendi CNN modelimizi kullanır. Eğitilen altı model arasında doğrulama doğruluğu en yüksek olan buydu. Test sonuçları, ne eğitimde ne de model seçiminde kullanılan ${testSayisi} test görüntüsünde ölçüldü.</p>
      <div class="tablo-kap"><table class="veri">
        <thead><tr><th scope="col">Eğitim acc.</th><th scope="col">Doğrulama acc.</th><th scope="col">Test acc.</th><th scope="col">Balanced acc.</th><th scope="col">MCC</th><th scope="col">Precision</th><th scope="col">Recall</th><th scope="col">F1</th><th scope="col">ROC AUC</th></tr></thead>
        <tbody><tr>
          <td>${yuzde.format(m.train_accuracy)}</td><td>${yuzde.format(m.val_accuracy)}</td><td><b>${yuzde.format(m.accuracy)}</b></td>
          <td>${yuzde.format(m.balanced_accuracy)}</td><td>${ondalik.format(m.mcc)}</td><td>${ondalik.format(m.precision)}</td>
          <td>${ondalik.format(m.recall)}</td><td>${ondalik.format(m.f1)}</td><td>${ondalik.format(m.roc_auc)}</td>
        </tr></tbody>
      </table></div>
      <p class="not">Sınıflar dengesiz olduğu için accuracy'nin yanında balanced accuracy ve MCC'ye de bakılmalı. Precision, recall ve F1 sınıfların macro ortalamasıdır.</p>
    </section>`;

  const raporHtml = `
    <section id="m-rapor">
      <h2>Sınıf bazında sonuçlar</h2>
      <p class="giris">Classification report ve karmaşıklık matrisi, test kümesi üzerinde bu bilgisayarda hesaplanır.</p>
      <div id="rapor-alan"><p class="soluk">Test kümesi inceleniyor…</p></div>
    </section>`;

  const oran = (b) => `${b.toplam} karardan ${b.kontrol} tanesi kontrole gidiyor; ${b.hata} hatalı karardan ${b.yakalanan_hata} tanesi bunların içinde`;
  const kurallarHtml = ozet.durum !== "hazir" ? `
    <section id="m-kurallar">
      <h2>Uyarı kuralları</h2>
      <p class="giris soluk">Model hazırlanıyor; uyarı eşiği doğrulama kümesinden hesaplanınca burada görünecek…</p>
    </section>` : `
    <section id="m-kurallar">
      <h2>Uyarı kuralları</h2>
      <p class="giris">İnceleme ekranında bir karar iki durumda "Uzman kontrolü gerekli" diye işaretlenir. Skor eşiği doğrulama kümesinden seçildi; test kümesindeki rakamlar kuralların ne kadar işe yaradığını gösterir.</p>
      <dl class="ayarlar">
        <dt>Düşük model skoru</dt>
        <dd>Model skoru eşiğin (%${Math.round(kur.esik * 100)}) altındaysa. ${kur.kaynak === "dogrulama"
          ? `Eşik, doğrulama kümesinde üstündeki kararların doğruluğunu en az %${Math.round(kur.hedef * 100)} yapan en küçük değer olarak seçildi (gerçekleşen doğruluk: %${(kur.esik_ustu_dogrulama * 100).toFixed(0)}).`
          : "Veri seti bulunamadığı için varsayılan eşik kullanılıyor."}</dd>
        <dt>Normal kararı</dt>
        <dd>Her Normal kararı. Yanlış bir Normal kararı kanserin kaçırılması demektir. Yanlış Normal kararlarının skorları doğru olanlarınkiyle iç içe olduğu için eşik bunları ayıramıyor.${kur.kesinlik_test
          ? ` Doğrulamadaki ${kur.kesinlik_dogrulama.normal.toplam} Normal kararından ${kur.kesinlik_dogrulama.normal.toplam - kur.kesinlik_dogrulama.normal.dogru}, testteki ${kur.kesinlik_test.normal.toplam} kararından ${kur.kesinlik_test.normal.toplam - kur.kesinlik_test.normal.dogru} tanesi kanserli görüntüydü.` : ""}</dd>
        ${kur.basari_test ? `
        <dt>Doğrulama kümesinde</dt><dd>${oran(kur.basari_dogrulama)}.</dd>
        <dt>Test kümesinde</dt><dd>${oran(kur.basari_test)}. Kontrole gitmeyen kararlarda doğruluk %${(kur.basari_test.kontrolsuz_dogruluk * 100).toFixed(0)}.</dd>` : ""}
      </dl>
      <p class="not">Model skorları kalibre değildir. Sıcaklık ölçekleme denendi; doğrulama kümesinde skorlarla gerçek doğruluk arasındaki farkı azaltmak yerine büyüttüğü (ECE 0,080'den 0,121'e) için kullanılmadı.</p>
    </section>`;

  const sutunlar = [["train_accuracy", "Eğitim acc."], ["val_accuracy", "Doğrulama acc."], ["accuracy", "Test acc."],
    ["balanced_accuracy", "Balanced acc."], ["mcc", "MCC"], ["precision", "Precision"], ["recall", "Recall"], ["f1", "F1"], ["roc_auc", "ROC AUC"]];
  const enIyi = Object.fromEntries(sutunlar.map(([k]) => [k, Math.max(...bilgi.karsilastirma.map((r) => r[k]))]));
  const karsilastirmaHtml = `
    <section id="m-karsilastirma">
      <h2>Modellerin karşılaştırması</h2>
      <p class="giris">Kendi CNN modelimizin iki sürümü (ayarları elle ve Optuna ile seçilen) ve dört transfer learning modeli (ImageNet ağırlıkları, gövde donduruldu). Her sütunun en iyi değeri vurgulu; eğitim doğruluğunun yüksek olması tek başına iyi sayılmadığı için o sütun vurgulanmaz.</p>
      <div class="tablo-kap"><table class="veri">
        <thead><tr><th scope="col">Model</th>${sutunlar.map(([, a]) => `<th scope="col">${a}</th>`).join("")}</tr></thead>
        <tbody>${bilgi.karsilastirma.map((r) => `
          <tr class="${r.model === "cnn_optuna" ? "secili" : ""}">
            <th scope="row" style="font-weight:${r.model === "cnn_optuna" ? 700 : 400}">${MODELLER[r.model]}${r.model === "cnn_optuna" ? ' <span class="uygulamada">(uygulamada)</span>' : ""}</th>
            ${sutunlar.map(([k]) => `<td class="${k !== "train_accuracy" && r[k] === enIyi[k] ? "en-iyi" : ""}">${ondalik.format(r[k])}</td>`).join("")}
          </tr>`).join("")}</tbody>
      </table></div>
      <p class="not">Transfer learning modellerinin gövdesi ince ayar yapılmadan donduruldu. Geride kalmalarının olası nedeni, gövdelerin ImageNet'teki doğal fotoğraflarla eğitilmiş olması; BT kesitleri bunlara benzemiyor. Hazır modellerin en iyisi EfficientNetB0.</p>
    </section>`;

  const odakHtml = odakBolumu(bilgi.harita_olcumu);
  const grafikHtml = `
    <section id="m-grafikler">
      <h2>Grafikler</h2>
      <p class="giris">Eğitim sürecindeki accuracy ve loss değişimi, test kümesindeki karmaşıklık matrisi ve sınıf başına ROC eğrileri.</p>
      <div class="secici" role="group" aria-label="Model seçin">
        ${Object.entries(MODELLER).map(([k, a]) => `<button type="button" data-model="${k}" aria-pressed="${k === "cnn_optuna"}">${a}</button>`).join("")}
      </div>
      <div id="grafik-alan"></div>
    </section>`;

  const toplamParametre = bilgi.katmanlar.reduce((t, k) => t + k.parametre, 0);
  const mimariHtml = `
    <section id="m-mimari">
      <h2>Mimari ve eğitim</h2>
      <p class="giris">Dört evrişim bloğu (Conv → BatchNorm → ReLU → MaxPooling), ardından Global Average Pooling, Dropout, Dense (ReLU), yine Dropout ve dört sınıflı softmax çıkışı. Filtre sayısı her blokta iki katına çıkar.</p>
      <div class="ust-uste">
        <div>
          <h3>Katmanlar</h3>
          ${bilgi.katmanlar.length ? `<div class="tablo-kap katman-tablosu"><table class="veri">
            <thead><tr><th scope="col">Katman</th><th scope="col" class="sol">Tür</th><th scope="col">Çıktı</th><th scope="col">Parametre</th></tr></thead>
            <tbody>${bilgi.katmanlar.map((k) => `<tr><td>${kacis(k.ad)}</td><td class="sol">${k.tur}</td><td>${k.cikti}</td><td>${tamsayi.format(k.parametre)}</td></tr>`).join("")}</tbody>
            <tfoot><tr><td colspan="3">Toplam</td><td>${tamsayi.format(toplamParametre)}</td></tr></tfoot>
          </table></div>` : '<p class="soluk">Model yüklenince katmanlar burada listelenir.</p>'}
        </div>
        <div>
          <h3>Eğitim ayarları</h3>
          <dl class="ayarlar">
            <dt>Optimizer</dt><dd>${p ? `${p.optimizer[0].toUpperCase()}${p.optimizer.slice(1)}, learning rate ${p.ogrenme_orani.toFixed(4).replace(".", ",")}` : "Adam"}</dd>
            <dt>Batch size</dt><dd>${p ? p.batch : 32}</dd>
            ${bilgi.egitim_ayarlari.map((a) => `<dt>${a.ad}</dt><dd>${a.deger}</dd>`).join("")}
          </dl>
        </div>
      </div>
    </section>`;

  const secilen = (a) => {
    if (!p) return "";
    const v = p[a.anahtar];
    if (a.anahtar === "ogrenme_orani") return v.toFixed(4).replace(".", ",");
    if (a.anahtar === "cekirdek") return `${v}×${v}`;
    if (a.anahtar === "optimizer") return v[0].toUpperCase() + v.slice(1);
    return String(v).replace(".", ",");
  };
  const optunaHtml = `
    <section id="m-optuna">
      <h2>Hiperparametre optimizasyonu</h2>
      <p class="giris">Optuna (TPE örnekleyici, Bayesian optimizasyon) ile yedi hiperparametre arandı. Puan doğrulama kaybının en düşük değeriydi; test kümesi aramada kullanılmadı. 25 deneme planlandı; arama 75 dakikalık süre sınırında 19 denemede durdu.${p ? ` En iyi sonuç ${p.deneme} numaralı denemede alındı (Optuna denemeleri 0'dan numaralar; doğrulama kaybı ${p.val_loss.toFixed(3).replace(".", ",")}).` : ""}</p>
      <div class="tablo-kap"><table class="veri">
        <thead><tr><th scope="col">Hiperparametre</th><th scope="col" class="sol">Aranan değerler</th><th scope="col">Seçilen</th></tr></thead>
        <tbody>${bilgi.arama_uzayi.map((a) => `<tr><td>${a.ad}</td><td class="sol">${a.aranan}</td><td><b>${secilen(a)}</b></td></tr>`).join("")}</tbody>
      </table></div>
      <div class="sekil-izgara">
        <figure class="sekil"><img src="/sekiller/optuna_gecmis.png" alt="Denemeler ilerledikçe en iyi doğrulama kaybı 0,91'den 0,73'e indi" loading="lazy"><figcaption>Denemelerde doğrulama kaybı</figcaption></figure>
        <figure class="sekil"><img src="/sekiller/optuna_onem.png" alt="Doğrulama kaybını en çok learning rate etkiledi, kernel size en az" loading="lazy"><figcaption>Hiperparametrelerin etkisi</figcaption></figure>
      </div>
    </section>`;

  const t = (k) => bilgi.bolme.reduce((s, r) => s + r[k], 0);
  const genel = t("egitim") + t("dogrulama") + t("test");
  const veriHtml = `
    <section id="m-veri">
      <h2>Veri bölmesi</h2>
      <p class="giris">Zip'teki ${bilgi.veri_temizligi.zip_dosya} dosyadan ${bilgi.veri_temizligi.birebir_kopya} birebir kopya ve etiketi çelişen ${bilgi.veri_temizligi.celisen_etiket === 1 ? "bir" : bilgi.veri_temizligi.celisen_etiket} görüntü çıkarıldı. Çok benzer kesitler gruplanıp her grup tek bir bölüme konuldu; böylece test kümesinde eğitimdeki görüntülerin kopyası yok. Sınıf oranları her bölümde korundu.</p>
      <div class="tablo-kap"><table class="veri">
        <thead><tr><th scope="col">Sınıf</th><th scope="col">Eğitim</th><th scope="col">Doğrulama</th><th scope="col">Test</th><th scope="col">Toplam</th></tr></thead>
        <tbody>${bilgi.bolme.map((r) => `<tr><td>${r.ad}</td><td>${r.egitim}</td><td>${r.dogrulama}</td><td>${r.test}</td><td>${r.egitim + r.dogrulama + r.test}</td></tr>`).join("")}</tbody>
        <tfoot><tr><td>Toplam</td>${["egitim", "dogrulama", "test"].map((k) => `<td>${t(k)} (${yuzde.format(t(k) / genel)})</td>`).join("")}<td>${genel}</td></tr></tfoot>
      </table></div>
      <p class="not">Veri artırma yalnızca eğitim görüntülerine uygulandı; doğrulama ve test görüntüleri yalnızca 224×224'e boyutlandırıldı.</p>
    </section>`;

  alan.innerHTML = ozetHtml + raporHtml + kurallarHtml + karsilastirmaHtml + grafikHtml + odakHtml + mimariHtml + optunaHtml + veriHtml;
  grafikleriCiz("cnn_optuna");
  raporuYukle();
}

/* Modelin odağının ölçümü (harita_olcumu.py, sonuclar/harita_olcumu.json) */
function odakBolumu(o) {
  if (!o) {
    return `<section id="m-odak"><h2>Modelin odağı</h2>
      <p class="not">Ölçüm sonucu bulunamadı. <b>python harita_olcumu.py</b> çalıştırıldığında burada görünecek; o zamana kadar odak sınırı %50 alınır.</p></section>`;
  }
  const y0 = new Intl.NumberFormat("tr-TR", { style: "percent", maximumFractionDigits: 0 });
  const iki = new Intl.NumberFormat("tr-TR", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  const e = o.secilen_esik;
  const sec = (b) => o.kumeler[b].satirlar.find((r) => r.esik === e);
  const v = sec("dogrulama"), t = sec("test");
  const dv = o.kumeler.dogrulama.akciger_disi, dt = o.kumeler.test.akciger_disi;
  const kat = t.dusus / t.rastgele_dusus;
  const satir = (i) => {
    const rv = o.kumeler.dogrulama.satirlar[i], rt = o.kumeler.test.satirlar[i];
    return `<tr${rv.esik === e ? ' class="secili"' : ""}>
      <td>%${Math.round(rv.esik * 100)}</td><td>${y0.format(rt.alan)}</td>
      <td>${ondalik.format(rt.dusus)}</td><td>${ondalik.format(rt.rastgele_dusus)}</td>
      <td${rv.esik === e ? ' class="en-iyi"' : ""}>${iki.format(rv.alan_basina_etki)}</td><td>${iki.format(rt.alan_basina_etki)}</td>
      <td>${y0.format(rt.akciger_ici)}</td></tr>`;
  };
  return `
    <section id="m-odak">
      <h2>Modelin odağı</h2>
      <p class="giris">İnceleme ekranındaki kesikli çizgi, Grad-CAM haritasında en yüksek değerin en az %${Math.round(e * 100)} kadarı olan alanı çevirir.
        Veri setinde tümörlerin yeri işaretli olmadığı için odağın tümörü doğru gösterip göstermediği ölçülemez. Ölçülebilen iki şey var:
        odak modelin kararını gerçekten taşıyor mu, ve akciğerin içine düşüyor mu. Ölçüm ${o.kumeler.dogrulama.n} doğrulama ve ${o.kumeler.test.n} test görüntüsünde yapıldı.</p>
      <h3>Odak kararı gerçekten taşıyor</h3>
      <p>Testte odak bulanıklaştırılınca modelin skoru ortalama ${ondalik.format(t.dusus)} düştü. Aynı şekil ve büyüklükteki alan görüntünün
        rastgele bir yerinde bulanıklaştırılınca düşüş ${ondalik.format(t.rastgele_dusus)} oldu: odağın etkisi yaklaşık ${Math.round(kat)} kat.
        Görüntülerin ${y0.format(t.rastgeleden_etkili)} kadarında odak rastgele alandan daha etkiliydi.</p>
      <h3>Odağın yaklaşık yarısı akciğer dışında</h3>
      <p>Akciğer, görüntüde gri tonlara göre bulundu (çevresindeki 8 piksel dahil). Testte odağın ortalama ${y0.format(t.akciger_ici)} kadarı
        akciğerin içindeydi; görüntülerin ${y0.format(t.cogu_akcigerde)} kadarında odağın çoğu akciğerdeydi. Kalbin ve büyük damarların
        bulunduğu orta bölge (mediasten) ve akciğer kökü maskeye dahil değil; skuamöz hücreli karsinom çoğunlukla akciğer köküne yakın, büyük hava yollarında başlar.
        Vücudun kenarına ya da görüntünün köşelerine düşen odak ise modelin anlamsız ipuçları kullandığını gösterir.</p>
      <h3>Akciğer dışı odak hatayı göstermiyor</h3>
      <p>Odağının çoğu akciğer dışında kalan kararların doğruluğu testte ${yuzde.format(dt.dis_dogruluk)} (${dt.dis_sayi} görüntü), diğerlerininki
        ${yuzde.format(dt.ic_dogruluk)} (${dt.ic_sayi} görüntü). Doğrulamada ${yuzde.format(dv.dis_dogruluk)} ve ${yuzde.format(dv.ic_dogruluk)}.
        Odağın akciğer dışında olması daha fazla hata anlamına gelmediği için bir uyarı kuralı olarak kullanılmadı. Odak akciğer içine de kırpılmadı: bu, modelin
        gerçekte baktığı yeri gizlerdi. Modelin akciğere bakmasını sağlamanın yolu, onu yalnızca akciğer bölgesi kırpılmış görüntülerle
        yeniden eğitmektir.</p>
      <h3>Odak sınırının seçimi</h3>
      <p>Uyarı eşiğinde olduğu gibi sınır doğrulama kümesinden seçildi: rastgele alana göre fazladan skor düşüşünün odak alanına oranı
        (birim alan başına karara etki) en yüksek olan sınır. Test kümesi yalnızca raporlandı.</p>
      <div class="tablo-kap"><table class="veri">
        <thead><tr><th scope="col">Sınır</th><th scope="col">Odak alanı (test)</th><th scope="col">Skor düşüşü (test)</th>
          <th scope="col">Rastgele alanda (test)</th><th scope="col">Alan başına etki (doğrulama)</th><th scope="col">Alan başına etki (test)</th>
          <th scope="col">Akciğer içi (test)</th></tr></thead>
        <tbody>${o.kumeler.dogrulama.satirlar.map((_, i) => satir(i)).join("")}</tbody>
      </table></div>
      <p class="not">Odak alanı görüntünün yüzde kaçı olduğunu, skor düşüşü odak bulanıklaştırılınca modelin skorundaki ortalama düşüşü gösterir. Ölçüm kodu: harita_olcumu.py.</p>
    </section>`;
}

function grafikleriCiz(model) {
  const ad = MODELLER[model];
  document.querySelectorAll("#m-grafikler .secici button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.model === model)));
  $("#grafik-alan").innerHTML = `
    <figure class="sekil"><img src="/sekiller/${model}_egitim.png" alt="${ad}: epoch'lara göre eğitim ve doğrulama accuracy ve loss eğrileri"><figcaption>${ad}: accuracy ve loss değişimi</figcaption></figure>
    <div class="sekil-izgara">
      <figure class="sekil"><img src="/sekiller/${model}_cm.png" alt="${ad}: test kümesindeki karmaşıklık matrisi"><figcaption>Karmaşıklık matrisi</figcaption></figure>
      <figure class="sekil"><img src="/sekiller/${model}_roc.png" alt="${ad}: sınıf başına ROC eğrileri ve AUC değerleri"><figcaption>ROC eğrileri</figcaption></figure>
    </div>`;
}

async function raporuYukle() {
  const alan = $("#rapor-alan");
  if (durum.model !== "hazir") {
    alan.innerHTML = '<p class="soluk">Model yükleniyor; hazır olunca rapor hesaplanacak…</p>';
    setTimeout(() => { if ($("#rapor-alan")) raporuYukle(); }, 2000);
    return;
  }
  const yanit = await fetch("/api/rapor");
  const r = await yanit.json();
  if (!yanit.ok) { alan.innerHTML = `<p class="not">${kacis(r.hata)}</p>`; return; }

  const satir = (ad, d) => `<td>${ad}</td><td>${ondalik.format(d.precision)}</td><td>${ondalik.format(d.recall)}</td><td>${ondalik.format(d["f1-score"])}</td><td>${tamsayi.format(d.support)}</td>`;
  const mx = r.karmasiklik;
  const enBuyuk = Math.max(...mx.flat());
  const normal = SINIFLAR.indexOf("normal");
  const kacan = mx.reduce((t, s, i) => t + (i === normal ? 0 : s[normal]), 0);
  const hucre = (v, kosegen) => {
    const a = v / enBuyuk;
    const zemin = kosegen ? `rgba(20,26,24,${0.1 + a * 0.9})` : v ? `rgba(163,38,27,${0.15 + a * 0.6})` : "#F1F3F2";
    const renk = (kosegen && a > 0.45) || (!kosegen && a > 0.5) ? "#fff" : "var(--murekkep)";
    return `<span class="h" style="background:${zemin};color:${renk}">${v}</span>`;
  };
  alan.innerHTML = `
    <div class="yan-yana">
      <div class="tablo-kap"><table class="veri">
        <thead><tr><th scope="col">Sınıf</th><th scope="col">Precision</th><th scope="col">Recall</th><th scope="col">F1-score</th><th scope="col">Destek</th></tr></thead>
        <tbody>${r.siniflar.map((s) => `<tr>${satir(s.ad, s)}</tr>`).join("")}</tbody>
        <tfoot>
          <tr><td>Accuracy</td><td></td><td></td><td>${ondalik.format(r.accuracy)}</td><td>${tamsayi.format(r.ozet[0].support)}</td></tr>
          ${r.ozet.map((o) => `<tr>${satir(o.ad, o)}</tr>`).join("")}
        </tfoot>
      </table></div>
      <div>
        <div class="matris" role="img"
             aria-label="Karmaşıklık matrisi: satırlar gerçek sınıf, sütunlar tahmin. ${kacan} kanserli görüntü Normal tahmin edildi.">
          <span></span>${SINIFLAR.map((s) => `<span class="bas">${KISA[s]}</span>`).join("")}
          ${mx.map((s, i) => `<span class="satir-bas">${KISA[SINIFLAR[i]]}</span>${s.map((v, j) => hucre(v, i === j)).join("")}`).join("")}
        </div>
        <p class="eksen">Satır: gerçek sınıf, sütun: modelin tahmini. Köşegendeki gri kutular doğru, kırmızılar hatalı tahminler.</p>
      </div>
    </div>
    <p class="not">${kacan} kanserli görüntü Normal olarak tahmin edildi. Normal kararlarının her zaman uzman kontrolüne gönderilmesinin nedeni bu (bkz. Uyarı kuralları).</p>`;
}

/* ---------- Olaylar ---------- */

function olaylar() {
  $("#ekle").addEventListener("click", () => $("#dosya").click());
  $("#dosya").addEventListener("change", (e) => { dosyalariEkle(e.target.files); e.target.value = ""; });
  $("#ornek-ekle").addEventListener("click", ornekleriEkle);
  $("#ekle-bos").addEventListener("click", () => $("#dosya").click());
  $("#ornek-ekle-bos").addEventListener("click", ornekleriEkle);
  $("#csv").addEventListener("click", csvIndir);
  $("#kisayol-dugme").addEventListener("click", () => $("#kisayollar").showModal());
  $("#geri-al").addEventListener("click", geriAl);
  // Sonuçlar yalnızca bu sayfada tutulduğu için kapatmadan önce sor
  window.addEventListener("beforeunload", (e) => {
    if (durum.ogeler.some((o) => o.sonuc)) { e.preventDefault(); e.returnValue = ""; }
  });

  $("#kuyruk").addEventListener("click", (e) => {
    const li = e.target.closest("li");
    if (!li) return;
    durum.seciliId = Number(li.dataset.id);
    hepsiniCiz();
  });
  $("#karar").addEventListener("click", (e) => {
    const b = e.target.closest("[data-kaldir]");
    if (b) kaldir(Number(b.dataset.kaldir));
  });
  $("#gorunum").addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (b) gorunumSec(b.dataset.gorunum);
  });
  $("#gorunum").addEventListener("keydown", (e) => {
    if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
    e.preventDefault();
    const sira = ["bolge", "bt", "harita"];
    const i = (sira.indexOf(durum.gorunum) + (e.key === "ArrowRight" ? 1 : 2)) % 3;
    gorunumSec(sira[i]);
    $(`#gorunum [data-gorunum="${sira[i]}"]`).focus();
  });
  $("#yogunluk").addEventListener("input", (e) => yogunlukAyarla(Number(e.target.value)));
  $("#bt").addEventListener("load", boyutla);
  new ResizeObserver(boyutla).observe($("#film"));

  $("#model-icerik").addEventListener("click", (e) => {
    const b = e.target.closest("[data-model]");
    if (b) grafikleriCiz(b.dataset.model);
  });
  window.addEventListener("hashchange", ekranGoster);

  // Sürükle bırak: bütün pencere bırakma alanı
  let derinlik = 0;
  const dosyaVar = (e) => [...(e.dataTransfer?.types || [])].includes("Files");
  window.addEventListener("dragenter", (e) => { if (!dosyaVar(e)) return; derinlik++; $("#birak").hidden = false; });
  window.addEventListener("dragleave", (e) => { if (!dosyaVar(e)) return; if (--derinlik <= 0) { derinlik = 0; $("#birak").hidden = true; } });
  window.addEventListener("dragover", (e) => { if (dosyaVar(e)) e.preventDefault(); });
  window.addEventListener("drop", (e) => {
    if (!dosyaVar(e)) return;
    e.preventDefault();
    derinlik = 0;
    $("#birak").hidden = true;
    if (location.hash === "#model" || location.hash.startsWith("#m-")) location.hash = "#inceleme";
    dosyalariEkle(e.dataTransfer.files);
  });

  // Klavye kısayolları (yalnızca inceleme ekranında, açık pencere yokken)
  document.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z" && sonKaldirilan && !e.target.matches?.("input, textarea")) {
      e.preventDefault(); geriAl(); return;
    }
    if ($("#ekran-inceleme").hidden || $("#kisayollar").open || e.ctrlKey || e.metaKey || e.altKey) return;
    const hedef = e.target;
    const aralik = hedef.matches?.('input[type="range"]');
    if (hedef.matches?.('input[type="text"], textarea, select')) return;
    switch (e.key) {
      case "ArrowDown": case "ArrowUp":
        if (aralik) return;
        e.preventDefault(); secimiKaydir(e.key === "ArrowDown" ? 1 : -1); break;
      case "1": gorunumSec("bolge"); break;
      case "b": case "B": gorunumSec(durum.gorunum === "bolge" ? "bt" : "bolge"); break;
      case "2": gorunumSec("bt"); break;
      case "3": gorunumSec("harita"); break;
      case "[": yogunlukAyarla(Number($("#yogunluk").value) - 10); break;
      case "]": yogunlukAyarla(Number($("#yogunluk").value) + 10); break;
      case "o": case "O": e.preventDefault(); $("#dosya").click(); break;
      case "Delete": if (durum.seciliId !== null) { e.preventDefault(); kaldir(durum.seciliId); } break;
      case "?": e.preventDefault(); $("#kisayollar").showModal(); break;
    }
  });
}

olaylar();
yogunlukAyarla(75);
gorunumSec(durum.gorunum);
hepsiniCiz();
ekranGoster();
durumuYokla();
fetch("/api/ornekler").then((r) => r.json()).then((l) => {
  if (!l.length) { $("#ornek-ekle").hidden = true; $("#ornek-ekle-bos").hidden = true; }
}).catch(() => {});
