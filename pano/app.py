import json
import os
import time
from pathlib import Path

import altair as alt
import pandas as pd
import requests
import streamlit as st

API = os.environ.get("API_URL", "http://localhost:8000")
SAHNELER = Path(__file__).resolve().parents[1] / "sahneler"
SINIF_ADLARI = {"car": "otomobil", "van": "kamyonet", "bus": "otobüs", "others": "diğer",
                "truck": "kamyon", "motorcycle": "motosiklet"}
TUR_ADLARI = {"yanlis_yon": "Yanlış yön", "kirmizi_isik": "Kırmızı ışık"}

st.set_page_config(page_title="Trafik analizi", layout="wide")


def api(yol, **kw):
    r = requests.get(f"{API}{yol}", timeout=30, **kw)
    r.raise_for_status()
    return r


with st.sidebar:
    st.header("Yeni analiz")
    try:
        s = api("/saglik").json()
        st.caption(f"API bağlı · model: {Path(s['model']).name} · izleyici: {Path(s['izleyici']).stem}")
    except Exception as e:
        st.error(f"API'ye ulaşılamadı: {API}")
        st.stop()
    dosya = st.file_uploader("Video", type=["mp4", "avi", "mov", "mkv"])
    hazir = ["(yok)"] + sorted(p.stem for p in SAHNELER.glob("*.json"))
    secim = st.selectbox("Sahne ayarı", hazir, help="Sayım çizgisi, şeritler, hız kalibrasyonu ve ışık ayarı")
    sahne_metin = "{}" if secim == "(yok)" else (SAHNELER / f"{secim}.json").read_text(encoding="utf-8")
    sahne_metin = st.text_area("Sahne JSON", sahne_metin, height=180)
    maks = st.number_input("En fazla kare (0 = hepsi)", 0, 100000, 0, step=250)
    if st.button("Analiz et", type="primary", disabled=dosya is None):
        try:
            json.loads(sahne_metin)
        except json.JSONDecodeError:
            st.error("Sahne JSON geçersiz")
            st.stop()
        r = requests.post(f"{API}/analizler", files={"video": (dosya.name, dosya.getvalue())},
                          data={"sahne": sahne_metin, "maks_kare": str(maks)}, timeout=300)
        r.raise_for_status()
        is_id = r.json()["id"]
        cubuk = st.progress(0.0, "sırada")
        while True:
            d = api(f"/analizler/{is_id}").json()
            cubuk.progress(float(d["ilerleme"] or 0), d["durum"])
            if d["durum"] in ("bitti", "hata"):
                break
            time.sleep(1)
        if d["durum"] == "hata":
            st.error(d["hata"])
        st.session_state["secili"] = is_id

st.title("Trafik analizi")
liste = api("/analizler").json()
bitenler = [i for i in liste if i["durum"] == "bitti"]
if not bitenler:
    st.info("Henüz biten analiz yok. Soldan bir video yükle.")
    st.stop()
idler = [i["id"] for i in bitenler]
varsayilan = idler.index(st.session_state["secili"]) if st.session_state.get("secili") in idler else 0
is_id = st.selectbox("Analiz", idler, index=varsayilan,
                     format_func=lambda i: f"{i} · {time.strftime('%d.%m %H:%M', time.localtime(next(x['olusturma'] for x in bitenler if x['id'] == i)))}")

sonuc = api(f"/analizler/{is_id}/sonuc").json()
olaylar = api(f"/analizler/{is_id}/olaylar").json()
ihlaller = [o for o in olaylar if o["tur"] != "sayim"]
hizlar = list(sonuc.get("hizlar", {}).values())

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Sayılan araç", sum(sonuc["sayim"].values()))
k2.metric("Takip edilen iz", sonuc["iz_sayisi"])
k3.metric("İhlal", len(ihlaller))
k4.metric("Ortanca hız", f"{pd.Series(hizlar).median():.0f} km/sa" if hizlar else "kalibrasyon yok")
k5.metric("İşlem hızı (kare/sn)", sonuc["islem_fps"])

sol, sag = st.columns(2)
with sol:
    st.subheader("Sınıf bazında sayım")
    if sonuc["sayim"]:
        df = pd.DataFrame([{"sınıf": SINIF_ADLARI.get(k, k), "adet": v} for k, v in sonuc["sayim"].items()])
        st.altair_chart(alt.Chart(df).mark_bar().encode(x=alt.X("sınıf:N", sort="-y", axis=alt.Axis(labelAngle=0)), y="adet:Q"), use_container_width=True)
    else:
        st.caption("Çizgiyi geçen araç yok")
    dk = sonuc.get("dakikalik", {})
    if dk:
        satir = [{"dakika": int(m) + 1, "sınıf": SINIF_ADLARI.get(c, c), "adet": n} for m, v in dk.items() for c, n in v.items()]
        st.subheader("Dakika başına geçen araç")
        st.altair_chart(alt.Chart(pd.DataFrame(satir)).mark_bar().encode(x=alt.X("dakika:O", axis=alt.Axis(labelAngle=0)), y="adet:Q", color="sınıf:N"),
                        use_container_width=True)
with sag:
    st.subheader("Hız dağılımı")
    if hizlar:
        df = pd.DataFrame({"hız (km/sa)": hizlar})
        st.altair_chart(alt.Chart(df).mark_bar().encode(alt.X("hız (km/sa):Q", bin=alt.Bin(step=5)), y=alt.Y("count()", title="araç")),
                        use_container_width=True)
        st.caption("Hız, sahne kalibrasyonundaki ölçülere bağlı bir tahmindir.")
    else:
        st.caption("Bu sahnede hız kalibrasyonu yok")

st.subheader("İşaretli video")
try:
    st.video(api(f"/analizler/{is_id}/video").content)
except requests.HTTPError:
    st.caption("Video kaydedilmemiş")

st.subheader("İhlaller")
if not ihlaller:
    st.caption("İhlal yok")
else:
    st.dataframe(pd.DataFrame([{"tür": TUR_ADLARI.get(o["tur"], o["tur"]), "iz": o["iz"],
                                "sınıf": SINIF_ADLARI.get(o["sinif"], o["sinif"]), "zaman (sn)": o["zaman_sn"]}
                               for o in ihlaller]), use_container_width=True, hide_index=True)
    sutunlar = st.columns(3)
    for i, o in enumerate(ihlaller[:12]):
        if o.get("goruntu"):
            sutunlar[i % 3].image(api(f"/analizler/{is_id}/goruntu/{o['goruntu']}").content,
                                  caption=f"{TUR_ADLARI.get(o['tur'], o['tur'])} · iz {o['iz']} · {o['zaman_sn']} sn")
