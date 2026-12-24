"""Çalıştırma (proje kök klasöründen): python -m streamlit run app/app.py"""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="YÖK Atlas 2026", layout="wide")


@st.cache_data
def yukle():
    return pd.read_parquet("outputs/findings/dashboard.parquet")


df = yukle()
st.title("YÖK Atlas 2026: tercih eğilimleri")

with st.sidebar:
    st.header("Filtreler")
    for sutun, etiket in [("seviye", "Seviye"), ("puanTuru", "Puan türü"),
                          ("universiteTuru", "Üniversite türü"), ("birimGrupAdi", "Bölüm")]:
        secim = st.multiselect(etiket, sorted(df[sutun].dropna().unique()))
        if secim:
            df = df[df[sutun].isin(secim)]
    sadece_test = st.checkbox("Yalnız test verisi (modelin görmediği)", value=True)

if df.empty:
    st.warning("Bu filtrelerle program yok.")
    st.stop()

# Görünüm 1: il özeti. Bir ile tıklayınca diğer görünümler süzülür.
st.subheader("İllere göre ortalama doluluk")
il = (df.groupby("ilAdi")["doluluk"].agg(["mean", "count"])
      .sort_values("count", ascending=False).head(20).sort_values("mean").reset_index())
fig = px.bar(il, x="ilAdi", y="mean", hover_data=["count"],
             labels={"ilAdi": "İl (program sayısı en çok 20)", "mean": "Doluluk"})
olay = st.plotly_chart(fig, on_select="rerun", key="il", width="stretch")
secili_iller = [p["x"] for p in olay.selection.points]
if secili_iller:
    df = df[df["ilAdi"].isin(secili_iller)]
    st.caption("Seçili il: " + ", ".join(secili_iller) + " (kaldırmak için grafiğe çift tıkla)")

# Görünüm 2: tahmin ve gerçek. Noktaya tıklayınca ayrıntı açılır.
st.subheader("Tahmin ve gerçek başarı sırası (LightGBM)")
t = df.dropna(subset=["tahmin_lgbm", "basariSirasi"])
if sadece_test:
    t = t[t["kume_bolme"] == "test"]
t = t.assign(hata_yuzde=(t["tahmin_lgbm"] - t["basariSirasi"]).abs() / t["basariSirasi"] * 100)

secili_kod = None
if t.empty:
    st.info("Bu seçimde tahmini olan program yok.")
else:
    fig = px.scatter(t, x="basariSirasi", y="tahmin_lgbm", color=t["hata_yuzde"].clip(0, 30),
                     log_x=True, log_y=True, custom_data=["kilavuzKodu"],
                     hover_data=["universiteAdi", "birimAdi"],
                     labels={"basariSirasi": "Gerçek sıra", "tahmin_lgbm": "Tahmin",
                             "color": "Hata % (en çok 30)"})
    sinir = [t["basariSirasi"].min(), t["basariSirasi"].max()]
    fig.add_trace(go.Scatter(x=sinir, y=sinir, mode="lines", name="kusursuz tahmin",
                             line={"dash": "dash", "color": "gray"}, showlegend=False))
    olay = st.plotly_chart(fig, on_select="rerun", key="sacilim", width="stretch")
    if olay.selection.points:
        secili_kod = olay.selection.points[0].get("customdata", [None])[0]

# Ayrıntı: belirsizlik bandı
satir = t[t["kilavuzKodu"] == secili_kod]
if not satir.empty:
    s = satir.iloc[0]
    st.markdown(f"**{s.universiteAdi}: {s.birimAdi}**")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("2025 sırası", f"{s.basariSirasi1:,.0f}")
    k2.metric("2026 gerçek", f"{s.basariSirasi:,.0f}")
    k3.metric("Tahmin", f"{s.tahmin_lgbm:,.0f}")
    k4.metric("%80 tahmin bandı", f"{s.alt_sinir:,.0f} – {s.ust_sinir:,.0f}")

# Görünüm 3: program tablosu (il seçimiyle birlikte süzülür)
st.subheader("Programlar")
st.dataframe(df[["universiteAdi", "birimAdi", "ilAdi", "puanTuru", "kontenjan", "doluluk",
                 "basariSirasi", "tahmin_lgbm", "kume", "anomali"]],
             hide_index=True, width="stretch")
