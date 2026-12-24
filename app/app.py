"""Çalıştırma (proje kök klasöründen): python -m streamlit run app/app.py"""
import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="YÖK Atlas 2026", layout="wide")
F = "outputs/findings"
YILLAR = {"basariSirasi3": "2023", "basariSirasi2": "2024",
          "basariSirasi1": "2025", "basariSirasi": "2026"}


@st.cache_data
def yukle():
    return pd.read_parquet(f"{F}/dashboard.parquet"), pd.read_csv(f"{F}/metrikler.csv")


def yuzde(x):
    return f"%{x * 100:.1f}".replace(".", ",")


df, metrik = yukle()
st.title("YÖK Atlas 2026: üniversite ve bölüm tercih eğilimleri")

with st.sidebar:
    st.header("Filtreler")
    for sutun, etiket in [("seviye", "Seviye"), ("puanTuru", "Puan türü"),
                          ("universiteTuru", "Üniversite türü"), ("birimGrupAdi", "Bölüm")]:
        secim = st.multiselect(etiket, sorted(df[sutun].dropna().unique()))
        if secim:
            df = df[df[sutun].isin(secim)]

if df.empty:
    st.warning("Bu filtrelerle program yok.")
    st.stop()

kesfet, bos, kumeler, tahmin, egilim, tercih, harita, doluluk_t, grup = st.tabs([
    "Keşfet", "1. Dolmayan programlar", "2. Kümeler ve sıra dışılar",
    "3. Sıra tahmini", "4. Bölüm eğilimleri", "Sıramla nereye girebilirim?",
    "Türkiye haritası", "Doluluk tahmini", "Üniversite ve bölüm kümeleri"])

with kesfet:
    st.subheader("İllere göre ortalama doluluk")
    il = (df.groupby("ilAdi")["doluluk"].agg(["mean", "count"])
          .sort_values("count", ascending=False).head(20).sort_values("mean").reset_index())
    fig = px.bar(il, x="ilAdi", y="mean", hover_data=["count"],
                 labels={"ilAdi": "İl (program sayısı en çok 20)", "mean": "Doluluk"})
    olay = st.plotly_chart(fig, on_select="rerun", key="il", width="stretch")
    secili_iller = [p["x"] for p in olay.selection.points]
    liste = df[df["ilAdi"].isin(secili_iller)] if secili_iller else df
    st.caption("Bir ile tıklayınca tablo süzülür; çift tıklayınca seçim kalkar.")
    st.dataframe(liste[["universiteAdi", "birimAdi", "ilAdi", "puanTuru", "kontenjan",
                        "doluluk", "basariSirasi", "tahmin_lgbm", "kume", "anomali"]],
                 hide_index=True, width="stretch")

with bos:
    st.subheader("Hangi programlar dolmuyor; üniversite türüne göre fark var mı?")
    d = df.dropna(subset=["doluluk"]).assign(dolmadi=lambda t: (t["doluluk"] < 1).astype(int))
    tur = d.groupby(["universiteTuru", "seviye"])["dolmadi"].mean().reset_index()
    st.plotly_chart(px.bar(tur, x="universiteTuru", y="dolmadi", color="seviye", barmode="group",
                           labels={"universiteTuru": "", "dolmadi": "Dolmayan program oranı"}),
                    width="stretch")
    genel = d.groupby("universiteTuru")["dolmadi"].mean()
    st.info("Bulgu: seçili programların " + yuzde(d["dolmadi"].mean()) + " kadarında boş kontenjan var. "
            + "En yüksek oran " + genel.idxmax() + " (" + yuzde(genel.max()) + "), en düşük "
            + genel.idxmin() + " (" + yuzde(genel.min()) + ").")
    b = d.groupby("birimGrupAdi")["dolmadi"].agg(["mean", "count"])
    b = b[b["count"] >= 20].nlargest(15, "mean").sort_values("mean").reset_index()
    if not b.empty:
        st.plotly_chart(px.bar(b, x="mean", y="birimGrupAdi", orientation="h", hover_data=["count"],
                               title="Dolmama oranı en yüksek bölümler (en az 20 program)",
                               labels={"mean": "Dolmayan oranı", "birimGrupAdi": ""}),
                        width="stretch")

with kumeler:
    st.subheader("Programlar hangi profillerde kümeleniyor, hangileri sıra dışı?")
    k = df.dropna(subset=["kume"]).assign(kume=lambda t: t["kume"].astype(int).astype(str))
    if k.empty:
        st.info("Bu seçimde küme bilgisi yok.")
    else:
        ozet = k.groupby("kume").agg(program=("kilavuzKodu", "size"), doluluk=("doluluk", "mean"),
                                     medyan_kontenjan=("kontenjan", "median"),
                                     medyan_sira=("basariSirasi", "median"))
        st.dataframe(ozet.round(2), width="stretch")
        pay = k.groupby(["universiteTuru", "kume"]).size().rename("program").reset_index()
        pay["oran"] = pay["program"] / pay.groupby("universiteTuru")["program"].transform("sum")
        st.plotly_chart(px.bar(pay, x="universiteTuru", y="oran", color="kume",
                               category_orders={"kume": sorted(k["kume"].unique())},
                               labels={"universiteTuru": "", "oran": "Kümelerin payı"}),
                        width="stretch")
        en_bos = ozet["doluluk"].idxmin()
        st.info(f"Bulgu: doluluğu en düşük küme {en_bos} (ortalama {yuzde(ozet.loc[en_bos, 'doluluk'])}). "
                "Kümeler keskin ayrılmıyor (silhouette yaklaşık 0,36).")
        st.markdown("**En sıra dışı 15 program (Isolation Forest)**")
        st.dataframe(k.nlargest(15, "anomali_skoru")[
            ["universiteAdi", "birimAdi", "kontenjan", "doluluk", "basariSirasi", "anomali_skoru"]],
            hide_index=True, width="stretch")

with tahmin:
    st.subheader("2026 başarı sırası tahmin edilebilir mi?")
    st.dataframe(metrik.round(3), hide_index=True)
    m = metrik.set_index("model")["medyan_yuzde_hata"]
    st.info(f"Bulgu: medyan sıra hatası LightGBM'de %{m['lightgbm']:.1f}, derin öğrenmede (MLP) "
            f"%{m['mlp']:.1f}, 'geçen yılın sırası' tahmininde %{m['gecen_yil']:.1f}.")
    st.caption("Model, 2026'daki genel kaymayı başka üniversitelerin 2026 sonuçlarından öğrenir.")
    sadece_test = st.checkbox("Yalnız test verisi (modelin görmediği)", value=True)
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
        fig.add_trace(go.Scatter(x=sinir, y=sinir, mode="lines", showlegend=False,
                                 line={"dash": "dash", "color": "gray"}))
        olay = st.plotly_chart(fig, on_select="rerun", key="sacilim", width="stretch")
        if olay.selection.points:
            secili_kod = olay.selection.points[0].get("customdata", [None])[0]
        st.caption("Bir noktaya tıklayınca tahmin bandı açılır.")

    satir = t[t["kilavuzKodu"] == secili_kod]
    if not satir.empty:
        s = satir.iloc[0]
        st.markdown(f"**{s.universiteAdi}: {s.birimAdi}**")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("2025 sırası", f"{s.basariSirasi1:,.0f}")
        k2.metric("2026 gerçek", f"{s.basariSirasi:,.0f}")
        k3.metric("Tahmin", f"{s.tahmin_lgbm:,.0f}")
        k4.metric("%80 tahmin bandı", f"{s.alt_sinir:,.0f} – {s.ust_sinir:,.0f}")

with egilim:
    st.subheader("2023'ten 2026'ya hangi bölümler yükseldi, hangileri geriledi?")
    # Yalnız dört yılda da sırası olan programlar: aynı program kümesi karşılaştırılır
    e = df.dropna(subset=list(YILLAR) + ["birimGrupAdi"]).copy()
    e["log_degisim"] = np.log(e["basariSirasi"] / e["basariSirasi3"])
    # Tüm sistemdeki kaymayı çıkar: aynı seviye ve puan türünün medyanına göre
    tum = yukle()[0].dropna(subset=list(YILLAR))
    genel = np.log(tum["basariSirasi"] / tum["basariSirasi3"]).groupby(
        [tum["seviye"], tum["puanTuru"]]).median().rename("genel")
    e = e.join(genel, on=["seviye", "puanTuru"])
    e["goreli"] = e["log_degisim"] - e["genel"]
    g = e.groupby("birimGrupAdi")["goreli"].agg(["median", "count"])
    g = g[g["count"] >= 10]
    g["iyilesme"] = (1 - np.exp(g["median"])) * 100
    if g.empty:
        st.info("Bu seçimde en az 10 programı olan bölüm yok; filtreyi genişletin.")
    else:
        uc = pd.concat([g.nlargest(10, "iyilesme"), g.nsmallest(10, "iyilesme")])
        uc = uc[~uc.index.duplicated()].sort_values("iyilesme").reset_index()
        uc["yon"] = np.where(uc["iyilesme"] > 0, "yükselen", "gerileyen")
        fig = px.bar(uc, x="iyilesme", y="birimGrupAdi", color="yon", orientation="h",
                     hover_data=["count"], height=600,
                     color_discrete_map={"yükselen": "#2ca02c", "gerileyen": "#d62728"},
                     category_orders={"birimGrupAdi": uc["birimGrupAdi"].tolist()[::-1]},
                     labels={"iyilesme": "Başarı sırasında göreli iyileşme (%)", "birimGrupAdi": ""})
        st.plotly_chart(fig, width="stretch")
        st.info(f"Bulgu: göreli olarak en çok yükselen bölüm {g['iyilesme'].idxmax()}, "
                f"en çok gerileyen {g['iyilesme'].idxmin()}.")
        st.caption("Pozitif değer, bölümün sırası kendi puan türünün geneline göre iyileşmiş demektir. "
                   "Dört yılın birinde sırası olmayan (ör. dolmayan veya yeni) programlar dahil değildir.")
        secim = st.multiselect("Yıllara göre karşılaştır", sorted(g.index),
                               default=[g["iyilesme"].idxmax(), g["iyilesme"].idxmin()]
                               if len(g) > 1 else list(g.index))
        if secim:
            y = e[e["birimGrupAdi"].isin(secim)].groupby("birimGrupAdi")[list(YILLAR)].median()
            y = y.rename(columns=YILLAR).reset_index().melt(
                "birimGrupAdi", var_name="yil", value_name="sira")
            fig = px.line(y, x="yil", y="sira", color="birimGrupAdi", markers=True,
                          labels={"yil": "", "sira": "Medyan başarı sırası", "birimGrupAdi": "Bölüm"})
            fig.update_yaxes(autorange="reversed")
            fig.update_xaxes(type="category")
            st.plotly_chart(fig, width="stretch")

with tercih:
    st.subheader("Sıramla nereye girebilirim?")
    a, b, c, dd = st.columns(4)
    puan = a.selectbox("Puan türü", ["SAY", "EA", "SÖZ", "DİL", "TYT"],
                       help="TYT: önlisans; diğerleri: lisans")
    sira = b.number_input("Başarı sıran", min_value=1, max_value=3_000_000, value=None, step=1000)
    iller = c.multiselect("İl (boşsa hepsi)", sorted(df["ilAdi"].dropna().unique()))
    turler = dd.multiselect("Üniversite türü (boşsa hepsi)",
                            sorted(df["universiteTuru"].dropna().unique()))
    if sira is None:
        st.info("Başarı sıranı yazıp Enter'a bas. Soldaki filtreler (üniversite türü, bölüm) de geçerlidir.")
    else:
        u = df[(df["puanTuru"] == puan) & df["basariSirasi"].notna()]
        if iller:
            u = u[u["ilAdi"].isin(iller)]
        if turler:
            u = u[u["universiteTuru"].isin(turler)]
        # oran: programın son yerleşen sırası / senin sıran (1'den küçükse senden iyi)
        oran = u["basariSirasi"] / sira
        u = u.assign(durum=pd.cut(oran, [0.85, 1.0, 1.15, 2.0], right=False,
                                  labels=["Zorlayıcı", "Sınırda", "Daha rahat"]))
        u = u.dropna(subset=["durum"]).sort_values("basariSirasi")
        if u.empty:
            st.warning("Bu aralıkta program bulunamadı; filtreleri genişlet.")
        else:
            # Bölümün 2023-2026 eğilimi (4. sekmedeki ölçüyle aynı, tüm veriden)
            h = yukle()[0].dropna(subset=list(YILLAR) + ["birimGrupAdi"])
            h = h.assign(d=np.log(h["basariSirasi"] / h["basariSirasi3"]))
            h["d"] -= h.groupby(["seviye", "puanTuru"])["d"].transform("median")
            g = h.groupby("birimGrupAdi")["d"].agg(["median", "count"])
            g = g[g["count"] >= 10]["median"]
            egim = u["birimGrupAdi"].map(g)
            u["bolum_egilimi"] = np.select([egim < -0.05, egim > 0.05, egim.notna()],
                                           ["↑ yükseliyor", "↓ geriliyor", "→ durağan"], "veri az")
            sayi = u["durum"].value_counts()
            for kolon, ad in zip(st.columns(3), ["Zorlayıcı", "Sınırda", "Daha rahat"]):
                kolon.metric(ad, int(sayi.get(ad, 0)))
            secim = st.radio("Göster", ["Sınırda", "Zorlayıcı", "Daha rahat"], horizontal=True)
            st.dataframe(
                u[u["durum"] == secim][["universiteAdi", "universiteTuru", "birimAdi", "ilAdi", "kontenjan",
                                        "basariSirasi", "bolum_egilimi"]],
                hide_index=True, width="stretch",
                column_config={"universiteAdi": "Üniversite", "universiteTuru": "Tür", "birimAdi": "Program", "ilAdi": "İl",
                               "kontenjan": "Kontenjan", "basariSirasi": "2026 son sıra",
                               "bolum_egilimi": "Bölüm eğilimi"})
        st.caption("2026 yerleştirme sonuçlarına göredir, gelecek yıl için garanti değildir. "
                   "Özel koşulları ÖSYM kılavuzundan kontrol et. Sırası oluşmayan programlar listede yoktur.")


@st.cache_data
def yukle_ek():
    geo = json.load(open(f"{F}/tr_iller.json", encoding="utf-8"))
    return (pd.read_parquet(f"{F}/ek.parquet"), geo, pd.read_csv(f"{F}/doluluk_metrik.csv"),
            pd.read_csv(f"{F}/universite_kume.csv"), pd.read_csv(f"{F}/bolum_kume.csv"))


ek, geo, d_metrik, uni_kume, bolum_kume = yukle_ek()
tam = df.merge(ek, on="kilavuzKodu", how="left")

with harita:
    st.subheader("İl bazlı eğilimler")
    olcu = st.radio("Gösterge", ["Doluluk (2026)", "Dolmayan program oranı (2026)",
                                 "Kontenjan değişimi (2023-2026)", "Sıra değişimi (2023-2026)"],
                    horizontal=True)
    h = tam.assign(dolmayan=(tam["doluluk"] < 1).where(tam["doluluk"].notna()).astype(float))
    if olcu.startswith("Kontenjan"):
        # Yalnız iki yılda da açık olan programlar karşılaştırılır
        h = h.dropna(subset=["gk3"])
        o = h.groupby("ilAdi")[["kontenjan", "gk3"]].sum()
        deger, adet = (o["kontenjan"] / o["gk3"] - 1), h.groupby("ilAdi").size()
        renk, not_ = "RdBu", "Mavi: kontenjan artmış, kırmızı: azalmış."
    elif olcu.startswith("Sıra"):
        h = h.dropna(subset=["basariSirasi", "basariSirasi3"])
        h = h.assign(d=np.log(h["basariSirasi"] / h["basariSirasi3"]))
        h["d"] -= h.groupby(["seviye", "puanTuru"])["d"].transform("median")
        deger, adet = 1 - np.exp(h.groupby("ilAdi")["d"].median()), h.groupby("ilAdi").size()
        renk, not_ = "RdBu", "Mavi: ildeki programların sırası genele göre iyileşmiş."
    else:
        sutun = "doluluk" if olcu.startswith("Doluluk") else "dolmayan"
        deger, adet = h.groupby("ilAdi")[sutun].mean(), h.groupby("ilAdi").size()
        renk = ["#C6DBEF", "#08306B"] if sutun == "doluluk" else ["#FDD0A2", "#7F2704"]
        not_ = "Koyu renk daha yüksek değeri gösterir."
    m = pd.DataFrame({"deger": deger, "program": adet}).dropna().reset_index()
    m = m[m["ilAdi"].isin([f["properties"]["name"] for f in geo["features"]])]
    if m.empty:
        st.info("Bu seçimde haritada gösterilecek il yok.")
    else:
        fig = px.choropleth_map(
            m, geojson=geo, locations="ilAdi", featureidkey="properties.name", color="deger",
            color_continuous_scale=renk, map_style="white-bg", center={"lat": 39.0, "lon": 35.3},
            zoom=4.6, height=520, hover_data={"program": True, "deger": ":.1%"},
            color_continuous_midpoint=0 if renk == "RdBu" else None,
            labels={"deger": "Değer", "ilAdi": "İl", "program": "Program"})
        fig.update_traces(marker_line_color="#666666", marker_line_width=0.6)
        fig.update_layout(margin={"l": 0, "r": 0, "t": 0, "b": 0},
                          coloraxis_colorbar_tickformat=".0%")
        st.plotly_chart(fig, width="stretch")
        st.caption(not_ + " KKTC ve yurt dışı haritada yoktur. Sınırlar: cihadturhan/tr-geojson.")

with doluluk_t:
    st.subheader("Hangi programın boş kalacağı önceden tahmin edilebilir mi?")
    st.dataframe(d_metrik.round(3), hide_index=True, column_config={
        "model": "Model", "doluluk_mae": "Doluluk hatası (MAE)", "bos_kalma_auc": "Boş kalma AUC"})
    st.caption("Girdiler yalnız tercihten önce bilinenlerdir (kontenjan, geçmiş yıl sıra ve puanları, "
               "bölüm, il, kadro). Test üniversiteleri eğitimde yoktur.")
    r_ = tam[tam["doluluk_bolme"] == "test"]
    if r_.empty:
        st.info("Bu seçimde test programı yok.")
    else:
        st.markdown("**Boş kalma riski en yüksek 20 program (test verisi)**")
        st.dataframe(r_.nlargest(20, "bos_riski")[
            ["universiteAdi", "birimAdi", "ilAdi", "bos_riski", "tahmin_doluluk", "doluluk"]],
            hide_index=True, width="stretch", column_config={
                "universiteAdi": "Üniversite", "birimAdi": "Program", "ilAdi": "İl",
                "bos_riski": st.column_config.NumberColumn("Boş kalma olasılığı", format="percent"),
                "tahmin_doluluk": st.column_config.NumberColumn("Tahmin edilen doluluk", format="percent"),
                "doluluk": st.column_config.NumberColumn("Gerçek doluluk", format="percent")})

with grup:
    st.subheader("Üniversiteler ve bölümler nasıl kümeleniyor?")
    ne = st.radio("Kümelenen", ["Üniversiteler", "Bölümler"], horizontal=True)
    tablo, ad = (uni_kume, "universiteAdi") if ne == "Üniversiteler" else (bolum_kume, "birimGrupAdi")
    tablo = tablo.assign(kume=tablo["kume"].astype(str))
    fig = px.scatter(tablo, x="x", y="y", color="kume", hover_name=ad, height=520,
                     hover_data={"x": False, "y": False, "program": True,
                                 "doluluk": ":.0%", "dolmayan_orani": ":.0%"},
                     category_orders={"kume": sorted(tablo["kume"].unique())},
                     labels={"x": "Bileşen 1", "y": "Bileşen 2", "kume": "Küme"})
    st.plotly_chart(fig, width="stretch")
    st.dataframe(tablo.groupby("kume")[["program", "puan_yuzdelik", "doluluk", "dolmayan_orani",
                                        "kontenjan", "kadro"]].mean().round(2), width="stretch")
    st.caption(f"KMeans, silhouette = {tablo['silhouette'].iloc[0]:.2f}. Eksenler PCA ile iki boyuta "
               "indirgenmiştir. Sol filtreler bu sekmeyi etkilemez.")

st.divider()
st.caption("Veri: YÖK Atlas 2026 tercih kılavuzu · Veri Madenciliği ve Görselleştirme dönem projesi")
