"""Doluluk tahmini, üniversite/bölüm kümeleri ve harita verisi.

Kullanım (export.py'den sonra, proje kökünden): python analysis/extra.py
Not: ham verideki gk1, gk2, gk3 sütunları 2025, 2024, 2023 kontenjanlarıdır.
"""
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import requests
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import mean_absolute_error, roc_auc_score, silhouette_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

F = Path("outputs/findings")
SEED = 42
GEO_URL = "https://raw.githubusercontent.com/cihadturhan/tr-geojson/master/geo/tr-cities-utf8.json"
KATEGORIK = ["seviye", "puanTuru", "universiteTuru", "bursOraniAdi",
             "ogrenimTuruAdi", "ilAdi", "birimGrupAdi"]


def yukle():
    df = pd.read_parquet("data/processed/programlar.parquet")
    ham = pd.concat([pd.read_csv(f"data/raw/{ad}.csv", low_memory=False)[["kilavuzKodu", "gk2", "gk3"]]
                     for ad in ("lisans", "onlisans")])
    return df.merge(ham, on="kilavuzKodu", how="left", validate="1:1")


def doluluk_tahmini(df):
    """Yalnız tercihten önce bilinenlerle 2026 doluluğunu tahmin eder."""
    d = df.dropna(subset=["doluluk"]).reset_index(drop=True)
    x = pd.DataFrame({"log_kontenjan": np.log1p(d["kontenjan"])})
    for yil, k in (("2025", "gk1"), ("2024", "gk2"), ("2023", "gk3")):
        x[f"kontenjan_degisimi_{yil}"] = np.log1p(d["kontenjan"]) - np.log1p(d[k])
    for i in (1, 2, 3):
        x[f"log_sira{i}"] = np.log(d[f"basariSirasi{i}"])
        x[f"puan{i}"] = d[f"minPuan{i}"]
    for c in ["prof", "doc", "dou", "arGor", "ucret"]:
        x[c] = d[c]
    for c in KATEGORIK:
        x[c] = d[c].astype("category")
    y = d["doluluk"].clip(0, 1)
    bos = (y < 1).astype(int)

    # Aynı üniversite hem eğitimde hem testte bulunmasın
    g = d["universiteAdi"].to_numpy()
    kalan, test = next(GroupShuffleSplit(1, test_size=0.15, random_state=SEED).split(g, groups=g))
    e, v = next(GroupShuffleSplit(1, test_size=0.18, random_state=SEED).split(g[kalan], groups=g[kalan]))
    egitim, dogrulama = kalan[e], kalan[v]

    ayar = dict(n_estimators=2000, learning_rate=0.02, num_leaves=31, random_state=SEED, verbose=-1)
    dur = [lgb.early_stopping(100, verbose=False)]
    reg = lgb.LGBMRegressor(**ayar)
    reg.fit(x.iloc[egitim], y.iloc[egitim],
            eval_X=x.iloc[dogrulama], eval_y=y.iloc[dogrulama], callbacks=dur)
    sinif = lgb.LGBMClassifier(**ayar)
    sinif.fit(x.iloc[egitim], bos.iloc[egitim],
              eval_X=x.iloc[dogrulama], eval_y=bos.iloc[dogrulama], callbacks=dur)

    t_dol = np.clip(reg.predict(x), 0, 1)
    risk = sinif.predict_proba(x)[:, 1]

    # Baseline: aynı seviye ve üniversite türünün eğitim ortalaması
    grup = ["seviye", "universiteTuru"]
    ort = (d.iloc[egitim][grup].assign(y=y.iloc[egitim], b=bos.iloc[egitim])
           .groupby(grup)[["y", "b"]].mean())
    taban = d[grup].join(ort, on=grup).fillna({"y": y.iloc[egitim].mean(), "b": bos.iloc[egitim].mean()})
    # Güçlü baseline: geçen yıl taban sırası oluşmayan program yine boş kalır
    gecen = d["basariSirasi1"].isna().astype(int)
    ort2 = y.iloc[egitim].groupby(gecen.iloc[egitim]).mean()
    bos2 = bos.iloc[egitim].groupby(gecen.iloc[egitim]).mean()
    metrik = pd.DataFrame([
        {"model": "Baseline (tür ortalaması)",
         "doluluk_mae": mean_absolute_error(y.iloc[test], taban["y"].iloc[test]),
         "bos_kalma_auc": roc_auc_score(bos.iloc[test], taban["b"].iloc[test])},
        {"model": "Geçen yıl dolmadıysa (kural)",
         "doluluk_mae": mean_absolute_error(y.iloc[test], gecen.iloc[test].map(ort2)),
         "bos_kalma_auc": roc_auc_score(bos.iloc[test], gecen.iloc[test].map(bos2))},
        {"model": "LightGBM",
         "doluluk_mae": mean_absolute_error(y.iloc[test], t_dol[test]),
         "bos_kalma_auc": roc_auc_score(bos.iloc[test], risk[test])},
    ])
    metrik.to_csv(F / "doluluk_metrik.csv", index=False)
    print(metrik.round(3).to_string(index=False))

    kume = np.full(len(d), "egitim", dtype=object)
    kume[dogrulama], kume[test] = "dogrulama", "test"
    return pd.DataFrame({"kilavuzKodu": d["kilavuzKodu"], "tahmin_doluluk": t_dol,
                         "bos_riski": risk, "doluluk_bolme": kume})


def grup_kumele(df, anahtar, en_az):
    """Üniversiteleri ya da bölümleri ortak profillerine göre kümeler."""
    t = df.assign(
        puan=df.groupby("puanTuru")["minPuan"].rank(pct=True).fillna(0),
        bos=(df["doluluk"] < 1).astype(float),
        kadro=df[["prof", "doc", "dou"]].sum(axis=1))
    o = t.groupby(anahtar).agg(program=("kilavuzKodu", "size"), puan_yuzdelik=("puan", "mean"),
                               doluluk=("doluluk", "mean"), dolmayan_orani=("bos", "mean"),
                               kontenjan=("kontenjan", "sum"), kadro=("kadro", "mean"))
    o = o[o["program"] >= en_az].dropna()
    x = o.assign(program=np.log1p(o["program"]), kontenjan=np.log1p(o["kontenjan"]),
                 kadro=np.log1p(o["kadro"]))
    x = StandardScaler().fit_transform(x)
    skor = {k: silhouette_score(x, KMeans(k, n_init=20, random_state=SEED).fit_predict(x))
            for k in range(3, 7)}
    k = max(skor, key=skor.get)
    o["kume"] = KMeans(k, n_init=20, random_state=SEED).fit_predict(x)
    o["x"], o["y"] = PCA(2, random_state=SEED).fit_transform(x).T
    o["silhouette"] = skor[k]
    print(f"{anahtar}: {len(o)} kayıt, k={k}, silhouette={skor[k]:.3f}")
    return o.reset_index()


def harita_indir():
    geo = requests.get(GEO_URL, timeout=60)
    geo.raise_for_status()
    geo = geo.json()
    for f in geo["features"]:
        ad = f["properties"]["name"].replace("i", "İ").replace("ı", "I").upper()
        f["properties"]["name"] = {"AFYON": "AFYONKARAHİSAR"}.get(ad, ad)
    (F / "tr_iller.json").write_text(json.dumps(geo, ensure_ascii=False), encoding="utf-8")


def main():
    F.mkdir(parents=True, exist_ok=True)
    df = yukle()
    ek = df[["kilavuzKodu", "gk1", "gk2", "gk3"]].merge(
        doluluk_tahmini(df), on="kilavuzKodu", how="left")
    ek.to_parquet(F / "ek.parquet", index=False)
    grup_kumele(df, "universiteAdi", 5).to_csv(F / "universite_kume.csv", index=False)
    grup_kumele(df, "birimGrupAdi", 10).to_csv(F / "bolum_kume.csv", index=False)
    harita_indir()
    print("Tamam ->", F)


if __name__ == "__main__":
    main()
