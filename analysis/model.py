"""2026 başarı sırasının geçen yıla göre değişimini tahmin eder.

Hedef: log(sira_2026) - log(sira_2025). Girdiler yalnızca tercihten ÖNCE
bilinenlerdir (2026 taban puanı, yerleşen ve doluluk kullanılmaz).

Kullanım (proje kök klasöründen): python analysis/model.py
"""
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupShuffleSplit
from torch import nn

VERI = Path("data/processed/programlar.parquet")
OUT = Path("outputs/findings")
SEED = 42
KATEGORIK = ["seviye", "puanTuru", "universiteTuru", "bursOraniAdi",
             "ogrenimTuruAdi", "ilAdi", "birimGrupAdi"]


def hazirla(df):
    x = pd.DataFrame(index=df.index)
    l1, l2, l3 = (np.log(df[f"basariSirasi{i}"]) for i in (1, 2, 3))
    x["log_sira_2025"] = l1
    x["degisim_2024_2025"] = l1 - l2
    x["degisim_2023_2024"] = l2 - l3
    x["log_kontenjan"] = np.log1p(df["kontenjan"])
    x["kontenjan_degisimi"] = np.log1p(df["kontenjan"]) - np.log1p(df["gk1"])
    for c in ["prof", "doc", "dou", "arGor", "ucret"]:
        x[c] = df[c]
    for c in KATEGORIK:
        x[c] = df[c].astype("category")
    y = np.log(df["basariSirasi"]) - l1
    return x, y


def bol(gruplar, oran):
    """Aynı üniversite iki tarafa birden düşmez (veri sızıntısını önler)."""
    s = GroupShuffleSplit(n_splits=1, test_size=oran, random_state=SEED)
    return next(s.split(gruplar, groups=gruplar))


def mlp_girdisi(x, egitim):
    """Ölçekleme ve doldurma değerleri yalnızca eğitim verisinden hesaplanır."""
    sayisal = x.drop(columns=KATEGORIK).astype(float)
    ort = sayisal.iloc[egitim].median()
    eksik = sayisal.isna().astype(float).add_suffix("_eksik")
    sayisal = sayisal.fillna(ort).fillna(0)
    mu, sd = sayisal.iloc[egitim].mean(), sayisal.iloc[egitim].std().replace(0, 1)
    tek_sicak = pd.get_dummies(x[KATEGORIK], dtype=float)
    return pd.concat([(sayisal - mu) / sd, eksik, tek_sicak], axis=1).to_numpy("float32")


def mlp_egit(X, y, egitim, dogrulama):
    torch.manual_seed(SEED)
    X = torch.from_numpy(X)
    y = torch.from_numpy(y.to_numpy("float32"))
    model = nn.Sequential(
        nn.Linear(X.shape[1], 128), nn.ReLU(), nn.Dropout(0.2),
        nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.2),
        nn.Linear(64, 1))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    kayip = nn.L1Loss()
    en_iyi, agirlik, sabir = np.inf, None, 0
    for _ in range(200):
        model.train()
        for parti in torch.as_tensor(egitim)[torch.randperm(len(egitim))].split(256):
            opt.zero_grad()
            kayip(model(X[parti]).squeeze(1), y[parti]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            d = kayip(model(X[dogrulama]).squeeze(1), y[dogrulama]).item()
        if d < en_iyi:
            en_iyi, sabir = d, 0
            agirlik = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            sabir += 1
        if sabir == 15:  # erken durdurma
            break
    model.load_state_dict(agirlik)
    model.eval()
    with torch.no_grad():
        return model(X).squeeze(1).numpy()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(VERI)
    df = df.dropna(subset=["basariSirasi", "basariSirasi1"]).reset_index(drop=True)
    x, y = hazirla(df)
    gruplar = df["universiteAdi"].to_numpy()

    kalan, test = bol(gruplar, 0.15)
    e, d = bol(gruplar[kalan], 0.18)
    egitim, dogrulama = kalan[e], kalan[d]

    def lgbm(**ek):
        m = lgb.LGBMRegressor(n_estimators=2000, learning_rate=0.03, num_leaves=31,
                              random_state=SEED, verbose=-1, **ek)
        m.fit(x.iloc[egitim], y.iloc[egitim], eval_X=x.iloc[dogrulama], eval_y=y.iloc[dogrulama],
              callbacks=[lgb.early_stopping(50, verbose=False)])
        return m

    ana = lgbm(objective="mae")
    medyan = y.iloc[egitim].groupby(df["puanTuru"].iloc[egitim]).median()
    tahmin = {
        "gecen_yil": np.zeros(len(df)),
        "puan_turu_medyani": df["puanTuru"].map(medyan).fillna(0).to_numpy(),
        "lightgbm": ana.predict(x),
        "mlp": mlp_egit(mlp_girdisi(x, egitim), y, egitim, dogrulama),
    }

    gercek = df["basariSirasi"].to_numpy()
    metrik = []
    for ad, t in tahmin.items():
        sira = df["basariSirasi1"].to_numpy() * np.exp(t)
        metrik.append({
            "model": ad,
            "mae_log": np.abs(t[test] - y.to_numpy()[test]).mean(),
            "medyan_yuzde_hata": np.median(np.abs(sira[test] - gercek[test]) / gercek[test]) * 100,
        })
    metrik = pd.DataFrame(metrik)
    metrik.to_csv(OUT / "metrikler.csv", index=False)
    print(f"Eğitim {len(egitim)}, doğrulama {len(dogrulama)}, test {len(test)}")
    print(metrik.round(3).to_string(index=False))

    # Belirsizlik bandı (%10-%90) ve SHAP katkıları
    alt = lgbm(objective="quantile", alpha=0.1).predict(x)
    ust = lgbm(objective="quantile", alpha=0.9).predict(x)
    s25 = df["basariSirasi1"].to_numpy()
    sonuc = df[["kilavuzKodu", "puanTuru", "universiteTuru", "basariSirasi", "basariSirasi1"]].copy()
    sonuc["tahmin_lgbm"] = s25 * np.exp(tahmin["lightgbm"])
    sonuc["tahmin_mlp"] = s25 * np.exp(tahmin["mlp"])
    sonuc["alt_sinir"] = s25 * np.exp(np.minimum(alt, ust))
    sonuc["ust_sinir"] = s25 * np.exp(np.maximum(alt, ust))
    sonuc["kume_bolme"] = "egitim"
    sonuc.loc[dogrulama, "kume_bolme"] = "dogrulama"
    sonuc.loc[test, "kume_bolme"] = "test"
    sonuc.to_parquet(OUT / "tahminler.parquet", index=False)

    t = sonuc.loc[test]
    kapsama = t["basariSirasi"].between(t["alt_sinir"], t["ust_sinir"]).mean()
    print(f"\nTestte %80 bandın gerçek kapsaması: {kapsama:.1%}")
    hata = (t["tahmin_lgbm"] - t["basariSirasi"]).abs() / t["basariSirasi"] * 100
    analiz = hata.groupby([t["universiteTuru"], t["puanTuru"]]).agg(["median", "count"])
    analiz.to_csv(OUT / "hata_analizi.csv")
    print(analiz.round(1).to_string())

    shap = ana.predict(x.iloc[test], pred_contrib=True)[:, :-1]
    onem = pd.Series(np.abs(shap).mean(axis=0), index=x.columns).sort_values(ascending=False)
    onem.to_csv(OUT / "shap_onem.csv", header=["ortalama_mutlak_shap"])
    print("\nEn etkili 5 girdi:\n", onem.head().round(3).to_string())


if __name__ == "__main__":
    main()
