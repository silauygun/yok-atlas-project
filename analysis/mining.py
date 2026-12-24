"""Klasik madencilik: KMeans kümeleme ve Isolation Forest anomali tespiti.

Kullanım (proje kök klasöründen): python analysis/mining.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

VERI = Path("data/processed/programlar.parquet")
OUT = Path("outputs/findings")
SEED = 42


def ozellik_hazirla(df: pd.DataFrame) -> pd.DataFrame:
    x = pd.DataFrame(index=df.index)
    # Puan türleri birbiriyle kıyaslanamaz: her türün kendi içinde yüzdelik (1 = en yüksek)
    # Taban puanı olmayan (çoğu dolmayan) programlar en alta (0) yazılır
    x["puan_yuzdelik"] = df.groupby("puanTuru")["minPuan"].rank(pct=True).fillna(0)
    x["doluluk"] = df["doluluk"].clip(0, 1.2)
    x["log_kontenjan"] = np.log1p(df["kontenjan"])
    x["log_kadro"] = np.log1p(df[["prof", "doc", "dou"]].sum(axis=1))
    return x


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(VERI)
    # Dolmayan programlar da analizde kalmalı, o yüzden minPuan boş olanlar atılmaz
    df = df.dropna(subset=["doluluk", "puanTuru"]).reset_index(drop=True)
    X = StandardScaler().fit_transform(ozellik_hazirla(df))

    # Küme sayısını silhouette skoruna göre seç
    skorlar = {}
    # k=2 yalnızca "doldu / dolmadı" ayrımını verdiği için (silhouette 0.45) 3ten başlanır
    for k in range(3, 9):
        etiket = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit_predict(X)
        skorlar[k] = silhouette_score(X, etiket, sample_size=5000, random_state=SEED)
        print(f"k={k} silhouette={skorlar[k]:.3f}")
    en_iyi = max(skorlar, key=skorlar.get)
    df["kume"] = KMeans(n_clusters=en_iyi, n_init=10, random_state=SEED).fit_predict(X)

    # Anomali: skor ne kadar yüksekse program o kadar sıra dışı
    orman = IsolationForest(n_estimators=300, contamination=0.02, random_state=SEED).fit(X)
    df["anomali_skoru"] = -orman.score_samples(X)
    df["anomali"] = (orman.predict(X) == -1).astype(int)

    df[["kilavuzKodu", "kume", "anomali_skoru", "anomali"]].to_parquet(
        OUT / "kume_anomali.parquet", index=False)
    pd.Series(skorlar, name="silhouette").rename_axis("k").to_csv(OUT / "silhouette.csv")

    ozet = ozellik_hazirla(df).assign(kume=df["kume"]).groupby("kume").mean()
    ozet["program_sayisi"] = df["kume"].value_counts()
    ozet.to_csv(OUT / "kume_ozeti.csv")
    print("\nSeçilen k:", en_iyi)
    print(ozet.round(2).to_string())
    print("\nEn sıra dışı 5 program:")
    print(df.nlargest(5, "anomali_skoru")[
        ["universiteAdi", "birimAdi", "kontenjan", "doluluk"]].to_string(index=False))


if __name__ == "__main__":
    main()
