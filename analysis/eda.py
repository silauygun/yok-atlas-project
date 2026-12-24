"""Keşifsel veri analizi: grafikler ve özet tablolar.

Kullanım (proje kök klasöründen): python analysis/eda.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # pencere açmadan dosyaya çiz
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

VERI = Path("data/processed/programlar.parquet")
OUT = Path("outputs/figures")


def kaydet(ad: str) -> None:
    plt.tight_layout()
    plt.savefig(OUT / f"{ad}.png", dpi=150)
    plt.close()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(VERI)
    sns.set_theme(style="whitegrid")

    # 1) Eksik değer oranları
    eksik = df.isna().mean().mul(100).round(1)
    eksik = eksik[eksik > 0].sort_values(ascending=False)
    eksik.to_csv(OUT / "eksik_oranlari.csv", header=["eksik_yuzde"])

    # 2) Üniversite türüne göre dolmayan program oranı
    plt.figure(figsize=(9, 5))
    sns.barplot(data=df, x="universiteTuru", y="dolmadi", hue="seviye", errorbar=None)
    plt.ylabel("Dolmayan program oranı")
    plt.xlabel("")
    kaydet("dolmayan_uni_turu")

    # 3) Puan türüne göre taban puan dağılımı
    plt.figure(figsize=(9, 5))
    sns.boxplot(data=df, x="puanTuru", y="minPuan")
    plt.ylabel("Taban puan (2026)")
    plt.xlabel("Puan türü")
    kaydet("puan_dagilimi")

    # 4) Program sayısı en yüksek 15 ilde doluluk (yurt dışı/bilinmeyen dahil olabilir)
    iller = df["ilAdi"].value_counts().head(15).index
    il_doluluk = df[df["ilAdi"].isin(iller)].groupby("ilAdi")["doluluk"].mean().sort_values()
    plt.figure(figsize=(9, 6))
    il_doluluk.plot.barh()
    plt.xlabel("Ortalama program doluluğu")
    plt.ylabel("")
    kaydet("il_doluluk")

    # 5) Geçen yılki sıra ile bu yılki sıra (tahmin için baseline fikri)
    iki_yil = df.dropna(subset=["basariSirasi", "basariSirasi1"])
    g = sns.relplot(data=iki_yil, x="basariSirasi1", y="basariSirasi",
                    col="puanTuru", col_wrap=3, s=8,
                    facet_kws={"sharex": False, "sharey": False})
    g.set(xscale="log", yscale="log")
    g.set_axis_labels("2025 başarı sırası", "2026 başarı sırası")
    g.savefig(OUT / "sira_2025_2026.png", dpi=150)
    plt.close("all")

    print(eksik.head(10))
    print(df.groupby(["seviye", "universiteTuru"])["dolmadi"].mean().round(3))
    print("Sıra korelasyonu (Spearman):",
          round(iki_yil["basariSirasi"].corr(iki_yil["basariSirasi1"], method="spearman"), 3))


if __name__ == "__main__":
    main()
