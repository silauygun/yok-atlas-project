"""Dashboard'un okuyacağı tek tabloyu hazırlar (veri sözleşmesi).

Kullanım (mining.py ve model.py'den sonra): python analysis/export.py
"""
import pandas as pd

F = "outputs/findings"

df = pd.read_parquet("data/processed/programlar.parquet")[
    ["kilavuzKodu", "seviye", "universiteAdi", "universiteTuru", "ilAdi",
     "birimAdi", "birimGrupAdi", "puanTuru", "kontenjan", "doluluk",
     "basariSirasi2", "basariSirasi3"]]
kume = pd.read_parquet(f"{F}/kume_anomali.parquet")
tahmin = pd.read_parquet(f"{F}/tahminler.parquet").drop(columns=["puanTuru", "universiteTuru"])

df = df.merge(kume, on="kilavuzKodu", how="left", validate="1:1")
df = df.merge(tahmin, on="kilavuzKodu", how="left", validate="1:1")
df.to_parquet(f"{F}/dashboard.parquet", index=False)
print(df.shape, "->", f"{F}/dashboard.parquet")
