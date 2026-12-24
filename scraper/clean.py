"""Lisans ve önlisans ham verisini temizleyip tek tabloda birleştirir.

Kullanım (proje kök klasöründen): python src/features/clean.py
"""
from pathlib import Path

import pandas as pd

RAW = Path("data/raw")
OUT = Path("data/processed")


def puan_duzelt(seri: pd.Series) -> pd.Series:
    """'55.969.717' -> 559.69717. Puanlar 100-600 arası olduğu için
    ilk üç rakam tam kısımdır. '0' değeri 'puan yok' demektir."""
    rakam = seri.astype("string").str.replace(r"[.,]", "", regex=True)
    sayi = pd.to_numeric(rakam, errors="coerce").astype("float64")
    sonuc = sayi / 10.0 ** (rakam.str.len().astype("float64") - 3)
    return sonuc.where(sayi > 0)


def oku(dosya: str, seviye: str) -> pd.DataFrame:
    df = pd.read_csv(RAW / dosya, low_memory=False)
    df["seviye"] = seviye
    return df


def temizle(df: pd.DataFrame) -> pd.DataFrame:
    for s in ["", "1", "2", "3"]:
        df[f"minPuan{s}"] = puan_duzelt(df[f"minPuan{s}"])

    # Boş akademik kadro = 0 kişi (varsayım: veri sözlüğüne yaz)
    for c in ["prof", "doc", "dou", "arGor"]:
        df[c] = df[c].fillna(0).astype(int)

    df["bursOraniAdi"] = df["bursOraniAdi"].fillna("Yok")
    df["ilAdi"] = df["ilAdi"].fillna("BİLİNMİYOR")

    # Doluluk: genel + okul birinciliği (boş kalan OBK koltukları genele aktarılıyor)
    kont = df["kontenjan"] + df["kontenjanObs"].fillna(0)
    yerlesen = df["gkY"] + df["obkY"].fillna(0)
    df["doluluk"] = yerlesen / kont.where(kont > 0)
    df["dolmadi"] = (yerlesen < kont).astype(int)

    sutunlar = [
        "kilavuzKodu", "seviye", "universiteAdi", "universiteTuru", "ilAdi",
        "fymkAdi", "birimAdi", "birimGrupAdi", "puanTuru", "ogrenimTuruAdi",
        "ogrenimSuresi", "ogrenimDiliAdi", "bursOraniAdi", "ucret",
        "prof", "doc", "dou", "arGor",
        "kontenjan", "gkY", "doluluk", "dolmadi", "minPuan", "basariSirasi",
        "gk1", "minPuan1", "basariSirasi1", "minPuan2", "basariSirasi2",
        "minPuan3", "basariSirasi3",
    ]
    return df[sutunlar]


def main() -> None:
    df = pd.concat(
        [oku("lisans.csv", "lisans"), oku("onlisans.csv", "onlisans")],
        ignore_index=True,
    )
    df = temizle(df)

    assert df["kilavuzKodu"].is_unique, "Tekrarlanan program kodu var"
    for s in ["", "1", "2", "3"]:
        assert df[f"minPuan{s}"].dropna().between(100, 600).all(), "Puan aralık dışı"

    OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT / "programlar.parquet", index=False)
    print(df.shape)
    print(df.groupby("seviye")[["dolmadi", "doluluk"]].mean().round(3))


if __name__ == "__main__":
    main()
