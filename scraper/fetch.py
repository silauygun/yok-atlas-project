"""YÖK Atlas tercih kılavuzu API'sinden lisans ve önlisans verisini çeker.

Kullanım (proje kök klasöründen): python src/collect/fetch.py
"""
import time
from pathlib import Path

import pandas as pd
import requests

URL = "https://yokatlas.yok.gov.tr/api/tercih-kilavuz/search"
SEVIYELER = {"lisans": 46, "onlisans": 47}  # birimTuruId
SAYFA_BOYU = 500
BEKLEME = 2  # saniye: sunucuyu yormamak için
OUT = Path("data/raw")


def sayfa_cek(birim_turu_id: int, sayfa: int) -> dict:
    govde = {
        # Boş liste ve None = filtre yok
        "filters": {
            "puanTuru": None, "universiteId": [], "birimGrupId": [], "ilKodu": [],
            "birimTuruId": birim_turu_id, "universiteTuru": None, "bursOraniId": None,
            "ogrenimTuruId": None, "kilavuzKodu": None,
            "minBasariSirasi": None, "maxBasariSirasi": None,
        },
        "page": sayfa,
        "size": SAYFA_BOYU,
        "sortBy": "basariSirasi",
        "direction": "ASC",
    }
    yanit = requests.post(URL, json=govde, timeout=60)
    yanit.raise_for_status()  # hata varsa sessizce devam etme
    return yanit.json()


def hepsini_cek(birim_turu_id: int) -> pd.DataFrame:
    kayitlar, sayfa = [], 0
    while True:
        veri = sayfa_cek(birim_turu_id, sayfa)
        kayitlar.extend(veri["content"])
        print(f"sayfa {sayfa + 1}/{veri['totalPages']}")
        sayfa += 1
        if sayfa >= veri["totalPages"]:
            break
        time.sleep(BEKLEME)
    assert len(kayitlar) == veri["totalElements"], "Eksik kayıt var"
    return pd.DataFrame(kayitlar)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for ad, kimlik in SEVIYELER.items():
        df = hepsini_cek(kimlik)
        df.to_csv(OUT / f"{ad}.csv", index=False)
        print(ad, df.shape)


if __name__ == "__main__":
    main()
