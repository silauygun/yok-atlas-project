# YÖK Atlas 2026: Üniversite Tercih Eğilimleri

Lisans ve önlisans programlarının 2026 yerleştirme verisiyle veri madenciliği
ve görselleştirme projesi.

## Araştırma soruları

1. Hangi programlar dolmuyor; üniversite türüne göre fark var mı?
2. Programlar hangi profillerde kümeleniyor, hangileri sıra dışı?
3. 2026 başarı sırasının geçen yıla göre değişimi tahmin edilebilir mi?

## Kurulum (Python 3.14)

    python -m venv .venv
    .venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
    pip install -r requirements.txt

## Çalıştırma

    make all        # ya da: python run_all.py
    make app        # ya da: python -m streamlit run app/app.py

D3 görseli: `web/parallel.html` (internet bağlantısı gerekir).

## Klasörler

| Klasör | İçerik |
|---|---|
| `scraper/` | veri toplama ve temizleme |
| `analysis/` | EDA, kümeleme, anomali, tahmin, çıktı üretimi |
| `app/` | Streamlit dashboard |
| `data/` | ham ve işlenmiş veri (git dışında) |
| `outputs/` | grafikler ve bulgular |

## Veri kaynağı

YÖK Atlas (https://yokatlas.yok.gov.tr) tercih kılavuzu. Kişisel veri içermez.
İstekler arasında 2 saniye beklenir.
