"""make kurulu olmayan bilgisayarlarda `make all` ile aynı işi yapar."""
import subprocess
import sys

ADIMLAR = [
    "scraper/fetch.py", "scraper/clean.py", "analysis/eda.py", "analysis/mining.py",
    "analysis/model.py", "analysis/export.py", "analysis/extra.py", "analysis/web.py",
]

for adim in ADIMLAR:
    print(f"\n=== {adim} ===", flush=True)
    subprocess.run([sys.executable, adim], check=True)  # hata olursa durur
