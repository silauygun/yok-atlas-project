"""D3 paralel koordinat sayfasını üretir: web/parallel.html

Kullanım (export.py'den sonra): python analysis/web.py
"""
from pathlib import Path

import pandas as pd

SABLON = r"""<!doctype html>
<html lang="tr"><head><meta charset="utf-8"><title>YÖK Atlas 2026: paralel koordinatlar</title>
<style>
body{font-family:sans-serif;margin:20px}
#alan{position:relative;width:1100px;height:520px}
#alan canvas,#alan svg{position:absolute;left:0;top:0}
table{border-collapse:collapse;font-size:13px}td,th{border:1px solid #ccc;padding:3px 8px}
</style></head><body>
<h2>YÖK Atlas 2026: programların profili</h2>
<p>Bir eksen üzerinde sürükleyerek aralık seç; boş yere tıklayınca seçim kalkar.
Renk = küme. Hata ve band genişliği modelin belirsizliğini gösterir.</p>
<label>Puan türü <select id="tur"><option value="">Hepsi</option></select></label>
<label><input type="checkbox" id="test" checked> Yalnız test verisi</label>
<p id="sayi"></p><div id="alan"><canvas width="1100" height="520"></canvas><svg width="1100" height="520"></svg></div>
<table id="liste"></table>
<script src="https://cdn.jsdelivr.net/npm/d3@7.9.0/dist/d3.min.js"></script>
<script>
const veri = __VERI__;
const eksenler = [["kontenjan","Kontenjan",true],["degisim","Sıra değişimi % (2025→2026)",false],
  ["basariSirasi","Başarı sırası",true],["hata","Model hatası %",false],["band","Band genişliği %",false]];
const x = d3.scalePoint(eksenler.map(e => e[0]), [60, 1040]);
const y = {}, secim = new Map();
for (const [k,, logMu] of eksenler) {
  const [a, b] = d3.extent(veri, d => d[k]);
  // hata ve değişimde uç değerler çok büyük: symlog küçük değerleri de görünür tutar
  y[k] = logMu ? d3.scaleLog([Math.max(a, 1), b], [490, 40])
               : d3.scaleSymlog([a, b], [490, 40]).constant(10);
}
const renk = d3.scaleOrdinal([0,1,2,3], d3.schemeTableau10);
const ctx = document.querySelector("canvas").getContext("2d");
const tur = d3.select("#tur");
for (const t of [...new Set(veri.map(d => d.puanTuru))].sort()) tur.append("option").text(t);

function ciz() {
  const secili = veri.filter(d =>
    (!tur.node().value || d.puanTuru === tur.node().value) &&
    (!document.getElementById("test").checked || d.kume_bolme === "test") &&
    [...secim].every(([k, [alt, ust]]) => y[k](d[k]) >= alt && y[k](d[k]) <= ust));
  ctx.clearRect(0, 0, 1100, 520);
  ctx.globalAlpha = secili.length > 2000 ? 0.08 : 0.35;
  for (const d of secili) {
    ctx.beginPath(); ctx.strokeStyle = renk(d.kume);
    eksenler.forEach(([k], i) => ctx[i ? "lineTo" : "moveTo"](x(k), y[k](d[k])));
    ctx.stroke();
  }
  d3.select("#sayi").text(secili.length + " program (ilk 15'i aşağıda)");
  const tablo = d3.select("#liste").html("");
  const satirlar = [["Üniversite","Program","Küme","Sıra","Hata %"],
    ...secili.slice(0, 15).map(d => [d.universiteAdi, d.birimAdi, d.kume, d.basariSirasi, d.hata.toFixed(1)])];
  tablo.selectAll("tr").data(satirlar).join("tr").selectAll("td").data(d => d).join("td").text(d => d);
}

const eksen = d3.select("svg").selectAll("g").data(eksenler).join("g")
  .attr("transform", d => `translate(${x(d[0])},0)`);
eksen.each(function([k,, logMu]) {
  const eks = d3.axisLeft(y[k]).ticks(6, logMu ? "~s" : null);
  if (!logMu) eks.tickValues([-90,-50,-20,-10,0,10,20,50,100,500,2000]
    .filter(v => v >= y[k].domain()[0] && v <= y[k].domain()[1]));
  d3.select(this).call(eks);
});
eksen.append("text").attr("y", 25).attr("text-anchor", "middle").attr("fill", "black").text(d => d[1]);
eksen.append("g").call(d3.brushY().extent([[-12, 40], [12, 490]])
  .on("brush end", (olay, [k]) => {
    olay.selection ? secim.set(k, olay.selection) : secim.delete(k);
    ciz();
  }));
tur.on("change", ciz);
d3.select("#test").on("change", ciz);
ciz();
</script></body></html>
"""


def main():
    df = pd.read_parquet("outputs/findings/dashboard.parquet")
    df = df.dropna(subset=["tahmin_lgbm", "basariSirasi", "basariSirasi1", "kume"]).copy()
    df["degisim"] = ((df["basariSirasi"] / df["basariSirasi1"] - 1) * 100).round(2)
    df["hata"] = ((df["tahmin_lgbm"] - df["basariSirasi"]).abs() / df["basariSirasi"] * 100).round(2)
    df["band"] = ((df["ust_sinir"] - df["alt_sinir"]) / df["tahmin_lgbm"] * 100).round(2)
    df["kume"] = df["kume"].astype(int)
    sutunlar = ["universiteAdi", "birimAdi", "puanTuru", "kume", "kume_bolme",
                "kontenjan", "degisim", "basariSirasi", "hata", "band"]
    cikti = Path("web/parallel.html")
    cikti.parent.mkdir(exist_ok=True)
    html = SABLON.replace("__VERI__", df[sutunlar].to_json(orient="records", force_ascii=False))
    cikti.write_text(html, encoding="utf-8")
    print(len(df), "program ->", cikti)


if __name__ == "__main__":
    main()
