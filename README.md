# FANDI — Fundamental Analysis & Dividend Insight

Aplikasi Streamlit untuk saham IDX yang menggabungkan tiga alur dalam satu wizard:

1. **Screening** — 17 rasio fundamental, skor berbobot, dan rekomendasi top 3.
2. **Valuasi** — rentang harga tahun depan (PRHS) dengan PER/PBV industri
   yang bisa diisi manual dari idx.co.id atau di-*auto-suggest* dari median peer.
3. **Proyeksi 5 tahun** — proyeksi harga rentang rendah/netral/tinggi dan
   estimasi dividen (DPS + yield + kumulatif).
4. **Ringkasan** — perbandingan saham terpilih dan unduhan **laporan PDF**.

> Semua angka adalah skenario berbasis asumsi, bukan rekomendasi investasi.

## Menjalankan

```bash
pip install -r requirements.txt
streamlit run app.py
```

Masukkan kode saham dengan atau tanpa `.JK` (mis. `TLKM` atau `TLKM.JK`),
pisahkan dengan koma, maksimal 7 saham. Sektor keuangan tetap bisa dianalisis
manual, tetapi tidak diikutkan dalam rekomendasi.

## Struktur

```
app.py                 # wizard Streamlit
fandi/
  constants.py         # batas, bobot, aturan grading
  data.py              # fetch terpadu + konversi mata uang
  ratios.py            # 17 rasio, grading, skor, target
  peers.py             # median PER/PBV peer
  valuation.py         # 5 skenario rentang harga tahun depan
  projection.py        # proyeksi 5 tahun + dividen
  charts.py            # visual Plotly
  report.py            # laporan PDF
data/peers_idx.json    # peta sektor -> ticker peer IDX
tests/                 # unit test + smoke test Streamlit
```

## Metodologi singkat

- Laporan keuangan dikonversi ke mata uang harga saham memakai kurs live dan
  kurs historis per tahun buku. Emiten pelapor USD (mis. ADRO, PGAS, MEDC)
  ditangani dengan benar.
- EPS/BVPS historis memakai jumlah saham pada tahun tersebut, bukan jumlah
  saham saat ini.
- PER/PBV/PSR historis memakai median/p25/p75, dengan filter nilai tidak wajar.
- Proyeksi BV memakai laba ditahan: `ROE × (1 − DPR)`.
- Rentang dividen memakai rentang DPR historis × EPS terproyeksi.
- `MAX_MULTIPLE` membuang kelipatan > 200x yang hampir selalu berarti data
  satuan/mata uang rusak.

## Test

```bash
pip install -r requirements-dev.txt
pytest -q
```

Test offline tidak memanggil jaringan. Ada juga smoke test Streamlit yang
memastikan halaman awal dapat dirender.
