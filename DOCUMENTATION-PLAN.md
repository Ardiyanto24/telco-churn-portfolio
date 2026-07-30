# Documentation Plan — Telco Customer Churn Prediction Portfolio

Dokumen ini adalah rencana kerja internal (bukan bagian dari portofolio yang tampil ke publik) untuk melacak progres pembuatan 3 deliverable: **README dwibahasa**, **dokumen analisis statistik EDA dwibahasa**, dan **web interaktif dwibahasa** (deploy ke Vercel).

Setiap milestone punya checkpoint — dikerjakan lalu **berhenti untuk direview** sebelum lanjut ke milestone berikutnya, kecuali diinstruksikan lain.

---

## Prinsip Kerja

- **Sumber kebenaran** = 7 notebook final di `FIX Notebook/` (EDA, preprocessing, baseline, XAI Gate #1, tuning, XAI Gate #2, evaluation). Tidak ada klaim di dokumentasi yang tidak bisa ditelusuri balik ke angka/insight di notebook.
- **Cerita berhenti di model final terpilih** (Voting Ensemble, PR-AUC 0.7525) — tidak ada klaim deployment/production, sesuai kesepakatan.
- **Semua deliverable dwibahasa**: EN sebagai default (konvensi GitHub), ID sebagai versi paralel dengan struktur identik.
- Repo lama (`customer-churn-prediction`) dan file draft di parent folder **diabaikan sepenuhnya** — tidak direferensikan, tidak disalin kecuali notebook final.

---

## Milestone 0 — Setup Repo & Asset Extraction

**Tujuan:** Menyiapkan fondasi teknis sebelum menulis konten apa pun.

- [x] Buat struktur folder final di `telco-churn-portfolio/`:
  ```
  README.md, README.id.md
  notebooks/
  docs/
  assets/images/
  web/en/, web/id/
  ```
- [x] Copy 7 notebook final dari `FIX Notebook/` ke `notebooks/` (read-only reference)
- [x] Ekstrak seluruh chart embedded (base64 PNG) dari notebook ke `assets/images/`:
  - `tccp-eda.ipynb` → 34 chart
  - `tccp-xai-gate-1.ipynb` → 7 chart
  - `tccp-modeling-baseline-v2.ipynb` → 1 chart
  - Beri nama file deskriptif (mis. `eda-insight17-tenure-vs-churn.png`, bukan `image1.png`)
- [x] `git init`, `.gitignore` dasar, commit awal ("chore: initial repo structure + notebooks + extracted assets")

**Definition of Done:** Folder terisi lengkap, semua chart bisa dibuka dan terbaca, git history bersih.

**Checkpoint:** ✅ Review struktur folder & sample chart sebelum lanjut ke Milestone 1.

**Catatan hasil:**
- Extraction script disimpan di `scripts/extract_images.js` (reproducible — nama file diturunkan dari heading markdown `##` terdekat untuk EDA, dan dari nama `key` kandidat model untuk XAI Gate #1/baseline).
- Total 42 chart berhasil diekstrak & diverifikasi (sample dicek visual): 34 EDA + 7 XAI Gate #1 + 1 baseline comparison.
- Commit awal: `0889b42` — 54 file, 38.210 insertions.

---

## Milestone 1 — README Dwibahasa (Case Study Narrative)

**Deliverable:** `README.md` (EN) + `README.id.md` (ID)

**Struktur konten (identik di kedua bahasa):**
- [x] Hook satu kalimat (masalah + hasil, mis. "catches ~78% of at-risk customers before they churn")
- [x] Konteks bisnis — kenapa churn prediction penting
- [x] Diagram alur pipeline (mermaid): EDA → Preprocessing → Baseline → XAI Gate #1 → Tuning → XAI Gate #2 → Evaluation
- [x] Ringkasan dataset (594K baris, 21 kolom, imbalance 3.44x)
- [x] **Kartu Keputusan Kunci** (5–6 keputusan, bukan 69 insight mentah):
  - [x] Kenapa PR-AUC dipilih sebagai primary metric, bukan Accuracy
  - [x] Kenapa dua strategi balancing diuji (class_weight vs SMOTE) alih-alih asumsi satu pendekatan
  - [x] Kenapa ada XAI Quality Gate *sebelum* tuning (Gate #1) — bukan cuma evaluasi akhir
  - [x] Kenapa Voting Ensemble (bobot 5:3:1) menang tipis atas LightGBM tunggal
  - [x] Kenapa threshold prediksi dikalibrasi F1-optimal, bukan default 0.5
  - [x] Kenapa boundary `tenure_group` data-driven dipilih di atas boundary domain
- [x] Hasil akhir — tabel metrik model final + perbandingan baseline vs tuned
- [x] "Yang membuat project ini beda" — disiplin no-leakage, XAI gate 2 tahap, traceability insight→keputusan
- [x] Struktur repo & cara navigasi notebook
- [x] Link ke `docs/eda-statistical-analysis.md` dan situs web interaktif (forward-reference — akan resolve setelah Milestone 2 & 3)

**Catatan hasil:**
- Ditemukan & diperbaiki 2 ketidakakuratan saat cross-check: (1) recall Random Forest ditulis dibulatkan 3 desimal, diperbaiki ke 4 desimal (0,5848 / 0,7133) untuk konsistensi; (2) klaim "gap val-vs-test terbesar 0,0013" salah — angka sebenarnya di seluruh 10 run baseline adalah 0,0018 (Random Forest SMOTE), sudah diperbaiki di kedua bahasa.
- Verifikasi paritas angka EN↔ID dilakukan dengan grep count untuk 18 angka kunci — semua cocok.
- Link ke `docs/` dan `web/` sudah ditulis sebagai forward-reference karena isinya belum ada (Milestone 2 & 3) — akan diverifikasi ulang di Milestone 4.

**Definition of Done:** README EN dan ID punya struktur & klaim identik (bukan terjemahan mesin — ditulis ulang natural di masing-masing bahasa), semua angka diverifikasi dari notebook, mermaid diagram render dengan benar di GitHub.

**Checkpoint:** ✅ Review draft README (kedua bahasa) sebelum lanjut ke Milestone 2.

---

## Milestone 2 — Dokumen Analisis Statistik EDA (Dwibahasa)

**Deliverable:** `docs/eda-statistical-analysis.md` (EN) + `docs/eda-statistical-analysis.id.md` (ID)

**Struktur konten:**
- [x] Tabel ringkasan di awal: `Insight # | Fase | Temuan | Statistik | Dampak ke Keputusan` (scan cepat untuk 69 insight)
- [x] Detail per fase (9 fase, mengikuti struktur asli notebook EDA):
  - [x] Fase 1 — Pemahaman Dasar Dataset (Insight 1–6)
  - [x] Fase 2 — Distribusi Univariate (Insight 7–16)
  - [x] Fase 3 — Bivariate vs Churn (Insight 17–30)
  - [x] Fase 4 — Multivariate (Insight 31–38)
  - [x] Fase 5 — Feature Engineering Candidates (Insight 39–45)
  - [x] Fase 6 — Behavioral Profiling Churn (Insight 46–52)
  - [x] Fase 7 — Non-Churn Profiling (Insight 53–59)
  - [x] Fase 8A/8B — Gap Analysis Tambahan (Insight 60–69)
  - [x] Fase 9 — Data Failure Check / Layer 1 Assessment (leakage, Simpson's paradox, near-duplicate check)
- [x] Setiap insight mengikuti pola: **Hipotesis → Metode/uji statistik → Angka → Interpretasi → Dampak ke preprocessing/modeling**
- [x] Penutup: ringkasan bagaimana 69 insight ini bermuara ke keputusan preprocessing (`tccp-preprocessing-v2.ipynb`)

**Definition of Done:** Dokumen bisa berdiri sendiri sebagai bukti rigor statistik — reviewer teknis bisa verifikasi metodologi tanpa buka notebook asli. Grafik pendukung dirujuk dari `assets/images/`.

**Catatan hasil:**
- Seluruh 69 insight + Fase 9 dibaca LANGSUNG dari notebook (bukan didelegasikan ke subagent) via script `scripts/dump_cells.js` — memastikan tidak ada angka yang direka/di-hallucinate.
- Temuan penting yang sengaja TIDAK disembunyikan: (1) Insight 44 (`addon_to_monthly_ratio`) dinilai "kuat" di EDA tapi akhirnya tidak diimplementasikan di preprocessing final — dicatat sebagai contoh verdict EDA yang direvisi; (2) **Fase 9 Layer 1 Assessment menghasilkan verdict NO-GO** (3/7 check lolos, skor komposit 0,43) — dilaporkan utuh beserta pembahasan kenapa ini tidak menghalangi proyek lanjut ke preprocessing.
- Verifikasi paritas EN↔ID: line count identik (322/322), jumlah heading fase identik (10/10), jumlah baris tabel insight identik (71/71), jumlah entry "**Insight" identik (69/69), dan spot-check ~35 angka kunci di kedua bahasa — semua cocok.
- 4 chart ditambahkan dari `assets/images/` (tenure vs churn, churn rate kategorikal gabungan, residual non-linear, optimasi boundary tenure_group) untuk memenuhi Definition of Done.
- 1 kesalahan konversi unit ditemukan & diperbaiki sebelum commit (KB→MB pada Insight 1, dikembalikan ke angka asli notebook 533.362,11 KB untuk menghindari ambiguitas konversi).

**Checkpoint:** ✅ Review draft dokumen (kedua bahasa) sebelum lanjut ke Milestone 3.

---

## Milestone 3 — Web Interaktif Dwibahasa (Vercel-ready)

**Deliverable:** `web/en/` + `web/id/` (static HTML/CSS/vanilla JS)

**Struktur konten:**
- [x] Landing page — stepper/roadmap horizontal 7 tahap pipeline (klik untuk expand)
- [x] Per tahap menampilkan: apa yang terjadi, angka kunci, keputusan + alasan, chart asli dari `assets/images/`
- [x] Tahap yang dicakup:
  - [x] 1. EDA (ringkasan 69 insight → 2 keputusan utama + 3 chart asli)
  - [x] 2. Preprocessing (feature engineering, encoding decisions)
  - [x] 3. Baseline Training (10 kombinasi model, hasil awal)
  - [x] 4. XAI Gate #1 (D1–D4, sistem 3 jalur)
  - [x] 5. Hyperparameter Tuning (Optuna, hasil per kandidat)
  - [x] 6. XAI Gate #2 (post-tuning validation, SHAP ensemble)
  - [x] 7. Final Evaluation (ranking, model card)
- [x] Language switcher (EN ⇄ ID) — persist pilihan bahasa (localStorage + redirect otomatis di `web/index.html`)
- [x] Model card final di penutup (metrik, threshold, top SHAP features)
- [x] Link balik ke GitHub repo (README, docs, notebooks — lihat catatan link relatif di bawah)

**Definition of Done:** Situs jalan lokal tanpa build step, siap deploy ke Vercel (root directory = `web/`), responsive, tidak ada broken image/link.

**Catatan hasil:**
- Struktur: `web/assets/{style.css,app.js,images/}` (shared, dipakai kedua bahasa) + `web/en/index.html` + `web/id/index.html` (konten penuh per bahasa, tanpa framework/build step) + `web/index.html` (redirect otomatis ke `en/` atau `id/` berdasarkan `localStorage` — default `en` jika belum pernah dipilih).
- **Data setiap tahap ditelusuri ulang langsung dari 5 notebook** (`tccp-preprocessing-v2`, `tccp-modeling-baseline-v2`, `tccp-hyperparameter-tuning`, `tccp-xai-gate-2`, `tccp-evaluation`) via `scripts/dump_cells.js` — bukan disalin dari README, meski beberapa angka akhirnya sama. Ditemukan 1 detail penting yang tidak eksplisit di README: **ensemble baseline (2 varian, val PR-AUC 0,7395–0,7406) TIDAK dibawa ke XAI Gate #1** — hanya 6 kandidat non-ensemble yang lanjut; Voting Ensemble final dibangun ulang dari 3 model *hasil tuning* di Tahap 5. Detail ini ditulis eksplisit di kotak keputusan Tahap 3 (kedua bahasa) agar tidak menyesatkan pembaca yang mengira ensemble baseline langsung di-tuning.
- **3 dari 7 tahap (Preprocessing, Tuning, XAI Gate #2) tidak punya chart hasil ekstraksi** — notebook-notebook tersebut memakai `matplotlib.use('Agg')` + `plt.savefig()` tanpa output `image/png` ter-embed di cell (dikonfirmasi lewat scan otomatis: 0 gambar di ketiga notebook itu). Untuk tahap-tahap ini, visual dibangun native HTML/CSS (bar chart baseline-vs-tuned, badge grid D1–D4, tabel ranking, confusion matrix) memakai angka yang sama-sama diverifikasi langsung dari notebook — bukan gambar asli, tapi bukan juga angka rekaan. Tahap 1, 3, dan 4 memakai 5 chart asli dari `assets/images/` (disalin ke `web/assets/images/` agar self-contained di bawah root `web/`).
- Verifikasi paritas EN↔ID: jumlah `stage-panel` (7/7), `stat-card` (23/23), `data-table` (4/4), `figure` (5/5), `decision-box` (7/7), badge PASS/LULUS (31/31) dan OK (27/27) — identik. Spot-check angka kunci (0.7525/0,7525 dan 594,194/594.194) — cocok.
- Diuji lokal dengan static server sementara (dihapus setelah pengujian) — stepper berfungsi (1 panel aktif setiap saat, hash routing, tombol prev/next), 5 gambar ter-load (HTTP 200), tidak ada console error, localStorage persist bahasa, redirect `web/index.html` bekerja untuk kedua kasus (ada preferensi tersimpan / belum ada).
- **Belum diselesaikan (disengaja, milik Milestone 4):** link ke README/docs/notebooks dari halaman web saat ini pakai path relatif (`../../README.md` dst.) yang benar saat repo di-browse di GitHub, tapi akan 404 di deployment Vercel begitu root diarahkan ke `web/` (karena README/docs berada di luar folder itu). Perlu diganti ke URL absolut GitHub repo begitu repo sudah di-push — dicatat sebagai item cross-check di Milestone 4.

**Checkpoint:** ✅ Review situs (preview lokal) sebelum lanjut ke Milestone 4.

---

## Milestone 4 — Cross-Check, Polish & Handoff

- [x] Verifikasi semua link antar README ⇄ docs ⇄ web berfungsi
- [x] Verifikasi paritas konten EN ⇄ ID (tidak ada bagian yang hilang di satu bahasa)
- [x] Verifikasi ulang setiap angka/klaim terhadap notebook asli (no hallucinated metrics)
- [x] Commit final + instruksi singkat untuk Anda: cara push ke GitHub baru & connect ke Vercel
- [x] Serahkan checklist "siap publish" ke Anda

**Catatan hasil:**
- **Repo GitHub dibuat**: atas permintaan eksplisit Anda, repo dibuat lewat `gh CLI` (akun `Ardiyanto24`, sudah terautentikasi) → **[github.com/Ardiyanto24/telco-churn-portfolio](https://github.com/Ardiyanto24/telco-churn-portfolio)** (public), remote `origin` sudah terhubung, dan seluruh riwayat commit (Milestone 0–3 + commit final Milestone 4) sudah di-push ke `main`.
- **Audit link** (script node yang mengecek setiap `href`/`src` relatif terhadap filesystem): 0 link rusak di README.md/.id.md, docs/*.md, dan web/en, web/id — semua target file/folder ada.
- **Perbaikan link silang web → GitHub**: link keluar dari kedua halaman web (README, dokumen statistik, notebooks) sebelumnya memakai path relatif `../../...` yang valid saat repo di-browse langsung tapi akan 404 begitu Vercel di-deploy dengan root `web/`. Sudah diganti ke URL absolut `github.com/Ardiyanto24/telco-churn-portfolio/blob|tree/main/...` (dibuka di tab baru, `target="_blank" rel="noopener"`) di 7 titik per bahasa (14 total).
- **Belum diubah dengan sengaja**: link "Interactive Walkthrough"/"Web Interaktif" di README.md, README.id.md, docs/eda-statistical-analysis.md, dan docs/eda-statistical-analysis.id.md masih menunjuk ke folder repo (`web/en/`, `web/id/`), BUKAN URL Vercel — karena URL Vercel baru diketahui setelah proyek benar-benar di-deploy. Ini didaftar sebagai satu-satunya PR (pending revision) di checklist "siap publish" di bawah.
- **Paritas EN↔ID final**: README.md/.id.md — 230/230 baris, 11/11 heading `##`, 6/6 `<details>`, 4/4 tabel, identik. docs EDA — 322/322 baris (sudah diverifikasi di Milestone 2). web/en/.id — 7/7 stage panel, 23/23 stat-card, 4/4 tabel, 5/5 figure, 7/7 decision-box, 7/7 link GitHub (sudah diverifikasi di Milestone 3 + setelah perbaikan link).
- **Re-verifikasi angka tambahan**: klaim "140.727 baris, 0 pelanggaran structural-dependency" (README, bagian "What Makes This Project Different") ditelusuri ulang ke `tccp-eda.ipynb` — n=140.727 konsisten muncul di banyak insight (23,68% dari 594.194 baris dengan `InternetService=No`), dan fungsi pengecekan violation di notebook memang mengembalikan 0 pelanggaran. Klaim dikonfirmasi akurat, tidak ada perubahan diperlukan.

**Checklist "Siap Publish":**
- [x] Repo GitHub publik sudah ada dan berisi seluruh riwayat commit
- [x] README.md (default GitHub) + README.id.md lengkap, dwibahasa, terverifikasi
- [x] docs/eda-statistical-analysis.md + .id.md lengkap, 69 insight, dwibahasa, terverifikasi
- [x] web/en/ + web/id/ berjalan tanpa build step, teruji lokal, dwibahasa
- [x] Semua link internal (repo ⇄ web) terverifikasi tidak rusak
- [ ] **Deploy ke Vercel** (root directory = `web/`) — lihat instruksi di bawah
- [ ] **Setelah deploy**: ganti link "Interactive Walkthrough" di 4 file (README.md, README.id.md, docs/eda-statistical-analysis.md, docs/eda-statistical-analysis.id.md) dari `web/en/`/`web/id/` menjadi URL Vercel Anda yang sebenarnya (mis. `https://telco-churn-portfolio.vercel.app/en/`), lalu commit + push sekali lagi

**Cara deploy ke Vercel (root directory = `web/`):**
1. Buka [vercel.com/new](https://vercel.com/new), pilih "Import Git Repository", cari `Ardiyanto24/telco-churn-portfolio`.
2. Saat konfigurasi project: set **Root Directory** ke `web`, **Framework Preset** ke "Other" (tidak ada build step — biarkan Build Command & Output Directory kosong).
3. Klik Deploy. Vercel akan memberi URL seperti `https://telco-churn-portfolio.vercel.app` — halaman ini otomatis redirect ke `/en/` atau `/id/` sesuai `localStorage`.
4. Setelah dapat URL asli, lakukan langkah "setelah deploy" di checklist di atas.

**Checkpoint:** ✅ Review akhir keseluruhan sebelum dianggap selesai.

---

## Status Tracking

| Milestone | Status |
|---|---|
| 0 — Setup & Asset Extraction | ✅ Selesai |
| 1 — README Dwibahasa | ✅ Selesai |
| 2 — EDA Statistical Analysis | ✅ Selesai |
| 3 — Web Interaktif | ✅ Selesai |
| 4 — Cross-Check & Handoff | ✅ Selesai |
