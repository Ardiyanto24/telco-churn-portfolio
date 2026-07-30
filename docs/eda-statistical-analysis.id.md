# Analisis Statistik EDA — Deep-Dive Lengkap

[← Kembali ke README](../README.id.md)

Dokumen ini adalah fondasi bukti di balik setiap keputusan preprocessing dan feature engineering yang dijelaskan di [README utama](../README.id.md). Dokumen ini menyusun ulang 69 insight bernomor yang dihasilkan sepanjang EDA 9 fase (`notebooks/tccp-eda.ipynb`) menjadi satu referensi: untuk setiap insight — hipotesis yang diuji, metode yang dipakai, angka persis yang dihasilkan, interpretasinya, dan — bila relevan — apa yang berubah di tahap berikutnya karenanya.

Ada dua hal yang membedakan dokumen ini dari sekadar salinan notebook. Pertama, dokumen ini **jujur soal temuan yang ternyata tidak bertahan** — beberapa insight kemudian direvisi, dianulir, atau ditandai tidak konsisten oleh pemeriksaan berikutnya, dan koreksi itu didokumentasikan di sini, bukan dihaluskan diam-diam. Kedua, dokumen ini ditutup dengan **Fase 9 — Layer 1 Data Failure Assessment**, gerbang kualitas internal yang dijalankan EDA terhadap kesimpulannya sendiri — dan hasilnya adalah **verdict NO-GO** (3 dari 7 pemeriksaan lolos). Hasil itu dilaporkan utuh, karena dokumen analisis statistik yang hanya menampilkan pemeriksaan yang lolos bukanlah dokumen analisis statistik.

---

## Cara Menggunakan Dokumen Ini

- **Mencari klaim tertentu?** Gunakan tabel ringkasan di bawah — memetakan setiap insight ke statistik kuncinya dan apa yang diubahnya.
- **Memverifikasi rigor?** Setiap bagian fase memberi hipotesis, metode, dan angka persis sehingga analisisnya bisa direproduksi dari notebook asli.
- **Mau versi singkatnya saja?** Lihat [enam kartu keputusan](../README.id.md#enam-keputusan-yang-benar-benar-berpengaruh) di README.

---

## Tabel Ringkasan — Seluruh 69 Insight

| # | Fase | Temuan | Statistik Kunci | Dampak Keputusan |
|---|---|---|---|---|
| 1 | 1 | Bentuk dataset dikonfirmasi bersih | 594.194 baris × 21 kolom | Integritas dataset dasar terkonfirmasi |
| 2 | 1 | Tipe data benar; `TotalCharges` sudah numerik | 0 nilai malformed/spasi tersembunyi | Tidak perlu langkah pembersihan dtype |
| 3 | 1 | Nol nilai hilang | 0 / 21 kolom terdampak | Tidak perlu strategi imputasi |
| 4 | 1 | Nol baris duplikat | 0 duplikat (dengan atau tanpa `id`) | Tidak perlu langkah deduplikasi |
| 5 | 1 | Imbalance target terkonfirmasi | No 77,48% / Yes 22,52% (3,44×) | PR-AUC jadi metrik utama; class_weight & SMOTE diuji dua-duanya |
| 6 | 1 | Skema kategorikal bersih | 16 kolom kategorikal, 0 spasi tersembunyi/nilai di luar skema | Tidak perlu langkah pembersihan kategorikal |
| 7 | 2 | `tenure` mendekati simetris | skewness 0,0631, kurtosis −1,4872 | Aman untuk `StandardScaler` tanpa transformasi |
| 8 | 2 | `MonthlyCharges` mendekati simetris | skewness −0,2895 | Aman untuk `StandardScaler` tanpa transformasi |
| 9 | 2 | `TotalCharges` redundan dengan tenure×Monthly | korelasi = 0,9921 | Ditandai untuk keputusan drop (diselesaikan di Insight 45) |
| 10 | 2 | Nol outlier IQR di ketiga kolom numerik | 0,0% outlier masing-masing | `StandardScaler` dipilih di atas `RobustScaler` |
| 11 | 2 | Statistik deskriptif lengkap terdokumentasi | Persentil 1%/99% tercatat | Baseline referensi untuk perbandingan berikutnya |
| 12 | 2 | Distribusi `Contract` | M2M 50,31% · 1thn 18,23% · 2thn 31,46% | — |
| 13 | 2 | Distribusi `InternetService` | Fiber 45,84% · DSL 30,48% · No 23,68% | — |
| 14 | 2 | Distribusi `PaymentMethod` | Electronic check 36,25% (terbesar) | — |
| 15 | 2 | Distribusi kolom binary terdokumentasi | mis. `PhoneService` 93,89% Yes | — |
| 16 | 2 | Proporsi "No internet service" identik di 6 add-on | 23,6837% di setiap kolom add-on | Mengonfirmasi structural dependency yang divalidasi di Insight 33 |
| 17 | 3 | `tenure` sangat memisahkan churn | Yes mean 17,13 vs No 42,23 (Δ −25,11 bln) | Prediktor numerik inti terkonfirmasi |
| 18 | 3 | `MonthlyCharges` memisahkan churn | Yes mean 81,60 vs No 61,29 (Δ +20,30) | Prediktor numerik inti terkonfirmasi |
| 19 | 3 | `TotalCharges` memisahkan churn | Yes mean 1540,98 vs No 2771,50 | Digantikan tenure + `tc_residual` (Insight 45/64) |
| 20 | 3 | Ketiga fitur numerik berbeda signifikan | Mann-Whitney p ≈ 0 untuk ketiganya | Basis statistik memasukkan ketiganya ke modeling |
| 21 | 3 | `Contract` jadi driver kategorikal teratas | M2M 42,05% vs 2thn 1,00% churn | One-hot encoded — jarak antar kategori tidak setara, bukan ordinal |
| 22 | 3 | `InternetService` driver kuat | Fiber 41,54% vs No 1,43% | One-hot encoded |
| 23 | 3 | `PaymentMethod` driver kuat | Electronic check 48,91% vs metode auto ~7% | One-hot encoded; menjadi basis `is_auto_payment` (Insight 42) |
| 24 | 3 | `SeniorCitizen` driver moderat | Senior 50,03% vs 18,98% | Dipertahankan (dikonfirmasi independen di Insight 63) |
| 25 | 3 | `gender` driver yang bisa diabaikan | 22,80% vs 22,23% (Δ 0,57pp) | Di-drop di preprocessing |
| 26 | 3 | `Partner` & `Dependents` sama-sama berarti | Partner Δ 19,08pp · Dependents Δ 21,86pp | Dipertahankan, binary-encoded |
| 27 | 3 | `PaperlessBilling` driver berarti | Yes 31,94% vs No 7,46% | Dipertahankan, binary-encoded |
| 28 | 3 | Layanan add-on bervariasi kekuatannya | `OnlineSecurity`/`TechSupport` kuat; Streaming lemah | Memotivasi `service_count` kondisional (Insight 60) |
| 29 | 3 | `MultipleLines` driver ringan | Yes 27,70% vs No 18,23% | Encoding struktural −1/0/1 (Insight 34) |
| 30 | 3 | Seluruh 16 kolom kategorikal signifikan secara statistik | Chi² dari 27,5 (`gender`) sampai 134.818 (`PaymentMethod`) | Chi² rendah `gender` memperkuat keputusan drop |
| 31 | 4 | Interkorelasi numerik sedang-tinggi | tenure↔Total 0,7697 · Monthly↔Total 0,6342 | Menandai redundansi `TotalCharges` |
| 32 | 4 | Korelasi encoded teratas dengan churn | Contract 0,4493 · InternetService 0,4188 · tenure 0,4185 | Basis `EXPECTED_IMPORTANT_FEATURES` awal |
| 33 | 4 | Structural dependency InternetService→add-on terkonfirmasi | 0 / 140.727 pelanggaran | Mengizinkan encoding struktural −1 yang aman |
| 34 | 4 | Structural dependency PhoneService→MultipleLines terkonfirmasi | 0 / 36.301 pelanggaran | Mengizinkan encoding struktural −1 yang aman |
| 35 | 4 | Interaksi Contract × InternetService | M2M + Fiber → 55,0% (tertinggi) | Mengonfirmasi risiko non-aditif; memotivasi model berbasis tree |
| 36 | 4 | Interaksi tenure_group × Contract (grouping domain) | New + M2M → 51,8% (tertinggi) | Bukti awal untuk segmentasi tenure |
| 37 | 4 | MonthlyCharges × InternetService berbalik arah dalam grup | DSL: churner justru bayar *lebih sedikit* (48,49 vs 63,28) | Menandai confounding — dikonfirmasi ulang di Fase 9 check L2.2 |
| 38 | 4 | 3 klaster pelanggan alami (K-means) | Klaster risiko 47,17% vs klaster aman 3,78% / 10,49% | Memvalidasi pandangan segmentasi multi-fitur |
| 39 | 5 | `service_count` (tanpa syarat) tidak monoton | Spread 40,28%, tidak monoton | Direvisi jadi versi kondisional (Insight 60) |
| 40 | 5 | `tenure_group` (batas domain) dinilai kandidat kuat | Spread 42,43% | Digantikan batas data-driven (Insight 66) |
| 41 | 5 | `monthly_to_total_ratio` kandidat kuat | korelasi 0,3315 | Diadopsi sebagai fitur hasil engineering |
| 42 | 5 | `is_auto_payment` kandidat kuat | Δ 26,67pp | Diadopsi sebagai fitur hasil engineering |
| 43 | 5 | `has_any_addon` (tanpa syarat) dinilai lemah | Δ −12,33pp | Direvisi jadi versi kondisional (Insight 61) |
| 44 | 5 | `addon_to_monthly_ratio` dinilai "kuat" di tahap ini | korelasi −0,1088 | **Kemudian dikeluarkan** dari preprocessing final (lihat catatan di bawah) |
| 45 | 5 | `TotalCharges`: keputusan DROP | redundansi 0,9921; korelasi residual hanya 0,0369 | `id`, `gender`, `TotalCharges` di-drop di preprocessing |
| 46 | 6 | Potret pelanggan churn tersusun | n = 133.817; median tenure 10 bln | Persona referensi untuk interpretasi |
| 47 | 6 | 7 dari 15 modus kategorikal berbeda, churn vs non-churn | Contract, PaymentMethod, InternetService, dll. | Mengonfirmasi fitur kategorikal membawa sinyal nyata |
| 48 | 6 | Kombinasi risiko tertinggi 3 arah teridentifikasi | M2M + Fiber + tenure baru → 70,8% (n=86.595) | Memotivasi modeling yang sadar interaksi (tree) |
| 49 | 6 | 3 sub-segmen berbeda *di dalam* pelanggan churn (K-means) | Profil churner "baru/cepat," "lama/loyal," dan "budget" | Mengonfirmasi churn bukan satu pola tunggal |
| 50 | 6 | Persona non-churn ("aman") tersusun | n = 460.377; kontrak 2 tahun, DSL | Persona referensi |
| 51 | 6 | Gradien risiko kuadran value-vs-loyalty | 55,39% (bayar tinggi/layanan rendah) sampai 7,20% (bayar rendah/layanan tinggi) | Mengonfirmasi `service_count` dan `MonthlyCharges` berinteraksi |
| 52 | 6 | Ranking fitur komposit → `EXPECTED_IMPORTANT_FEATURES` pertama | Contract 0,449 … Partner 0,228 | Menjadi bibit hipotesis awal XAI Gate |
| 53 | 7 | Distribusi baseline non-churn lengkap terdokumentasi | Persentil + porsi kategorikal | Referensi untuk framing anomali |
| 54 | 7 | Mengonfirmasi ulang signifikansi Mann-Whitney | p ≈ 0 untuk ketiga fitur numerik | Konfirmasi redundan dari Insight 20 |
| 55 | 7 | 14 kombinasi "zona aman" teridentifikasi (churn <5%) | Teraman: 2thn + No internet + tenure menengah, 0,2% | Dipakai ulang di pemeriksaan konsistensi L4.2 Fase 9 |
| 56 | 7 | "Zona overlap" teridentifikasi — segmen paling sulit | 67.747 pelanggan (11,4%), churn 47,5% | Memotivasi ensemble soft-voting (keputusan #4 README) |
| 57 | 7 | Loyalty driver teridentifikasi (tenure > 50 bln) | 8 fitur pembeda, termasuk add-on | Menyarankan target upsell (catatan bisnis, di luar lingkup ML) |
| 58 | 7 | Bin risiko `MonthlyCharges` tidak monoton | Risiko turun di tengah, memuncak ke arah menengah-atas | Mengonfirmasi hubungan non-linear; memotivasi model tree |
| 59 | 7 | Spektrum risiko komposit memvalidasi segmentasi 3-tingkat | Low 0,46% / Medium 5,62% / High 46,07% churn aktual | Petunjuk awal threshold default 0,5 kurang optimal |
| 60 | 8A | `service_count`, dihitung kondisional, *memang* monoton | Spread 41,40%, monoton turun | Diadopsi sebagai logika `service_count` final |
| 61 | 8A | `has_any_addon`, dihitung kondisional, terkonfirmasi valid | Spread 16,64% > 12,33% (tanpa syarat) | Diadopsi sebagai logika `has_any_addon` final |
| 62 | 8A | Interaksi PaymentMethod × Contract bersifat "saturasi" | M2M+Echeck aktual 55,7% vs ekspektasi multiplikatif 91,3% | Tidak ada fitur interaksi eksplisit yang dibuat |
| 63 | 8A | `SeniorCitizen` terkonfirmasi prediktor independen | Gap rata-rata 12,27pp (dikontrol Contract), 11,52pp (dikontrol Internet) | Dipertahankan apa adanya — bukan proxy redundan |
| 64 | 8A | Residual `TotalCharges` membawa sinyal non-linear | MI 0,0319; rentang churn rate per desil 29,12% | `tc_residual` di-engineer (bukan sekadar drop) |
| 65 | 8A | `EXPECTED_IMPORTANT_FEATURES` direvisi | Final: Contract, tenure, PaymentMethod, InternetService, OnlineSecurity | Diadopsi langsung ke konfigurasi XAI Gate #1 |
| 66 | 8B | Batas tenure data-driven mengalahkan batas domain | Spread 54,90% vs 42,43% (+12,47pp) | Diadopsi: bin `[0, 2, 18, 44, 72]` |
| 67 | 8B | `InternetService` diskriminator teratas *di dalam* zona tersulit | Spread 32,98% di dalam zona overlap | Memperkuat posisinya di `EXPECTED_IMPORTANT_FEATURES` |
| 68 | 8B | Fitur contract/payment/support tetap memisahkan hasil di antara pelanggan bernilai tinggi yang mirip | 4 dari 10 fitur berbeda (Late Churner vs. Premium Loyal) | Mengonfirmasi fitur ini bernilai tambah di luar tenure dan spend saja |
| 69 | 8B | 3 fitur hasil engineering tetap stabil di subgrup `SeniorCitizen` | `tenure_group`, `is_auto_payment`, `monthly_to_total_ratio` semua monoton/stabil di kedua grup | Mengonfirmasi fitur ini generalisasi, bukan artefak demografis |
| L1.1–V.1 | 9 | **Layer 1 Data Failure Assessment: 3 dari 7 check lolos, komposit 0,43, verdict NO-GO** | Tidak ada leakage ditemukan (L1.1–L1.3 lolos); confounding, paradox, dan label noise ditandai (L2.1, L2.2, L4.1, L4.2 gagal) | Temuan dibawa sebagai catatan waspada, bukan penghalang — lihat pembahasan lengkap di bawah |

---

## Fase 1 — Pemahaman Dasar Dataset (Insight 1–6)

**Insight 1 — Shape.** 594.194 baris × 21 kolom, 533.362,11 KB di memori. Seluruh 21 kolom yang diharapkan ada (`id`, field demografis, 6 kolom layanan add-on, field billing, `Churn`).

**Insight 2 — Tipe data per kolom.** Semua kolom bertipe sesuai ekspektasi — `int64`/`float64` untuk numerik, `object` untuk kategorikal. Yang dicek khusus: `TotalCharges` sudah `float64` dengan **0 baris berisi spasi atau string kosong** (jebakan umum di dataset Telco Churn klasik yang jadi dasar dataset ini) — sehingga tidak perlu langkah konversi string-ke-numerik di preprocessing.

**Insight 3 — Missing values.** Nol nilai hilang di seluruh 21 kolom. Tidak ada logika imputasi di mana pun dalam pipeline karena memang tidak dibutuhkan.

**Insight 4 — Duplikat.** Nol baris duplikat, baik `id` disertakan dalam perbandingan maupun tidak.

**Insight 5 — Distribusi target.** Tidak churn: 460.377 (77,48%). Churn: 133.817 (22,52%). Rasio imbalance 3,44×, diklasifikasikan "moderat" — menjadi dasar keputusan menguji `class_weight` DAN SMOTE, bukan langsung mengasumsikan teknik yang lebih berat dibutuhkan.

**Insight 6 — Nilai unik per kolom kategorikal.** 16 kolom kategorikal (termasuk target) dicek untuk spasi tersembunyi dan nilai di luar skema — 0 ditemukan di kedua kategori. Mengonfirmasi kategori sesuai persis dengan dokumentasi: mis. kolom add-on dan `MultipleLines` punya nilai ketiga (`"No internet service"` / `"No phone service"`) di luar `Yes`/`No`, yang menjadi penting secara struktural mulai Insight 33.

---

## Fase 2 — Distribusi Univariate (Insight 7–16)

**Insight 7 — Distribusi `tenure`.** Mean 36,58, std 25,06, rentang 1–72. Skewness 0,0631, kurtosis −1,4872 → hampir simetris, platikurtik (lebih datar dari normal). Tidak perlu transformasi sebelum scaling.

**Insight 8 — Distribusi `MonthlyCharges`.** Mean 65,87, std 31,07. Skewness −0,2895 → masih dalam rentang aman untuk `StandardScaler`.

**Insight 9 — Distribusi `TotalCharges`.** Mean 2494,38, std 2353,92. Skewness 0,9092 (skew kanan moderat). Korelasi dengan `tenure × MonthlyCharges` = **0,9921** — langsung ditandai sebagai kolom yang kemungkinan redundan; keputusan drop/keep ditunda sampai Insight 45, di mana diputuskan dengan bukti lengkap.

**Insight 10 — Deteksi outlier (metode IQR).** Ketiga kolom numerik: **0% outlier**. Batas IQR untuk `tenure` [-63, 137], `MonthlyCharges` [-61,45, 182,15], `TotalCharges` [-4796,58, 9700,03] — semuanya jauh lebih lebar dari rentang data aktual. Ini justifikasi langsung memilih `StandardScaler` di atas `RobustScaler` di preprocessing: tidak ada skew dari nilai ekstrem yang perlu diantisipasi.

**Insight 11 — Statistik deskriptif lengkap.** Persentil ke-1/25/50/75/99 terdokumentasi untuk ketiga kolom numerik sebagai baseline referensi (dipakai ulang untuk perbandingan di Fase 7).

**Insight 12 — Distribusi `Contract`.** Month-to-month 50,31%, Two year 31,46%, One year 18,23%.

**Insight 13 — Distribusi `InternetService`.** Fiber optic 45,84%, DSL 30,48%, No internet 23,68%.

**Insight 14 — Distribusi `PaymentMethod`.** Electronic check 36,25% (porsi terbesar), Credit card (automatic) 22,50%, Mailed check 20,83%, Bank transfer (automatic) 20,42%.

**Insight 15 — Distribusi kolom binary.** Semua relatif seimbang kecuali `PhoneService` (93,89% Yes) dan `SeniorCitizen` (11,41% Yes — ini adalah base rate populasi aktual, berbeda dari churn rate kondisionalnya yang dilihat kemudian).

**Insight 16 — Distribusi layanan add-on.** Keenam kolom add-on (`OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`) menunjukkan porsi "No internet service" yang **identik**: **23,6837%**, sampai 4 desimal, di setiap kolom. Tingkat kesamaan sepresisi itu adalah konfirmasi kuantitatif yang dipakai nanti (Insight 33) bahwa "No internet service" adalah constraint struktural terikat pada satu field upstream, bukan missingness independen per kolom.

---

## Fase 3 — Hubungan Bivariate vs. Churn (Insight 17–30)

**Insight 17 — `tenure` per churn.** Churn=Yes: mean 17,13, median 10,00. Churn=No: mean 42,23, median 46,00. Selisih: **−25,11 bulan**.

<p align="center"><img src="../assets/images/eda-insight-17-distribusi-tenure-per-churn.png" alt="Distribusi tenure per status churn — KDE dan boxplot" width="700"></p>

**Insight 18 — `MonthlyCharges` per churn.** Churn=Yes: mean 81,60, median 85,05. Churn=No: mean 61,29, median 65,40. Selisih: **+20,30**.

**Insight 19 — `TotalCharges` per churn.** Churn=Yes: mean 1540,98, median 829,55. Churn=No: mean 2771,50, median 1688,75. Selisih: **−1230,52** (sebagian besar artefak dari tenure, sesuai Insight 45).

**Insight 20 — Uji Mann-Whitney U (numerik vs. churn).** H0: distribusi identik antara Churn=Yes/No. Ketiga fitur numerik menolak H0 pada p ≈ 0 (`tenure` U=12.710.826.474; `MonthlyCharges` U=41.831.045.655; `TotalCharges` U=20.462.300.785). Uji non-parametrik dipilih sengaja karena tidak satu pun dari ketiga distribusi normal.

**Insight 21 — Churn rate per `Contract`.** Month-to-month 42,05%, One year 5,76%, Two year 1,00%. Gap M2M→1thn (36,29pp) jauh lebih besar dari 1thn→2thn (4,76pp) — kategori tidak berjarak sama, yang jadi justifikasi langsung one-hot encoding `Contract`, bukan ordinal.

**Insight 22 — Churn rate per `InternetService`.** Fiber optic 41,54%, DSL 10,31%, No internet 1,43%.

**Insight 23 — Churn rate per `PaymentMethod`.** Electronic check 48,91%, Mailed check 7,97%, Bank transfer (automatic) 7,71%, Credit card (automatic) 6,93%. Gap tajam antara satu metode manual-non-otomatis (Electronic check) dan tiga metode otomatis memotivasi `is_auto_payment` (Insight 42).

**Insight 24 — Churn rate per `SeniorCitizen`.** Senior 50,03%, Non-senior 18,98% — gap besar, tapi butuh uji lanjutan (Insight 63) untuk menyingkirkan kemungkinan ini murni proxy pilihan contract/internet.

**Insight 25 — Churn rate per `gender`.** Female 22,80%, Male 22,23% — gap 0,57pp. Digabung dengan chi² terendah dari semua kolom kategorikal (Insight 30), ini jadi basis keputusan drop `gender` di preprocessing.

**Insight 26 — Churn rate per `Partner`/`Dependents`.** Partner: No 32,46% vs Yes 13,38% (gap 19,08pp). Dependents: No 29,14% vs Yes 7,28% (gap 21,86pp). Keduanya dipertahankan sebagai fitur binary.

**Insight 27 — Churn rate per `PaperlessBilling`.** Yes 31,94% vs No 7,46% — gap 24,48pp, salah satu terbesar dari semua fitur binary.

**Insight 28 — Churn rate per layanan add-on.** Add-on bertipe keamanan menunjukkan gap besar (`OnlineSecurity`: No 40,61% vs Yes 8,68%; `TechSupport`: No 40,16% vs Yes 9,65%), sementara add-on hiburan jauh lebih lemah sebagai diskriminator (`StreamingTV`: 29,74% vs 28,47%; `StreamingMovies`: 29,93% vs 28,31%). Ketimpangan ini persis alasan `service_count` butuh analisis ulang *kondisional* nanti (Insight 60) — penjumlahan sederhana memperlakukan keenam add-on setara informatifnya padahal jelas tidak.

**Insight 29 — Churn rate per `MultipleLines`.** Yes 27,70%, No 18,23%, No phone service 16,81% — driver lebih ringan, di-encode struktural (−1/0/1) bersama add-on di Insight 34.

<p align="center"><img src="../assets/images/eda-plot-gabungan-churn-rate-semua-kolom-kategorikal-insight-21-.png" alt="Churn rate untuk setiap kolom kategorikal, Insight 21-29 digabung" width="800"></p>

**Insight 30 — Uji Chi-Square (semua kategorikal vs. churn).** H0: kolom independen dari churn. **Seluruh 16 kolom kategorikal** menolak H0 pada p < 0,05 — setiap satu berasosiasi secara statistik dengan churn pada tingkat tertentu. Tapi *effect size*-nya sangat bervariasi: `PaymentMethod` (χ²=134.818) dan `Contract` (χ²=132.429) memimpin jauh, sementara `gender` (χ²=27,5) tertinggal berorde-magnitude — signifikan secara statistik karena ukuran sampel besar, tapi secara praktis dapat diabaikan. Ini basis kuantitatif untuk drop `gender` meski p-value-nya "signifikan": signifikansi statistik pada n=594.194 adalah bar yang sangat rendah, dan effect size-lah yang sebenarnya penting untuk seleksi fitur.

---

## Fase 4 — Hubungan Multivariate (Insight 31–38)

**Insight 31 — Matriks korelasi numerik.** `tenure`↔`TotalCharges` = 0,7697 (tinggi), `MonthlyCharges`↔`TotalCharges` = 0,6342 (sedang-tinggi), `tenure`↔`MonthlyCharges` = 0,1240 (rendah). Pasangan `tenure`↔`TotalCharges` ditandai untuk ditindaklanjuti (diselesaikan di Insight 45).

**Insight 32 — Full correlation heatmap (setelah encoding, khusus visualisasi).** Korelasi absolut teratas dengan `Churn`: `Contract` 0,4493, `InternetService` 0,4188, `tenure` 0,4185, `PaperlessBilling` 0,2851, `MonthlyCharges` 0,2730, `Dependents` 0,2404, `SeniorCitizen` 0,2364, `Partner` 0,2282, `StreamingTV` 0,2262, `StreamingMovies` 0,2243. Encoding ini murni untuk visualisasi — pipeline modeling sebenarnya meng-encode secara independen dan belakangan, tanpa ada kebocoran data antara langkah eksploratif ini dan pipeline training.

**Insight 33 — Structural dependency: `InternetService` → kolom add-on.** Dari 140.727 baris dengan `InternetService="No"`, **setiap kolom add-on** di keenam pemeriksaan benar membaca `"No internet service"` — **0 pelanggaran**. Inilah yang membuat encoder struktural −1 khusus (dipakai di preprocessing) aman: constraint-nya eksak, bukan aproksimasi.

**Insight 34 — Structural dependency: `PhoneService` → `MultipleLines`.** Dari 36.301 baris dengan `PhoneService="No"`, `MultipleLines` benar membaca `"No phone service"` di semua kasus — **0 pelanggaran**.

**Insight 35 — Interaksi: `Contract` × `InternetService` vs. churn.** Kombinasi tertinggi: Month-to-month + Fiber optic → **55,0%** churn. Interaksinya tidak aditif (Contract saja: 42,05% untuk M2M; InternetService saja: 41,54% untuk Fiber — pasangannya mendorong melewati kedua rate individual), bukti langsung bahwa model perlu mempelajari interaksi, bukan cuma main effect — salah satu alasan model berbasis tree diprioritaskan sebagai kandidat Tier 1 di atas logistic regression.

**Insight 36 — Interaksi: `tenure_group` × `Contract` vs. churn** (memakai grouping batas *domain* di tahap ini — New 1–12bln / Mid 13–36bln / Loyal 37–72bln). Kombinasi tertinggi: New + Month-to-month → **51,8%** churn.

**Insight 37 — Interaksi: `MonthlyCharges` × `InternetService` vs. churn.** Di dalam grup DSL, churner justru bayar *lebih sedikit* rata-rata dibanding non-churner (mean 48,49 vs. 63,28) — kebalikan dari tren populasi keseluruhan di mana churner bayar lebih. Pembalikan yang sama muncul di dalam Fiber optic (88,13 vs. 94,45). Ini tanda peringatan dini dari confounding yang kemudian dideteksi formal oleh pemeriksaan Simpson's-paradox di Fase 9 (L2.2) — pengingat bahwa korelasi tingkat populasi tidak selalu berlaku di dalam subgrup, dan model berbasis tree (yang secara alami split berdasarkan subgrup) lebih tahan terhadap ini dibanding satu koefisien linear global.

**Insight 38 — Eksplorasi clustering K-means (k=3, dipilih via elbow method pada inertia di k=2..8).** Memakai `tenure`, `MonthlyCharges`, `TotalCharges`: Klaster 0 (n=190.548) loyal dan high-spend (2thn, Fiber, credit-card-auto) churn 10,49%; Klaster 1 (n=176.462) loyal dan low-spend (2thn, no internet, mailed check) churn 3,78%; Klaster 2 (n=227.184) baru dan high-spend (M2M, Fiber, electronic check) churn **47,17%** — segmen alami berisiko tertinggi di data, ditemukan tanpa memakai `Churn` sama sekali sebagai input clustering.

---

## Fase 5 — Kandidat Feature Engineering (Insight 39–45)

**Insight 39 — Kandidat fitur: `service_count` (tanpa syarat).** Menghitung keenam add-on tanpa memandang status internet menghasilkan kurva churn **tidak monoton** (0 add-on → 14,42%, 1 → 42,27%, …, 6 → 1,99%) karena bucket "0 add-on" mencampur dua populasi yang sangat berbeda: pelanggan tanpa internet (churn near-zero secara alami) dan pelanggan berinternet yang memang menolak semua add-on (churn tinggi). Spread 40,28%. Cacat ini memotivasi penghitungan ulang kondisional di Insight 60.

**Insight 40 — Kandidat fitur: `tenure_group` (batas domain).** Memakai `[0, 12, 36, 72]`: New 49,39%, Mid 25,15%, Loyal 6,96%. Spread **42,43%**, dinilai kandidat kuat — kemudian dikalahkan oleh pencarian batas data-driven (Insight 66).

**Insight 41 — Kandidat fitur: `monthly_to_total_ratio`.** Churn mean 0,2528 vs. non-churn mean 0,0730. Korelasi dengan churn: **0,3315** — lebih kuat dari `MonthlyCharges` mentah (0,2730). Diadopsi langsung.

**Insight 42 — Kandidat fitur: `is_auto_payment`.** Metode pembayaran non-otomatis: churn 33,97%. Metode otomatis: churn 7,30%. Gap: **26,67pp**. Diadopsi langsung.

**Insight 43 — Kandidat fitur: `has_any_addon` (tanpa syarat).** Ada-addon 26,75% vs. tanpa-addon 14,42% (Δ −12,33pp) — dinilai "selisih kecil, pertimbangkan ulang," karena alasan pencampuran populasi yang sama dengan Insight 39. Ditinjau ulang secara kondisional di Insight 61.

**Insight 44 — Kandidat fitur: `addon_to_monthly_ratio`.** Korelasi dengan churn: **−0,1088**. Pada tahap EDA ini, notebook menilai kandidat ini "kuat". **Verdict ini tidak bertahan sampai preprocessing final** — catatan keputusan preprocessing mengklasifikasikan korelasi −0,1088 yang sama sebagai "terlalu lemah" dan fitur ini tidak pernah diimplementasikan. Ini ditandai sengaja di sini: insight EDA adalah hipotesis yang dihasilkan pada satu titik waktu, dan dokumen keputusan proyek sendiri di tahap berikutnya yang punya kata akhir, bukan verdict pertama. Dilaporkan apa adanya, bukan direkonsiliasi diam-diam.

**Insight 45 — Keputusan final: drop atau keep `TotalCharges`?** Korelasi `TotalCharges` dengan churn: −0,2184. Korelasi `tenure` dengan churn: −0,4185 (hampir dua kali lipat). Korelasi `TotalCharges` dengan `tenure × MonthlyCharges`: **0,9921** (melampaui threshold redundansi 0,95). Korelasi *residual* (`TotalCharges − tenure×MonthlyCharges`) dengan churn: hanya 0,0369 — tidak informatif dari sudut pandang linear murni. **Keputusan: DROP `TotalCharges`.** (Pembacaan linear-saja pada residual ini sendiri ditinjau ulang dengan metode non-linear di Insight 64, yang berujung pada `tc_residual` di-engineer sebagai fitur *pengganti*, bukan sinyalnya dibuang begitu saja.)

---

## Fase 6 — Behavioral Profiling: Churn (Insight 46–52)

**Insight 46 — Potret pelanggan churn.** n=133.817. Profil tipikal: tenure pendek (median 10 bulan), tagihan bulanan tinggi (mean $81,60), internet Fiber optic, kontrak month-to-month, pembayaran electronic check, paperless billing, tanpa add-on security/backup/tech-support, tapi sering punya add-on streaming.

**Insight 47 — Perbandingan side-by-side, churn vs. non-churn.** Dari 15 kolom kategorikal yang dibandingkan modusnya, **7 berbeda**: `Partner`, `MultipleLines`, `InternetService`, `OnlineBackup`, `DeviceProtection`, `Contract`, `PaymentMethod`. 8 lainnya berbagi modus yang sama di kedua grup (artinya tidak membedakan anggota *tipikal* tiap grup, meski tetap membawa sinyal statistik sesuai Insight 30).

**Insight 48 — Kombinasi risiko tertinggi 3 arah** (`Contract` × `InternetService` × `tenure_group`, difilter ke kombinasi dengan n≥30). Hasil teratas: Month-to-month + Fiber optic + tenure baru → **70,8% churn** (n=86.595) — segmen berisiko tinggi dengan populasi memadai terbesar di dataset.

**Insight 49 — Segmentasi *di dalam* pelanggan churn** (K-means, k=3, khusus pelanggan yang churn). Segmen 0 (n=89.067): churner cepat, tenure mean 9,63bln, spend menengah-tinggi. Segmen 1 (n=26.697): "churner lambat" — tenure mean 47,1bln, spend tertinggi (mean $97,59/bln) — pelanggan yang bertahan lama tapi tetap pergi. Segmen 2 (n=18.053): churner cepat budget, DSL, spend rendah. Mengonfirmasi churn bukan satu pola homogen.

**Insight 50 — Potret non-churn ("zona aman").** n=460.377. Profil tipikal: kontrak dua tahun, internet DSL, pembayaran credit-card-otomatis atau mailed-check, adopsi add-on lebih tinggi dari churner.

**Insight 51 — Analisis kuadran value-vs-loyalty** (split di median `MonthlyCharges`=$74,10 dan median `service_count`=2). Bayar-tinggi/layanan-rendah: **55,39%** churn (kuadran paling berisiko, n=62.073). Bayar-tinggi/layanan-tinggi: 28,43% (n=234.987). Bayar-rendah/layanan-rendah: 12,38% (n=217.143). Bayar-rendah/layanan-tinggi: **7,20%** churn (paling aman, n=79.991) — mengonfirmasi spend dan adopsi add-on berinteraksi, bukan bertindak independen.

**Insight 52 — Ranking early warning signal**, skor komposit dari bukti Fase 3–5. Top 10: `Contract` (0,449), `InternetService` (0,419), `tenure` (0,419), `PaymentMethod` (0,400), `OnlineSecurity` (0,380), `TechSupport` (0,370), `PaperlessBilling` (0,285), `MonthlyCharges` (0,273), `SeniorCitizen` (0,236), `Partner` (0,228). Ranking ini menghasilkan **versi pertama** `EXPECTED_IMPORTANT_FEATURES` — `['Contract', 'InternetService', 'tenure', 'PaymentMethod', 'OnlineSecurity']` — kemudian diturunkan ulang secara independen dan dikonfirmasi di Insight 65.

---

## Fase 7 — Behavioral Profiling: Non-Churn (Insight 53–59)

**Insight 53 — Distribusi baseline non-churn lengkap.** Tabel persentil dan porsi kategorikal lengkap untuk 460.377 pelanggan non-churn, jadi baseline referensi tempat anomali churner dibingkai sepanjang sisa EDA.

**Insight 54 — Perbandingan statistik, churn vs. non-churn.** Mengonfirmasi ulang hasil Mann-Whitney Insight 20 (p ≈ 0 untuk ketiga fitur numerik) memakai baseline non-churn khusus.

**Insight 55 — Definisi "zona aman"** (churn rate < 5%, n ≥ 20 per kombinasi). 14 kombinasi ditemukan. Teraman: kontrak dua tahun + No internet + tenure Mid → **0,2% churn** (n=11.693). Daftar kombinasi persis ini dipakai ulang sebagai ground truth di pemeriksaan konsistensi label Fase 9 (L4.2).

**Insight 56 — "Zona overlap"** — pelanggan dengan tenure 3–66 bulan, `MonthlyCharges` $74,30–$89,20, dan kontrak month-to-month. Ukuran: **67.747 pelanggan (11,4% dari dataset)**. Churn rate aktual di dalam zona ini: **47,5%** — mendekati lempar koin. Ini angka tunggal paling penting di balik keputusan memakai ensemble soft-voting (keputusan #4 README): porsi pelanggan yang berarti berada di zona yang benar-benar ambigu, di mana kalibrasi probabilitas satu model lebih penting daripada kekuatan diskriminatif mentahnya.

**Insight 57 — Loyalty driver** (tenure > 50 bulan vs. sisa non-churner, n=206.278 vs. 254.099). Delapan fitur membedakan grup sangat loyal berdasarkan modus: `Contract`, `PaymentMethod`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies` — temuan yang menghadap bisnis (potensi target upsell) dicatat untuk kelengkapan, di luar lingkup pipeline modeling itu sendiri.

**Insight 58 — Analisis threshold** (10 bin lebar sama per kolom numerik). `tenure`: risiko langsung mulai di bin terendah (churn 51,75% di rentang 0,93–8,1 bulan) dan turun dari situ. `MonthlyCharges`: **tidak monoton** — churn rate turun ke titik terendah 5,30% di rentang $58,45–$68,50, lalu naik lagi ke 42,66% sekitar $88,60–$98,65, sebelum turun lagi di titik teratas. Bentuk U-lalu-turun ini bukti tambahan bahwa model linear murni akan kesulitan dengan `MonthlyCharges`, memperkuat argumen untuk learner berbasis tree.

**Insight 59 — Spektrum risiko churn** (skor komposit: 0,35×tenure + 0,25×MonthlyCharges + 0,25×Contract + 0,15×InternetService, semua dinormalisasi min-max). Divalidasi terhadap churn rate aktual: Risiko rendah (skor < 0,35, 28,5% pelanggan) → churn aktual 0,46%. Menengah (0,35–0,60, 26,1%) → 5,62%. Tinggi (≥0,60, 45,4%) → **46,07%**. Ini memvalidasi logika skor komposit secara arah, dan tulisannya sendiri menandai bahwa threshold probabilitas default 0,5 tampak kurang terkalibrasi untuk masalah ini — versi awal informal dari kalibrasi threshold yang kemudian diformalkan secara rigor di Notebook 07 (yang akhirnya memutuskan 0,6238 lewat pencarian F1-optimal dengan recall floor, angka yang berbeda dan lebih berprinsip dari tebakan heuristik awal ini).

---

## Fase 8A — Analisis Tambahan: Gap Kritis (Insight 60–65)

**Insight 60 — `service_count`, dihitung kondisional** (hanya menghitung add-on di antara pelanggan yang benar-benar punya internet; 140.727 pelanggan tanpa internet diperlakukan sebagai baseline terpisah pada churn tetap 1,43%, bukan dilipat ke bucket "0 add-on"). Hasil: 0 add-on → 43,39%, 1 → 42,27%, 2 → 39,03%, 3 → 30,76%, 4 → 18,55%, 5 → 6,73%, 6 → **1,99%** — sekarang **monoton turun**, persis seperti intuisi domain memprediksi. Spread 41,40% (vs. 40,28% tanpa syarat). **Versi kondisional inilah yang dipakai di preprocessing.**

**Insight 61 — `has_any_addon`, dihitung kondisional** (batasan internet-only yang sama). Tanpa-addon: churn 43,39%. Ada-addon: churn 26,75%. Spread **16,64%** (vs. 12,33% tanpa syarat, dan di atas threshold 10 poin yang dipakai untuk memvalidasi fitur). **Versi kondisional inilah yang dipakai di preprocessing.**

**Insight 62 — Interaksi: `PaymentMethod` × `Contract` vs. churn.** Khusus Month-to-month + Electronic check: churn rate gabungan aktual 55,70%, vs. ekspektasi independensi multiplikatif 91,32% (dihitung dari rate individual masing-masing faktor). Rate aktual jauh di bawah prediksi multiplikatif naif — diklasifikasikan sebagai interaksi **saturasi** (mendekati batas atas, bukan bertambah bebas). Kesimpulan: tidak perlu fitur interaksi eksplisit, karena masing-masing main effect sudah membawa sebagian besar sinyal dan model berbasis tree bisa menangkap sisanya.

**Insight 63 — Apakah `SeniorCitizen` cuma proxy untuk `Contract`/`InternetService`?** Dikontrol `Contract`: gap churn rate rata-rata antara senior dan non-senior tetap **12,27pp**. Dikontrol `InternetService`: gap rata-rata **11,52pp**. Kedua gap bertahan pada magnitude serupa dengan selisih mentah 31pp, artinya `SeniorCitizen` tidak sekadar dijelaskan habis oleh preferensi contract atau internet para senior. **Verdict: prediktor independen, dipertahankan.**

**Insight 64 — Apakah residual `TotalCharges` membawa sinyal non-linear?** Korelasi Pearson residual vs. churn: 0,0369 (cocok dengan pembacaan linear Insight 45). Tapi mutual information (yang menangkap hubungan non-linear): MI residual = **0,0319**, vs. MI `TotalCharges` mentah = 0,1373 dan MI `tenure` (benchmark) = 0,1080. Churn rate di seluruh desil residual berkisar dari 10,29% sampai 39,41% — **rentang 29,12 poin persentase**, menunjukkan pola tidak monoton (mirip inverted-V) yang tidak terlihat oleh korelasi linear sederhana. **Verdict: pertimbangkan ulang framing "drop" murni dari Insight 45** — residual memang membawa sinyal yang bisa dipakai, hanya bukan linear. Ini persis alasan `tc_residual` di-engineer sebagai fitur mandiri, bukan informasi anomali billing-nya dibuang bersama `TotalCharges`.

<p align="center"><img src="../assets/images/eda-insight-64-residual-totalcharges-konfirmasi-non-linear.png" alt="Residual TotalCharges vs churn — pola non-linear di seluruh desil" width="800"></p>

**Insight 65 — Merevisi `EXPECTED_IMPORTANT_FEATURES`.** Ranking komposit (rata-rata ranking tiap fitur berdasarkan |Pearson| dan chi²) menghasilkan, berurutan: `Contract` (rank komposit 1,5), `tenure` (2,0), `PaymentMethod` (2,5), `InternetService` (3,0), `OnlineSecurity` (4,0). Dibandingkan dengan daftar placeholder dari Insight 32 (`Contract, tenure, MonthlyCharges, TotalCharges, InternetService`), ini menghapus `MonthlyCharges` dan `TotalCharges` (yang terakhir sudah hilang sesuai Insight 45) dan menambah `PaymentMethod` dan `OnlineSecurity`. **Daftar revisi — `['Contract', 'tenure', 'PaymentMethod', 'InternetService', 'OnlineSecurity']` — adalah daftar persis yang dipakai sebagai `EXPECTED_IMPORTANT_FEATURES` di XAI Gate #1.**

---

## Fase 8B — Analisis Tambahan: Gap Penting (Insight 66–69)

**Insight 66 — Optimasi batas `tenure_group`.** Decision tree dangkal (depth 1–2) di-fit pada `tenure` saja untuk memprediksi churn, menemukan split tunggal terbaiknya di **17,5 bulan**, dan set split dua-level terbaiknya di **[2, 18, 44]**. Membandingkan batas 4-grup hasilnya `[0, 2, 18, 44, 72]` terhadap batas intuisi-domain awal `[0, 12, 36, 72]`: spread data-driven **54,90%** (G1 0–2bln: churn 60,57%, G2 2–18bln: 41,33%, G3 18–44bln: 19,69%, G4 44–72bln: 5,67%) vs. spread domain 42,43% — peningkatan **+12,47 poin persentase**. **Batas data-driven inilah yang dipakai di preprocessing.**

<p align="center"><img src="../assets/images/eda-optimasi-boundary-tenure-group.png" alt="Optimasi batas tenure_group — bin domain vs data-driven" width="800"></p>

**Insight 67 — Fitur apa yang paling membedakan *di dalam* zona overlap** (segmen ambigu 67.747-pelanggan yang sama dari Insight 56)? Diranking berdasarkan spread churn rate di dalam zona: `InternetService` **32,98%** (DSL 15,91% vs. Fiber 48,89%), `PaymentMethod` 26,61%, `OnlineSecurity` 19,95%, `Dependents` 17,93%, `TechSupport` 17,39%, `PaperlessBilling` 16,07%, `OnlineBackup` 13,85%, `SeniorCitizen` 13,47%, `Partner` 11,98%, `DeviceProtection` 11,56%. `tenure` sendiri juga masih memisahkan hasil secara berarti bahkan di dalam pita tenure sempit ini (mean 13,99 untuk churner vs. 22,56 untuk non-churner di dalam zona, p≈0). `InternetService` yang memuncaki daftar ini, bahkan di segmen tersulit model, memperkuat inklusinya di `EXPECTED_IMPORTANT_FEATURES`.

**Insight 68 — "Churner lambat" vs. pelanggan "premium loyal".** Churner lambat (churn, tenure ≥ 36 bulan, n=20.849): mean tenure 52,33, mean `MonthlyCharges` $94,69. Premium loyal (tidak pernah churn, tenure ≥ 36 bulan, `MonthlyCharges` ≥ $70, n=148.089): mean tenure 61,85, mean `MonthlyCharges` $94,86 — **spend hampir identik dan tenure serupa**. Namun 4 dari 10 fitur kategorikal masih berbeda modusnya: `Contract` (M2M 66% vs. Two-year 55%), `PaymentMethod` (Electronic check 67% vs. Credit-card-auto 38%), `OnlineSecurity` (No 76% vs. Yes 59%), `TechSupport` (No 71% vs. Yes 62%). Bahkan di antara pelanggan yang terlihat hampir identik dari sisi tenure dan spend, syarat kontrak dan adopsi layanan support tetap memisahkan siapa yang bertahan dari siapa yang akhirnya pergi.

**Insight 69 — Stabilitas fitur hasil engineering lintas subgrup `SeniorCitizen`.** Apakah pola risiko `tenure_group` berlaku untuk pelanggan senior maupun non-senior? Non-senior: New 44,7% → Mid 20,6% → Loyal 5,4% (monoton). Senior: New 77,1% → Mid 55,3% → Loyal 23,0% (juga monoton — bergeser lebih tinggi secara keseluruhan, tapi bentuknya sama). Arah `is_auto_payment` (non-auto > auto churn) berlaku di kedua grup. Arah `monthly_to_total_ratio` (churner > non-churner) berlaku di kedua grup. **Ketiga fitur hasil engineering terkonfirmasi stabil** — pola prediktifnya bukan artefak satu irisan demografis.

---

## Fase 9 — Layer 1 Data Failure Assessment

Fase ini berbeda dari delapan fase sebelumnya: alih-alih menghasilkan temuan baru, fase ini menjalankan baterai tetap 7 pemeriksaan otomatis *terhadap* kesimpulan yang sudah dicapai, secara khusus memburu leakage, korelasi semu, dan label noise. Fase ini menghasilkan skor komposit dan rekomendasi Go/No-Go biner. Hasilnya layak dilaporkan utuh, bukan diringkas secara menguntungkan.

| Check | Yang diuji | Hasil | Status |
|---|---|---|---|
| **L1.1** Correlation threshold | Ada fitur dengan \|r vs. target\| > 0,6? | 0 dari 19 fitur ditandai | ✅ LULUS |
| **L1.2** Feature availability | Apakah setiap fitur tersedia saat inference? | 0 fitur tidak tersedia | ✅ LULUS |
| **L1.3** Target-encoding leakage | Ada fitur yang efektifnya cuma restatement dari target? | Spread kategorikal maks 0,42 (threshold ~1,0); |r| numerik maks 0,42 (threshold 0,95) | ✅ LULUS |
| **L2.1** Stratified correlation | Apakah korelasi fitur dengan churn stabil di subgrup `Contract`/`InternetService` (flag jika bergeser > 0,3)? | 2 pasangan ditandai (`tenure` di dalam kontrak One-year dan Two-year) | ❌ GAGAL |
| **L2.2** Simpson's paradox | Ada fitur yang arah korelasinya *berbalik* di dalam subgrup? | 3 kasus pembalikan ditemukan (`tenure`×Contract di 2 subgrup; `MonthlyCharges`×InternetService di 2 subgrup) | ❌ GAGAL |
| **L4.1** Near-duplicate labels | Di antara pelanggan dengan fitur kunci identik, seberapa besar label tidak sepakat (sampel n=50.000)? | Estimasi label noise **15,59%** (threshold: <5%) | ❌ GAGAL |
| **L4.2** Label consistency | Apakah zona aman/risiko dari Insight 55/48 tetap konsisten? | 2 dari 2 zona aman konsisten; 1 dari 1 zona risiko yang dicek meleset dari rate yang diharapkan | ❌ GAGAL |

**Skor komposit: 0,43. Verdict: GAGAL. Rekomendasi: NO-GO.**

### Apa artinya ini sebenarnya

Tiga pemeriksaan yang paling penting untuk validitas pipeline modeling — **apakah ada leakage** — semuanya lolos bersih (L1.1–L1.3). Tidak ada fitur yang merupakan salinan tersamar dari target, tidak ada fitur yang tidak tersedia saat inference, dan tidak ada korelasi yang implausibel kuat. Itulah hasil yang paling krusial, dan itu bertahan.

Empat check yang gagal adalah kategori masalah yang berbeda — **confounding dan label noise**, bukan leakage — dan catatan notebook sendiri layak dikutip langsung, bukan diparafrasekan:

- Soal pembalikan Simpson's paradox (L2.2): *"paradox tidak selalu masalah — bisa valid secara domain."* Model yang split berdasarkan `Contract` sebelum mempertimbangkan `tenure` (seperti yang dilakukan model berbasis tree mana pun) akan secara alami mempelajari hubungan spesifik-subgrup yang benar, alih-alih disesatkan oleh satu koefisien global — salah satu alasan performa individual logistic regression yang lebih lemah di proyek ini (perbandingan baseline pada keputusan #1 README) tidak mengejutkan, dan kenapa kandidat berbasis tree diprioritaskan.
- Soal label noise near-duplicate (L4.1): notebook secara eksplisit menunda investigasi lebih dalam, mencatat *"Confident Learning tersedia setelah baseline model selesai"* — artinya check ini menandai *gejala* yang layak diselidiki dengan tools berbasis model nanti, bukan kesimpulan untuk ditindaklanjuti dengan EDA saja. Untuk dataset Kaggle Playground Series — dihasilkan sintetis dari dataset nyata lewat model generatif — sejumlah stokastisitas yang disuntikkan di antara profil yang nyaris identik juga merupakan karakteristik yang diharapkan dari proses pembangkitan data, bukan berarti bug di pipeline.
- Soal inkonsistensi zona L4.2: temuan aktualnya lebih sempit dari kedengarannya — satu kombinasi "risiko tertinggi" yang sebelumnya teridentifikasi (Month-to-month + Fiber optic, churn 55,01%) sekadar tidak melewati bar 60% spesifik yang dipakai check ini untuk mendefinisikan "zona risiko," meski tetap (dengan benar) menjadi kombinasi berisiko tertinggi yang ditemukan di mana pun di Insight 48. Itu lebih merupakan artefak kalibrasi threshold dari check itu sendiri ketimbang temuan tentang datanya.

**Tidak satu pun dari keempat temuan ini menghalangi proyek untuk lanjut ke preprocessing dan modeling** — verdict NO-GO adalah rekomendasi internal Fase 9 sendiri pada checkpoint itu secara terisolasi, bukan kondisi berhenti di level proyek, dan dua dari tujuh check (`L3.1` PSI distribution-shift, pemeriksaan lanjutan `L4.x` Confident Learning) memang sengaja ditunda by design ke tahap preprocessing dan post-baseline, di mana keduanya punya lebih banyak informasi untuk dikerjakan. Yang secara konkret dipengaruhi oleh hasil Fase 9: preferensi terhadap model berbasis tree (yang tahan terhadap confounding subgrup yang ditemukan di sini) di atas model linear murni, dan kehati-hatian umum terhadap terlalu percaya pada satu koefisien korelasi global tanpa mengecek apakah itu tetap berlaku di dalam subgrup kunci — persis disiplin yang diterapkan sepanjang Fase 4 dan 8.

---

## Dari 69 Insight ke Pipeline Preprocessing

Menelusuri garis langsung dari EDA ini ke `notebooks/tccp-preprocessing-v2.ipynb`:

- **Di-drop:** `id` (Insight 1, tidak ada makna prediktif), `gender` (Insight 25 & 30, effect size dapat diabaikan meski signifikan secara teknis), `TotalCharges` (Insight 45, redundan; Insight 64 merevisi ini menjadi mempertahankan fitur *residual* alih-alih membuang informasinya sepenuhnya).
- **Di-engineer dan dipertahankan:** `tc_residual` (Insight 45→64), `monthly_to_total_ratio` (Insight 41), `is_auto_payment` (Insight 42), `tenure_group` dengan batas data-driven (Insight 40→66), `service_count` dihitung kondisional (Insight 39→60), `has_any_addon` dihitung kondisional (Insight 43→61).
- **Dipertimbangkan tapi sengaja tidak diimplementasikan:** `addon_to_monthly_ratio` (Insight 44 — contoh verdict EDA yang tidak bertahan sampai keputusan final), fitur interaksi eksplisit `PaymentMethod`×`Contract` (Insight 62 — dinilai saturasi, redundan dengan main effect).
- **Di-encode struktural, bukan sebagai kategorikal biasa:** keenam kolom add-on dan `MultipleLines`, memakai skema −1/0/1 yang divalidasi aman oleh nol pelanggaran structural dependency (Insight 33, 34).
- **One-hot encoded (bukan ordinal):** `Contract`, `InternetService`, `PaymentMethod`, dan `tenure_group` — karena di setiap kasus terbukti jarak antar kategori tidak setara (Insight 21 dan sepanjang Fase 3).
- **Dipertahankan meski terlihat redundan di permukaan:** `SeniorCitizen` (Insight 63 mengonfirmasi ini bukan sekadar proxy `Contract`/`InternetService`).
- **Implikasi ke family model:** penemuan berulang interaksi non-aditif (Insight 35, 37, 62), hubungan tidak monoton (Insight 58), dan pembalikan korelasi di dalam subgrup (Fase 9, L2.2) secara kolektif memotivasi memprioritaskan model berbasis tree (XGBoost, LightGBM) sebagai kandidat Tier 1 di atas logistic regression — persis tiering yang kemudian tercermin di `notebooks/tccp-modeling-baseline-v2.ipynb`.

---

[← Kembali ke README](../README.id.md) · [Walkthrough Interaktif](../web/id/) · [Notebook](../notebooks/)
