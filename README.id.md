<div align="center">

# Prediksi Churn Pelanggan Telco

**Pipeline ML end-to-end yang tidak berhenti di optimasi metrik — tapi juga memvalidasi apakah model benar karena alasan yang benar.**

![Python](https://img.shields.io/badge/python-3.11-blue)
![scikit--learn](https://img.shields.io/badge/scikit--learn-pipeline-orange)
![XGBoost](https://img.shields.io/badge/XGBoost-tuned-brightgreen)
![LightGBM](https://img.shields.io/badge/LightGBM-tuned-brightgreen)
![Optuna](https://img.shields.io/badge/Optuna-hyperparameter%20tuning-purple)
![SHAP](https://img.shields.io/badge/SHAP-XAI%20gate-red)
![Status](https://img.shields.io/badge/status-model%20selection%20complete-success)

[🇬🇧 Read in English](README.md) · [Analisis Statistik Mendalam](docs/eda-statistical-analysis.id.md) · [Walkthrough Interaktif](web/id/) · [Notebook](notebooks/)

</div>

---

## Versi Satu Kalimat

Dari setiap 100 pelanggan yang benar-benar akan berhenti berlangganan, sistem ini berhasil menandai **78 di antaranya** sebelum mereka pergi — dengan menggabungkan 594 ribu data pelanggan, 69 temuan EDA yang diverifikasi secara statistik, dan gerbang explainability dua tahap yang menolak model bukan karena skornya jelek, tapi karena **cara berpikirnya salah**.

## Kenapa Proyek Ini Dibuat

Bisnis langganan telekomunikasi kehilangan pendapatan berulang setiap kali seorang pelanggan churn, dan mempertahankan pelanggan lama hampir selalu lebih murah daripada mengakuisisi pelanggan baru. Tujuan praktis dari model churn bukanlah "akurasi tinggi" — model yang selalu memprediksi "tidak churn" saja sudah mendapat akurasi 77,5% di dataset ini, dan itu sama sekali tidak berguna. Tujuan sebenarnya adalah: **meranking pelanggan berdasarkan risiko churn cukup baik sehingga tim retensi bisa bertindak dari daftar pendek yang terkelola, dengan keyakinan bahwa cara berpikir model itu tahan diuji.**

Proyek ini membangun sistem tersebut secara end-to-end — dari data mentah sampai artifact model siap pakai — menggunakan dataset [Kaggle Playground Series S6E3](https://www.kaggle.com/competitions/playground-series-s6e3) (594.194 baris, dibuat secara sintetis berdasarkan dataset klasik Telco Customer Churn).

## Alur Pipeline

```mermaid
flowchart LR
    A["01 · EDA<br/>9 fase, 69 insight"] --> B["02 · Preprocessing<br/>20 → 29 fitur"]
    B --> C["03 · Baseline Training<br/>10 kombinasi model"]
    C --> D["04 · XAI Gate #1<br/>cek nalar, sebelum tuning"]
    D --> E["05 · Hyperparameter Tuning<br/>Optuna, 100 trial/model"]
    E --> F["06 · XAI Gate #2<br/>cek nalar, setelah tuning"]
    F --> G["07 · Final Evaluation<br/>Voting Ensemble terpilih"]

    style D fill:#fff3cd,stroke:#e6a817
    style F fill:#fff3cd,stroke:#e6a817
    style G fill:#d4edda,stroke:#2e8b57
```

Dua tahap berwarna kuning di atas adalah bagian yang biasanya dilewatkan kebanyakan portofolio prediksi churn: **XAI Quality Gate** yang berjalan *sebelum* hyperparameter tuning (bukan cuma setelahnya), khusus untuk menangkap model yang mendapat metrik bagus dengan bersandar pada sinyal yang salah. Sebuah model harus lolos gerbang ini dua kali — sekali di baseline mentah, sekali lagi setelah tuning — sebelum layak masuk seleksi final.

## Sekilas Angka

| | |
|---|---|
| Dataset | 594.194 baris · 21 kolom mentah · 0 nilai hilang |
| Class imbalance | 3,44× (77,5% tidak churn vs. 22,5% churn) |
| Fitur hasil engineering | 29 (dari 20 kolom input yang terpakai) |
| Model dievaluasi di baseline | 10 kombinasi (4 algoritma × 2 strategi balancing + ensemble) |
| Model di-tuning dengan Optuna | 6 kandidat individual × 100 trial + pencarian bobot ensemble (30 trial) |
| **Model final** | **Voting Ensemble** (LightGBM + XGBoost×2, bobot 5:3:1) |
| **PR-AUC (validasi)** | **0,7525** |
| **Recall churn (validasi)** | **78,2%** |
| **Precision churn (validasi)** | **63,8%** |

## Enam Keputusan yang Benar-Benar Berpengaruh

Ini adalah pilihan-pilihan yang benar-benar membentuk hasil akhir — bukan daftar lengkap semua parameter, tapi yang kalau diputuskan berbeda akan menghasilkan model yang berbeda secara signifikan. Klik untuk membuka masing-masing.

<details>
<summary><strong>1. PR-AUC sebagai metrik utama, bukan akurasi</strong></summary>

<br>

**Masalahnya:** dengan 77,5% pelanggan tidak churn, model yang memprediksi "tidak churn" untuk semua orang mendapat akurasi 77,5% tanpa belajar apa pun.

**Keputusannya:** setiap model di proyek ini dipilih, di-tuning, dan diranking berdasarkan **PR-AUC** (average precision), yang jauh lebih sensitif terhadap performa di kelas minoritas (churn) dibanding akurasi atau bahkan ROC-AUC. Akurasi sama sekali tidak dihitung di notebook evaluasi manapun — untuk dataset ini, akurasi justru menyesatkan.

**Bukti:** distribusi target adalah 460.377 tidak churn vs. 133.817 churn (imbalance 3,44×), dikonfirmasi dengan 0 nilai hilang di seluruh 21 kolom.
</details>

<details>
<summary><strong>2. Dua strategi balancing diuji paralel, bukan diasumsikan</strong></summary>

<br>

**Masalahnya:** untuk data imbalanced, class-weighting dan oversampling (SMOTE) sama-sama teknik standar, tapi mana yang benar-benar membantu tergantung karakteristik datasetnya — mengasumsikan satu tanpa menguji keduanya adalah jalan pintas yang umum diambil.

**Keputusannya:** setiap algoritma (XGBoost, LightGBM, Random Forest, Logistic Regression) dilatih dua kali — sekali dengan `class_weight`, sekali dengan SMOTE yang hanya diterapkan pada fold training — lalu dibandingkan head-to-head di tahap baseline. SMOTE tidak pernah diterapkan ke data validasi atau test, di eksperimen manapun, di tahap manapun.

**Hasil:** varian `class_weight` menang di semua model berbasis tree; SMOTE hanya membantu tipis model yang memang paling lemah (Random Forest), yang toh akhirnya dieliminasi (lihat keputusan berikutnya). Random Forest didrop total di tahap baseline — kedua variannya mendapat recall di bawah ambang bisnis minimum 0,75 (0,5848 dan 0,7133).
</details>

<details>
<summary><strong>3. XAI Quality Gate berjalan sebelum tuning — bukan cuma sesudahnya</strong></summary>

<br>

**Masalahnya:** hyperparameter tuning itu mahal (100 trial Optuna × 3-fold CV per model, puluhan menit sampai jam per model). Menghabiskan budget itu untuk model yang sudah belajar dari sinyal yang salah adalah komputasi yang sia-sia — dan lebih buruk lagi, tuning bisa membuat model dengan nalar buruk justru *terlihat* lebih bagus tanpa benar-benar menjadi lebih bisa dipercaya.

**Keputusannya:** sebelum tuning apa pun, setiap kandidat baseline dijalankan lewat **XAI Gate #1** — empat pemeriksaan (D1 Relevance, D2 Directionality, D3 Magnitude, D4 Consistency) yang memeriksa nilai SHAP, permutation importance, dan built-in feature importance untuk memverifikasi model bersandar pada sinyal yang masuk akal, ke arah yang masuk akal, tanpa terlalu terkonsentrasi atau terlalu rata di satu fitur. Sistem keputusan 3 jalur kemudian mengalokasikan budget tuning: lolos keempat pemeriksaan → 100 trial; hanya lolos dua yang wajib (D1+D2) → 30 trial; gagal salah satu yang wajib → dieliminasi sebelum tuning dimulai.

**Hasil:** keenam kandidat yang tersisa lolos semua pemeriksaan dan diarahkan ke budget penuh 100 trial. Gerbang yang sama (Gate #2) berjalan lagi *setelah* tuning, termasuk analisis SHAP komposit untuk Voting Ensemble — mengonfirmasi tuning tidak mengikis kualitas nalar model di sepanjang proses.
</details>

<details>
<summary><strong>4. Voting Ensemble menang tipis atas satu model tunggal</strong></summary>

<br>

**Masalahnya:** ensemble menambah kompleksitas dan biaya inferensi. Itu hanya sepadan kalau keuntungannya nyata, bukan sekadar noise.

**Keputusannya:** setelah tuning, 3 model individual terbaik (LightGBM class_weight, XGBoost class_weight, XGBoost SMOTE) digabung jadi ensemble soft-voting, dengan **bobot voting itu sendiri** dioptimasi lewat pencarian Optuna 30 trial (bukan default bobot sama rata).

**Hasil:** pencarian ini konvergen ke bobot **5:3:1**, mengangkat PR-AUC dari 0,7522 (model tunggal terbaik setelah tuning) ke **0,7525** — kenaikan nyata tapi sederhana. Margin ini dilaporkan apa adanya, tidak dibesar-besarkan: ensemble menang, tapi model LightGBM tunggal juga tetap pilihan yang bisa dipertanggungjawabkan kalau kesederhanaan inferensi lebih penting daripada 0,03 poin terakhir PR-AUC.
</details>

<details>
<summary><strong>5. Threshold prediksi dikalibrasi F1-optimal, bukan default 0,5</strong></summary>

<br>

**Masalahnya:** cutoff default 0,5 pada probabilitas prediksi adalah konvensi arbitrer yang tidak berhubungan dengan struktur biaya masalah bisnis ini.

**Keputusannya:** threshold final dipilih dengan menelusuri seluruh kurva precision-recall untuk mencari titik yang memaksimalkan F1, dengan pengaman: jika recall di titik F1-optimal jatuh di bawah 0,60, threshold dilonggarkan sampai recall memenuhi batas itu (pelanggan churn yang terlewat dianggap lebih mahal daripada alarm palsu).

**Hasil:** threshold = **0,6238**, menghasilkan recall = 0,782 dan precision = 0,638 — artinya di 89.129 pelanggan set validasi (20.072 di antaranya benar-benar churn), model berhasil menandai 15.696 dengan benar, dengan konsekuensi 8.916 pelanggan ditandai keliru sebagai berisiko.
</details>

<details>
<summary><strong>6. Segmen tenure berbasis data mengalahkan batas kalender yang "intuitif"</strong></summary>

<br>

**Masalahnya:** cara intuitif mengelompokkan masa berlangganan pelanggan adalah logika kalender — 0–12 bulan, 1–3 tahun, 3+ tahun. Rapi, tapi rapi tidak sama dengan informatif.

**Keputusannya:** batas tenure dioptimasi langsung terhadap seberapa jauh churn rate terpisah antar kelompok, bukan diasumsikan. Versi batas domain `[0, 12, 36, 72]` (3 kelompok) diuji melawan versi data-driven `[0, 2, 18, 44, 72]` (4 kelompok) dengan membandingkan seberapa besar churn rate menyebar antar kelompok.

**Hasil:** batas data-driven memisahkan churn rate sebesar **54,90%** antar kelompok vs. **42,43%** untuk versi kalender — peningkatan **+12,47 poin persentase**. Kelompok yang dihasilkan juga bercerita lebih tajam: G1 (0–2 bulan) churn 60,6%, G2 (2–18 bulan) 41,3%, G3 (18–44 bulan) 19,7%, dan G4 (44–72 bulan) hanya 5,7% — gradien risiko yang jauh lebih curam dan actionable dibanding pengelompokan kalender.
</details>

## Apa yang Sebenarnya Dipelajari Model

XAI gate bukan sekadar filter lulus/gagal — ia menghasilkan jawaban konkret untuk pertanyaan "model ini sebenarnya memperhatikan apa?" Berikut SHAP importance agregat (weighted) dari tiga komponen ensemble final:

<p align="center">
  <img src="assets/images/gate1-shap-comparison-all-models.png" alt="Perbandingan SHAP feature importance di 6 kandidat tuning" width="850">
</p>

Di semua kandidat — berbasis tree atau linear, class-weighted atau SMOTE-balanced — lima sinyal yang sama selalu mendominasi: **tipe kontrak**, **metode pembayaran**, **tipe layanan internet**, **tenure**, dan **tagihan bulanan**. Konsistensi ini di berbagai arsitektur model yang sangat berbeda justru menjadi bukti bahwa model menemukan pola nyata, bukan artefak dari kekhasan satu algoritma. Pemeriksaan arah juga mengonfirmasi sinyal-sinyal ini bergerak sesuai ekspektasi: tenure lebih panjang menurunkan risiko churn, tagihan bulanan lebih tinggi menaikkannya, dan residual tagihan positif besar (proxy anomali penagihan) menaikkannya — semua terkonfirmasi secara statistik di EDA dan diverifikasi ulang lewat korelasi SHAP setelah training.

## Hasil

**Baseline → Tuned** (set validasi, PR-AUC):

| Model | Baseline | Tuned | Δ | Waktu Optuna |
|---|---:|---:|---:|---:|
| LightGBM (class_weight) | 0,7514 | 0,7522 | +0,0008 | 60,4 menit |
| XGBoost (class_weight) | 0,7512 | 0,7521 | +0,0009 | 61,9 menit |
| XGBoost (SMOTE) | 0,7479 | 0,7485 | +0,0006 | 135,7 menit |
| LightGBM (SMOTE) | 0,7464 | 0,7477 | +0,0013 | 125,3 menit |
| Logistic Regression (class_weight) | 0,7410 | 0,7410 | −0,0000 | 21,0 menit |
| Logistic Regression (SMOTE) | 0,7407 | 0,7406 | −0,0001 | 112,4 menit |
| **Voting Ensemble** (bobot 5:3:1) | — | **0,7525** | — | 30,4 menit |

**Model final terpilih — Voting Ensemble** (set validasi, threshold = 0,6238):

| Metrik | Skor |
|---|---:|
| PR-AUC | 0,7525 |
| ROC-AUC | 0,9155 |
| F1 (kelas churn) | 0,7025 |
| Recall (kelas churn) | 0,7820 |
| Precision (kelas churn) | 0,6377 |
| Specificity | 0,8709 |
| Accuracy | 0,8509 |

Confusion matrix pada threshold terpilih (89.129 pelanggan set validasi, 20.072 di antaranya benar-benar churn):

| | Prediksi: Tidak Churn | Prediksi: Churn |
|---|---:|---:|
| **Aktual: Tidak Churn** | 60.141 (TN) | 8.916 (FP) |
| **Aktual: Churn** | 4.376 (FN) | 15.696 (TP) |

Semua angka di atas diukur pada set **validasi** yang di-hold-out (89.129 pelanggan, tidak pernah dipakai untuk fitting langkah preprocessing atau model manapun). Selama baseline training, PR-AUC setiap model juga dicek tambahan terhadap set **test** terpisah sebagai sanity check kebocoran/overfitting — gap val-vs-test berkisar 0,0000 sampai 0,0018 di seluruh 10 baseline run (yang terbesar dari Random Forest, yang toh sudah dieliminasi karena recall), menunjukkan generalisasi yang stabil, bukan kebetulan split validasi yang beruntung.

## Yang Membuat Proyek Ini Berbeda

- **Disiplin no-leakage ditegakkan secara struktural, bukan sekadar konvensi** — seluruh pipeline preprocessing adalah satu objek sklearn-compatible yang di-fit *hanya* pada training split; SMOTE diterapkan ulang di setiap fold cross-validation selama tuning (tidak pernah pada seluruh training set sebelum CV, yang akan membocorkan duplikat hasil oversampling antar fold).
- **Gerbang explainability dua tahap, bukan satu plot SHAP di akhir** — model diperiksa dari sisi *relevance* (apakah fitur yang benar yang berpengaruh?), *directionality* (apakah arahnya benar?), *magnitude* (apakah pengaruhnya terkonsentrasi secara rapuh atau masuk akal?), dan *consistency* (apakah SHAP, permutation importance, dan built-in importance model sepakat?) — dilakukan sebelum dan sesudah tuning.
- **Setiap keputusan preprocessing dan feature engineering bisa ditelusuri balik ke temuan EDA bernomor yang bisa diverifikasi** — lihat [analisis statistik mendalam](docs/eda-statistical-analysis.id.md) untuk seluruh 69 insight beserta uji statistik dan effect size di baliknya.
- **Nilai null struktural di-encode sebagai struktur, bukan missingness** — kategori seperti "No internet service" dipetakan ke `-1` yang berbeda (bukan digabung ke bucket yang sama dengan "No"), menjaga fakta bahwa ini bukan *pilihan* pelanggan, tapi constraint. Diverifikasi terhadap 140.727 baris tanpa satu pun pelanggaran structural dependency.
- **Bobot voting ensemble dicari, bukan diasumsikan sama rata** — pencarian Optuna 30 trial atas bobot integer [1,5] konvergen ke 5:3:1 (memberi bobot jauh lebih besar ke model LightGBM peringkat teratas dibanding dua lainnya) alih-alih default bobot sama rata.

## Struktur Repository

```
telco-churn-portfolio/
├── README.md                          ← versi Bahasa Inggris
├── README.id.md                       ← Anda di sini (Bahasa Indonesia)
├── docs/
│   ├── eda-statistical-analysis.md    ← analisis mendalam 69 insight (EN)
│   └── eda-statistical-analysis.id.md ← versi sama, Bahasa Indonesia
├── notebooks/                         ← 7 notebook final, referensi read-only
│   ├── tccp-eda.ipynb                     01 · EDA — 9 fase, 69 insight
│   ├── tccp-preprocessing-v2.ipynb        02 · Feature engineering & pipeline encoding
│   ├── tccp-modeling-baseline-v2.ipynb    03 · Perbandingan 10 kombinasi model baseline
│   ├── tccp-xai-gate-1.ipynb              04 · Validasi nalar sebelum tuning
│   ├── tccp-hyperparameter-tuning.ipynb   05 · Tuning Optuna + pencarian bobot ensemble
│   ├── tccp-xai-gate-2.ipynb              06 · Validasi nalar setelah tuning
│   └── tccp-evaluation.ipynb              07 · Ranking final & seleksi model
├── assets/images/                     ← 42 chart diekstrak langsung dari output notebook
├── web/                                ← walkthrough interaktif dwibahasa (en/, id/)
└── scripts/extract_images.js          ← utilitas ekstraksi chart yang reproducible
```

## Tech Stack

Python 3.11 · pandas / NumPy · scikit-learn (pipeline, `BaseEstimator`/`TransformerMixin`) · XGBoost · LightGBM · imbalanced-learn (SMOTE) · Optuna (TPE sampler + Median pruner) · SHAP · Weights & Biases (experiment tracking) · matplotlib / seaborn · dikembangkan dan dijalankan di Kaggle Notebooks

## Jelajahi Lebih Lanjut

- 📊 **[Analisis Statistik Mendalam](docs/eda-statistical-analysis.id.md)** — seluruh 69 insight EDA lengkap dengan hipotesis, uji statistik, dan effect size, untuk siapa pun yang ingin memverifikasi rigor di balik keputusan-keputusan di atas.
- 🖱️ **[Walkthrough Interaktif](web/id/)** — telusuri ketujuh tahap pipeline lengkap dengan chart asli dan alasan di balik setiap keputusan, secara visual.
- 📓 **[Notebook](notebooks/)** — analisis asli, tanpa disunting, secara lengkap.

---

<div align="center">

*Proyek ini sengaja berhenti di tahap seleksi model — tidak ada klaim deployment. Dibuat sebagai portofolio yang mendemonstrasikan metodologi ML end-to-end, dari eksplorasi statistik sampai seleksi model yang divalidasi explainability-nya.*

</div>
