# Panduan Pengguna PsyStat

**Versi 2.1.0** &nbsp;|&nbsp; Aplikasi statistik desktop untuk psikologi dan ilmu-ilmu sosial

**Penulis:** Tery Setiawan (Universitas Kristen Maranatha & Radboud University)  
**DOI:** [10.5281/zenodo.21702055](https://doi.org/10.5281/zenodo.21702055)  
**Lisensi:** MIT &nbsp;|&nbsp; **Kode sumber:** <https://github.com/terysetn02-source/psystat>

> **Cara menggunakan panduan ini.** Jika Anda baru mengenal PsyStat, bacalah Bab 1–4 (sekitar 15 menit), lalu langsung menuju bab untuk analisis yang Anda perlukan. Setiap bab analisis memiliki tata letak yang sama: *kapan menggunakannya*, *cara menjalankannya*, *hasil yang diperoleh*, dan *cara melaporkannya*. Bab 27 berisi tutorial langkah demi langkah untuk setiap modul dengan menggunakan dataset contoh yang disertakan dalam aplikasi.

---

## Daftar Isi

1. [Pendahuluan](#1-pendahuluan)
2. [Instalasi](#2-instalasi)
3. [Memulai dengan cepat (10 menit)](#3-memulai-dengan-cepat-10-menit)
4. [Antarmuka PsyStat](#4-antarmuka-psystat)
5. [Manajemen Data](#5-manajemen-data)
6. [Visualisasi Data](#6-visualisasi-data)
7. [Statistik Deskriptif & Tabulasi Silang](#7-statistik-deskriptif--tabulasi-silang)
8. [Item Analysis & CVI](#8-item-analysis--cvi)
9. [Correlation](#9-correlation)
10. [Compare Means (uji-t)](#10-compare-means-uji-t)
11. [Analysis of Variance](#11-analysis-of-variance)
12. [Regresi](#12-regresi)
13. [Analisis Mediasi](#13-analisis-mediasi)
14. [PCA Kategorikal (CATPCA)](#14-pca-kategorikal-catpca)
15. [Analisis Klaster & Profil (LCA)](#15-analisis-klaster--profil-lca)
16. [Prakiraan (Deret Waktu) & Kurva Pertumbuhan Laten](#16-prakiraan-deret-waktu--kurva-pertumbuhan-laten)
17. [Analisis Faktor Eksploratori (EFA)](#17-analisis-faktor-eksploratori-efa)
18. [Analisis Faktor Konfirmatori (CFA)](#18-analisis-faktor-konfirmatori-cfa)
19. [Pemodelan Persamaan Struktural (SEM)](#19-pemodelan-persamaan-struktural-sem)
20. [Analisis Jaringan](#20-analisis-jaringan)
21. [Analisis Daya Statistik](#21-analisis-daya-statistik)
22. [Analisis Bayesian](#22-analisis-bayesian)
23. [Mixed Models](#23-mixed-models)
24. [Multiple Imputation](#24-multiple-imputation)
25. [Mengekspor, menyimpan, dan pengaturan](#25-mengekspor-menyimpan-dan-pengaturan)
26. [Simpan otomatis dan pemulihan setelah crash](#26-simpan-otomatis-dan-pemulihan-setelah-crash)
27. [Tutorial dengan dataset contoh](#27-tutorial-dengan-dataset-contoh)
28. [Pemecahan masalah & FAQ](#28-pemecahan-masalah--faq)
29. [Catatan statistik, keterbatasan, dan referensi](#29-catatan-statistik-keterbatasan-dan-referensi)
30. [Cara mengutip PsyStat](#30-cara-mengutip-psystat)

---

## 1. Pendahuluan

### 1.1 Apa itu PsyStat?

PsyStat adalah aplikasi desktop gratis dan bersumber terbuka (open-source) untuk analisis statistik, yang dirancang bagi mahasiswa, psikolog, dan ilmuwan sosial. Aplikasi ini berada di antara dua kutub ekstrem: lingkungan pemrograman seperti R atau Python (andal, tetapi kurva belajarnya terjal) dan paket komersial berbasis klik (mudah, tetapi mahal dan kaku). Dengan PsyStat, Anda memuat dataset, memilih variabel dari sebuah daftar, menekan **Run**, lalu memperoleh tabel bergaya APA dan grafik siap terbit. Setiap analisis dihitung dengan pustaka ilmiah yang mapan (SciPy, statsmodels, pingouin, semopy, networkx, dan lainnya), dan banyak analisis juga menampilkan **sintaks R atau Python yang dapat direproduksi** sehingga Anda dapat memverifikasi atau memperluasnya.

### 1.2 Apa saja yang dapat dilakukan?

| Bidang | Modul |
|---|---|
| **Data** | Impor CSV / Excel / SPSS; penyuntingan bergaya lembar kerja; compute, recode, reverse-score, dummy-code; imputasi ganda untuk nilai hilang; undo/redo; simpan otomatis |
| **Mendeskripsikan** | Data Visualization, Descriptives & Crosstabs, Item Analysis & CVI, Correlation |
| **Membandingkan & memprediksi** | Compare Means, ANOVA / ANCOVA / MANOVA / pengukuran berulang, Regression (OLS dengan blok hierarkis, polinomial, logistik, multinomial, ordinal, ridge / lasso), Mediation, Mixed Models (multilevel dan longitudinal) |
| **Reduksi dimensi & pengelompokan** | CATPCA, Cluster & Profile Analysis (LCA), Exploratory Factor Analysis |
| **Model variabel laten** | Confirmatory Factor Analysis (juga untuk butir ordinal dan untuk membandingkan kelompok), Structural Equation Modeling (pembangun grafis + sintaks) |
| **Waktu & jaringan** | Forecasting (pemulusan eksponensial), Latent Growth Curve Models, Psychometric Network Analysis |
| **Perencanaan & inferensi** | Power Analysis (a priori, post-hoc, sensitivitas), Bayesian Analysis (BF₁₀/BF₀₁, interval kredibel) |

### 1.3 Apa yang *bukan* fungsi PsyStat

* PsyStat bukan pengganti pelatihan statistik. Aplikasi ini menjelaskan setiap analisis dan menandai masalah asumsi, tetapi **Anda** tetap bertanggung jawab memilih metode yang tepat dan menafsirkannya.
* PsyStat tidak mencakup semua model. Misalnya, model campuran hanya untuk variabel hasil numerik dengan satu variabel pengelompokan, dan estimasi ordinal (WLSMV) serta perbandingan kelompok tersedia di CFA tetapi tidak di SEM. Bagian 29.2 memuat daftar batasannya.
* Hasil dihitung dengan algoritme yang terdokumentasi dan teruji, tetapi tidak ada perangkat lunak yang bebas dari galat. Untuk pekerjaan yang berisiko tinggi, verifikasilah hasil utama dengan program kedua, dan laporkan ketidaksesuaian apa pun di GitHub.

### 1.4 Persyaratan sistem

| | Windows | macOS |
|---|---|---|
| Sistem operasi | Windows 10 atau 11 (64-bit) | macOS 12 Monterey atau lebih baru |
| Prosesor | CPU 64-bit apa pun | Apple Silicon (M1–M4) **atau** Intel |
| Memori | 4 GB (disarankan 8 GB) | 4 GB (disarankan 8 GB) |
| Ruang disk | sekitar 1 GB | sekitar 1 GB |
| Layar | 1366 × 768 atau lebih besar (disarankan 1920 × 1080) | sama |

---

## 2. Instalasi

### 2.1 Windows

1. Buka halaman **Releases** proyek ini di GitHub, lalu unduh `PsyStat-Setup-x.y.z.exe` (installer) — atau `PsyStat-Windows-x.y.z.zip` jika Anda lebih suka salinan portabel yang tidak memerlukan instalasi.
2. Klik dua kali installer dan ikuti langkah-langkahnya. PsyStat akan ditambahkan ke menu Start (dan, jika dipilih, ke desktop).
3. **Peluncuran pertama — SmartScreen.** Karena aplikasi ini dibagikan secara gratis dan tidak ditandatangani dengan sertifikat penandatanganan kode berbayar, Windows mungkin menampilkan pesan *"Windows protected your PC"*. Klik **More info → Run anyway**. Hal ini hanya terjadi sekali.
4. Jalankan **PsyStat** dari menu Start. Peluncuran pertama dapat memakan waktu 10–30 detik karena pustaka ilmiah sedang dimuat; peluncuran berikutnya lebih cepat.

### 2.2 macOS

1. Unduh citra disk (disk image) yang sesuai dengan Mac Anda:
   * `PsyStat-x.y.z-macOS-AppleSilicon.dmg` untuk Mac dengan chip seri M, atau
   * `PsyStat-x.y.z-macOS-Intel.dmg` untuk Mac Intel.
   (Tidak yakin? Buka menu Apple → **About This Mac**: "Chip: Apple M…" berarti Apple Silicon; "Processor: Intel…" berarti Intel.)
2. Buka file `.dmg` dan seret **PsyStat** ke folder **Applications**.
3. **Peluncuran pertama — Gatekeeper.** Aplikasi ini tidak dinotarisasi oleh Apple, sehingga macOS akan menyatakan bahwa aplikasi "cannot be opened because the developer cannot be verified". Untuk membukanya sekali saja:
   * Di **Applications**, **klik kanan (atau Control-klik) PsyStat → Open → Open**; atau
   * Buka **System Settings → Privacy & Security**, gulir ke pesan tentang PsyStat, lalu klik **Open Anyway**.
   Setelah itu, PsyStat dapat dibuka secara normal dengan klik dua kali.
4. Jika macOS menyatakan aplikasi "damaged", buka **Terminal** dan jalankan: `xattr -dr com.apple.quarantine /Applications/PsyStat.app`

### 2.3 Menjalankan dari kode sumber (sistem apa pun dengan Python)

Pengguna tingkat lanjut dan kontributor dapat menjalankan PsyStat langsung dari kode sumbernya. Python **3.11 atau 3.12** disarankan.

```bash
git clone https://github.com/terysetn02-source/psystat.git
cd psystat
python -m venv .venv
# Windows:  .venv\Scripts\activate        macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
python psystat.py
```

### 2.4 Pembaruan dan penghapusan instalasi

* **Pembaruan:** unduh installer atau citra disk terbaru, lalu pasang di atas versi lama. File data Anda tidak pernah disimpan di dalam aplikasi, sehingga tidak ada yang hilang.
* **Menghapus instalasi (Windows):** Settings → Apps → PsyStat → Uninstall. **(macOS):** seret PsyStat dari Applications ke Bin (Tempat Sampah).

---

## 3. Memulai dengan cepat (10 menit)

Panduan singkat ini memuat data contoh, menjalankan tiga analisis, dan mengekspor hasilnya.

**Langkah 1 – Muat data contoh.** Pada bilah menu, pilih **File → Load Sample Data → Experiment Example (N=300) — Contact Study**. Data akan muncul di tab **Dataset** pada *Data Management*.

**Langkah 2 – Lihat datanya.** Gulir tabel. Buka tab **Variable Info** untuk melihat tipe dan skala pengukuran setiap variabel. Nilai yang hilang tampak sebagai sel kosong.

**Langkah 3 – Statistik deskriptif.** Klik **Descriptives & Crosstabs** pada bilah navigasi atas. Pada *Variables to Analyze*, pilih `prejudice_post` dan `contact_quality_post` (Ctrl/Cmd-klik untuk memilih beberapa), centang **Generate Descriptives**, lalu tekan **▶ Run Selected Analysis**. Sebuah tabel berisi N, rerata, SD, skewness, dan kurtosis akan muncul di sebelah kanan.

**Langkah 4 – Uji-t sampel independen.** Buka **Compare Means**. Pilih *Independent Samples*, atur **Dependent Variable** = `contact_quality_post` dan **Grouping Variable** = `condition`, lalu tekan **▶ Run Comparison**. Anda akan melihat bahwa kelompok Contact memperoleh skor jauh lebih tinggi daripada kelompok Control (t ≈ 10.9, efek besar, *d* Cohen ≈ 1.3). Sebuah plot raincloud digambar pada tab kedua.

**Langkah 5 – Sebuah grafik.** Buka **Data Visualization**, pilih **Plot Type = Bar Chart**, X = `condition` (diagram batang menghitung jumlah kasus di setiap kategori, sehingga variabel Y tidak diperlukan), lalu tekan **▶ Generate Graph**. Gunakan **↗ Pop Out Chart** untuk membukanya di jendela tersendiri.

**Langkah 6 – Ekspor.** Pada panel hasil mana pun, klik **💾 Export to Word/HTML**, pilih nama file, lalu buka file tersebut di Word atau di peramban. Untuk menyimpan data dan hasil bersama-sama, gunakan **File → Save Project**.

Itulah seluruh alur kerjanya: **muat → pilih variabel → jalankan → baca → ekspor**. Bab-bab selanjutnya menjelaskan setiap modul.

---

## 4. Antarmuka PsyStat

### 4.1 Gambaran umum

Jendela aplikasi memiliki empat area:

1. **Menu bar** (atas): File, Edit, Analyze, Settings, Help.
2. **Module bar** (di bawah menu): dua baris tombol, satu tombol untuk setiap modul. Klik sebuah tombol untuk berpindah modul.
3. **Settings panel** (di sebelah kiri setiap modul): daftar variabel, opsi, dan tombol **▶ Run**. Anda dapat menyeret pembatas antara panel kiri dan hasil untuk mengubah ukurannya, atau menyeretnya sampai ke kiri untuk menyembunyikan panel.
4. **Results panel** (kanan): setiap kali dijalankan, sebuah **tab baru** dibuka dengan cap waktu (misalnya *T-Test (14:32:07)*), sehingga hasil sebelumnya tidak pernah tertimpa. Semua tabel dan grafik dari satu kali analisis berada **pada satu halaman**. Tombol di bagian atas halaman melompat ke suatu bagian, misalnya *Results*, *Residuals*, atau *Syntax*. Bagian dengan tanda ▸ terlipat; klik untuk membukanya. Tutup tab dengan ✕. Grafik dapat dibuka di jendela tersendiri.

### 4.2 Menu

| Menu | Item |
|---|---|
| **File** | *New Window (Work on 2nd Dataset)*; *Open Project…* (Ctrl/Cmd + Shift + O); *Save Project* (Ctrl/Cmd + S); *Save Project As…* (Ctrl/Cmd + Shift + S); *Open Dataset (CSV, Excel, SPSS)* (Ctrl/Cmd + O); **Load Sample Data** (empat dataset contoh dan Examples Guide); *Save Dataset As…*; *Export All Results (Word/HTML)…* (Ctrl/Cmd + E); *Close Window* (Ctrl/Cmd + W) |
| **Edit** | *Undo* (Ctrl/Cmd + Z), *Redo* (Ctrl/Cmd + Y atau Ctrl/Cmd + Shift + Z) |
| **Analyze** | *Run Current Module* (Ctrl/Cmd + Enter); semua modul menurut namanya (Ctrl/Cmd + 1 sampai 9 untuk sembilan modul pertama) |
| **Settings** | *Toggle Light/Dark Mode*; *Decimal Formatting* (2, 3, atau 4 desimal pada semua tabel) |
| **Help** | *User Manual* (terbuka di peramban sebagai HTML atau PDF); *README / About PsyStat*; *Example Datasets Guide*; *About* |

**Bekerja tanpa mouse.** *Tab* berpindah antara tombol modul, pengaturan, dan hasil; *Spasi* menekan tombol yang sedang difokuskan (bergaris tepi). Setiap pengaturan memiliki nama yang dapat dibaca oleh pembaca layar.

### 4.3 Memilih variabel

Sebagian besar modul menggunakan kotak daftar yang diberi label sesuai fungsinya (misalnya *Dependent Variables*, *Fixed Factors*, *Covariates*). Anda dapat

* **mengklik** sebuah variabel untuk memilihnya, **Ctrl/Cmd-klik** untuk menambah pilihan, dan **Shift-klik** untuk memilih satu rentang;
* menggunakan tombol **🔍 Pop-up Select** di atas sebuah daftar untuk membuka jendela pemilihan yang lebih besar (berguna untuk dataset dengan banyak variabel), dan **Clear** untuk mengosongkan daftar;
* **menyeret** nama variabel dari panel *Available Variables* ke sebuah kolom isian (jika modul menyediakannya).

### 4.4 Membaca hasil

Tabel mengikuti **gaya APA 7**: *M*, *SD*, *t*, *F*, *p* dicetak miring, nilai *p* dilaporkan tanpa nol di depan (*p* = .032; *p* < .001), dan hasil yang signifikan disorot. Di bawah sebagian besar tabel, sebuah **Note** berwarna abu-abu menjelaskan statistik tersebut, menyatakan asumsi, dan mencantumkan referensinya. Banyak analisis diakhiri dengan **kalimat hasil APA** yang siap disunting dan, bila relevan, **Reproducible Syntax** dalam R dan Python.

**Analisis yang lama** berjalan di latar belakang. Setelah beberapa saat, sebuah jendela kecil menampilkan waktu yang telah berlalu, dan untuk bootstrap juga kemajuannya. **Cancel** menghentikan analisis; tidak ada yang ditambahkan ke hasil dan data Anda tidak berubah.

### 4.5 Mode terang dan gelap

**Settings → Toggle Light/Dark Mode** mengubah antarmuka. Tabel hasil selalu berada di halaman putih, seperti tampilannya saat diekspor atau dicetak. Jalankan ulang analisis untuk menggambar grafiknya dengan warna yang sesuai.

### 4.6 Beberapa dataset sekaligus

**File → New Window (Work on 2nd Dataset)** membuka jendela PsyStat kedua yang independen, misalnya untuk membandingkan dua file data secara berdampingan.

---

## 5. Manajemen Data

*Bilah modul: **Data Management**.* Di sinilah Anda memuat, memeriksa, mengedit, dan mentransformasi data. Modul ini memiliki dua tab: **📊 Dataset** (lembar kerja spreadsheet) dan **📋 Variable Info** (deskripsi setiap variabel).

### 5.1 Memuat data

* **File → Open Dataset (CSV, Excel, SPSS)**, atau tombol **📂 Load CSV/Excel/SPSS** di Data Management.
* Format yang didukung: **.csv**, **.xlsx / .xls** (Excel), dan **.sav** (SPSS).
* Tuliskan **nama variabel pada baris pertama** dan satu partisipan per baris. Sebisa mungkin hindari spasi dan karakter khusus pada nama variabel (gunakan `life_satisfaction_post`, bukan `Life satisfaction (post)`), dan kodekan data yang hilang sebagai sel kosong.
* **Berkas SPSS** mempertahankan kode numeriknya. Label variabel, label nilai, dan tingkat pengukuran dibaca dari berkas dan muncul di **Variable Info**. Jika Anda menginginkan label itu sendiri sebagai data, misalnya sebagai nama kelompok dalam tabel, pilih variabelnya di sana lalu tekan **Create Text Copy from Value Labels**.
* Untuk berlatih, gunakan **File → Load Sample Data** (lihat Bab 27).

### 5.2 Tab Dataset (spreadsheet)

Klik ganda sebuah sel untuk mengeditnya. Tombol pada toolbar:

| Tombol | Fungsinya |
|---|---|
| 🆕 New Sheet | Memulai dataset kosong |
| ✚ Add Row / ✚ Add N Rows | Menambahkan satu atau *N* baris kosong di bagian bawah |
| ✚ Add Variable | Menambahkan variabel (kolom) kosong yang baru |
| 🗑 Delete Row(s) / 🗑 Delete Col | Menghapus baris atau kolom yang dipilih |
| ✏ Rename Column | Mengganti nama variabel yang dipilih |
| ⬇ Fill Down | Menyalin nilai sel pertama yang dipilih ke bawah sepanjang seleksi |
| 📋 Paste from Clipboard | Menempelkan blok data yang disalin dari Excel atau tabel lain |
| 📄 Copy Selection | Menyalin sel yang dipilih |
| 💾 Save Dataset | Menyimpan ke CSV atau Excel |
| ↩ Undo / ↪ Redo | Mundur/maju melalui riwayat suntingan Anda (juga Ctrl/Cmd + Z / Y). Pengetikan di sel, penempelan, recode, dan perubahan label semuanya dapat dibatalkan; 50 langkah terakhir disimpan |

**Keamanan entri data.** Saat Anda mengetik pada kolom *numerik*, PsyStat hanya menerima angka yang valid (koma desimal seperti `1,5` dipahami sebagai 1.5). Jika Anda mengetik teks seperti `5.a2`, entri tersebut **ditolak**, nilai sebelumnya dikembalikan, dan sebuah pesan menjelaskan alasannya. Hal ini mencegah satu kesalahan ketik mengubah seluruh kolom numerik menjadi teks. Variabel baru yang masih kosong, atau kolom yang sudah berisi teks, menerima teks.

Klik kanan pada tabel untuk menyisipkan baris di atas atau di bawah baris yang dipilih.

Daftar **History** menampilkan operasi yang telah dilakukan pada dataset dalam sesi ini.

### 5.3 Tab Variable Info

Satu baris untuk setiap variabel, dengan kolom yang dapat diedit:

* **Variable Name**, **Variable Label** (judul deskriptif), dan **Value Labels** (misalnya `1=Low, 5=High`);
* **Measurement Scale**: *Nominal, Ordinal, Interval* atau *Ratio*;
* **Data Type**: *Numeric (Float), Integer, String/Text* atau *Category*;
* **Missing Values**: jumlah sel kosong (hanya-baca).

Menetapkan skala dan tipe yang benar membantu PsyStat menawarkan analisis yang sesuai (misalnya, memperlakukan teks sebagai variabel pengelompokan).

### 5.4 Mentransformasi data

Semua alat di bawah ini berada di panel kiri Data Management. Sebagian besar memiliki kotak centang **Create as new variable**: biarkan tercentang untuk mempertahankan variabel asli dan membuat variabel baru (disarankan), atau hapus centangnya untuk menimpa variabel asli.

| Alat | Gunakan untuk | Cara |
|---|---|---|
| **Sum / Mean / Subtract / Z-Score** | Membuat skor skala atau melakukan standardisasi | Pilih variabel pada *Select Variables*, ketik *New Name*, tekan **Sum (Total)**, **Mean**, **Subtract (V1−V2)** atau **Z-Score** |
| **Duplicate & Convert Variable** | Membuat salinan numerik dari variabel teks | Pilih *Original Variable*, beri nama salinannya, centang **Force to Numeric (unmatched text becomes missing)** jika perlu, tekan **Duplicate** |
| **Interaction & Dummy Variables** | Membuat suku hasil kali untuk moderasi, atau kode dummy | **Multiply & Create** mengalikan dua variabel. **Generate Dummy** menawarkan *Median Split (0/1)*, *Mean Split (0/1)* dan *One-Hot Encoding* |
| **Recode Variable** | Mengubah nilai | Pilih variabel dan ketik aturan seperti `Male=1, Female=2, 99=NaN` (dipisahkan koma; `NaN` berarti data hilang). Tekan **Recode Values** |
| **Reverse-Score Variables** | Membalik skor butir Likert yang berbunyi negatif | Pilih butir-butirnya, masukkan **Min** dan **Max** skala (untuk butir 1–5: 1 dan 5), tekan **Reverse Selected**. Skor *x* menjadi *Min + Max − x* |
| **Remove Cases (Rows)** | Mengeluarkan partisipan | Pilih variabel, sebuah kondisi (`==`, `!=`, `>`, `>=`, `<`, `<=`, `contains`, `is missing`) dan sebuah nilai, lalu **Remove Matching Rows**; atau daftarkan nomor baris dan tekan **Remove by Row Number** |

**Data yang hilang tetap hilang.** Kasus dengan sel kosong memperoleh sel kosong, bukan 0, pada hasil split, kode dummy, dan variabel hasil recode. *Remove Matching Rows* mempertahankan kasus yang nilainya hilang kecuali Anda memilih `is missing`. Pada **Subtract**, V1 dan V2 adalah variabel terpilih sesuai urutan daftar.

> **Tips.** Menghapus kasus mengubah data Anda. Tekan **↩ Undo** jika Anda salah menghapus baris, dan simpan dataset terlebih dahulu (**💾 Save Dataset**) jika Anda menginginkan salinan data yang lengkap.

### 5.5 Menyimpan

**File → Save Project** (Ctrl/Cmd + S) menyimpan data, label variabel dan label nilai, skala pengukuran, semua hasil, dan sintaks model CFA/SEM dalam satu berkas **.psystat**. **File → Open Project…** memunculkan semuanya kembali sehingga Anda dapat melanjutkan di lain hari. Grafik dalam hasil kembali sebagai gambar; riwayat undo tidak disimpan.

**File → Save Dataset As…** atau **💾 Save Dataset** hanya menuliskan datanya ke CSV atau Excel untuk digunakan di program lain. Berkas CSV dan Excel tidak menyimpan label maupun hasil.

Jika Anda menutup jendela atau membuka berkas lain saat ada pekerjaan yang belum disimpan, PsyStat menanyakan apakah pekerjaan itu akan disimpan. Data juga disimpan otomatis di latar belakang (Bab 26), tetapi **tetap simpan pekerjaan Anda sendiri**.

---

## 6. Visualisasi Data

*Bilah modul: **Data Visualization**.* Buat grafik berkualitas publikasi.

### 6.1 Menjalankan pembuatan grafik

![Modul Data Visualization dengan grafik moderasi](images/ui_visualization.png)

*Gambar 6.1. Modul Data Visualization. Pengaturan berada di sebelah kiri, grafik muncul di area hasil di sebelah kanan. Setiap kali Anda menekan Generate Graph, sebuah tab baru ditambahkan, sehingga grafik sebelumnya tetap tersedia.*

1. Buka **Data Visualization** pada bilah modul (tombol kedua di baris pertama).
2. Pilih **Plot Type** (jenis plot): *Histogram, Scatterplot, Bar Chart, Line Plot* atau *Moderation Chart (Interaction)*.
3. Pilih **X-Axis Variable**, **Y-Axis (Target Variable)** dan, untuk grafik moderasi, **Moderator (Z) Variable**. Variabel yang tidak dibutuhkan oleh suatu grafik (Y untuk histogram atau diagram batang, Moderator untuk semua grafik selain grafik moderasi) diabaikan.
4. Atur **Aesthetics & Design**: *Color Palette* (Standard, Pastel, Seaborn, Monochrome), *Show Gridlines*, dan *Transparency*.
5. Tekan **▶ Generate Graph**. **Graph** akan muncul, dengan **Chart Guide** yang terlipat di bawahnya (penjelasan dalam bahasa sederhana tentang cara membaca grafik tersebut; klik untuk membukanya).

Gunakan **↗ Pop Out Chart** (atau **Open in Window** pada grafik itu sendiri) untuk membuka grafik di jendela terpisah. Jendela grafik memiliki toolbar untuk memperbesar dan menggeser tampilan, serta opsi **Save 300 DPI** untuk gambar jurnal (lihat Bagian 6.6).

### 6.2 Grafik mana untuk keperluan apa?

| Pertanyaan | Grafik | Variabel |
|---|---|---|
| Seperti apa bentuk satu variabel? | Histogram | X = numerik |
| Bagaimana hubungan dua variabel numerik? | Scatterplot | X, Y numerik |
| Berapa banyak kasus di setiap kategori? | Bar Chart | X = kategorikal. Batang menunjukkan **frekuensi**; variabel Y tidak digunakan (untuk rerata kelompok gunakan *Compare Means* atau *Analysis of Variance*, yang menggambar plot raincloud) |
| Perubahan dari waktu ke waktu atau sepanjang variabel yang terurut | Line Plot | X = waktu atau variabel numerik terurut lainnya, Y = numerik. Titik-titik dihubungkan dari kiri ke kanan menurut urutan X |
| Apakah hubungan X→Y bergantung pada variabel ketiga? | Moderation Chart | X, Y numerik; Z = moderator. Garis-garis menunjukkan kemiringan X→Y pada tingkat Z yang rendah, rata-rata, dan tinggi |

### 6.3 Kelima grafik beserta contohnya

Semua contoh menggunakan `experiment_example.csv` (Bab 27).

**Histogram** – *X = `prejudice_post`.* Menunjukkan bagaimana nilai-nilai satu variabel numerik terdistribusi (20 interval berlebar sama; tinggi batang = jumlah kasus). Perhatikan bentuk keseluruhan, kemencengan, celah, dan nilai ekstrem sebelum Anda memilih uji statistik.

![Histogram prejudice_post](images/viz_histogram.png)

*Gambar 6.2. Histogram: prasangka setelah intervensi kurang lebih simetris di sekitar 4.*

**Bar Chart** – *X = `condition`.* Menghitung kasus pada setiap kategori. Gunakan untuk memeriksa ukuran kelompok (seimbang atau tidak) dan distribusi variabel kategorikal.

![Diagram batang condition](images/viz_bar.png)

*Gambar 6.3. Diagram batang: 150 partisipan pada setiap kondisi.*

**Scatterplot** – *X = `prejudice_pre`, Y = `prejudice_post`.* Satu titik per kasus, dengan garis regresi kuadrat terkecil dan pita interval kepercayaan 95%. Gunakan untuk menilai apakah suatu hubungan bersifat linear, apakah pencilan yang mendorongnya, dan apakah sebarannya merata.

![Scatterplot dengan garis regresi](images/viz_scatter.png)

*Gambar 6.4. Scatterplot: prasangka pra-tes yang lebih tinggi berkaitan dengan prasangka pasca-tes yang lebih tinggi.*

**Moderation Chart (Interaction)** – *X = `contact_quality_post`, Y = `prejudice_post`, Moderator = `group_identification_pre`.* Menggambar garis regresi X→Y pada rerata moderator dan pada ±1 SD, masing-masing dengan pita 95%, serta mencetak koefisien interaksi (*b*) dan nilai *p*-nya di kiri bawah. Garis yang melebar atau berpotongan menandakan moderasi. Di sini garis untuk identifikasi tinggi (+1 SD) lebih curam daripada garis untuk identifikasi rendah (−1 SD): *b* = −0.15, *p* = .002.

![Grafik moderasi](images/viz_moderation.png)

*Gambar 6.5. Grafik moderasi dengan kemiringan sederhana (simple slopes) pada −1 SD, rerata, dan +1 SD dari moderator.*

**Line Plot** – *X = `prejudice_pre`, Y = `prejudice_post`.* Menghubungkan observasi dari kiri ke kanan menurut urutan X. Grafik ini dimaksudkan untuk waktu atau variabel terurut lainnya (misalnya *week* atau *wave*). Dengan X kontinu yang tidak terurut, seperti pada contoh ini, garis akan bergerak zig-zag di tempat beberapa kasus memiliki X yang mirip; gunakan diagram pencar (scatterplot) sebagai gantinya.

![Diagram garis](images/viz_line.png)

*Gambar 6.6. Diagram garis. Untuk variabel terurut seperti waktu, garis menunjukkan tren.*

### 6.4 Resep cepat untuk grafik apa pun

1. Muat data Anda (Bab 5) dan pastikan variabel yang Anda butuhkan bersifat numerik (histogram, scatterplot, garis, moderasi) atau kategorikal (diagram batang).
2. Pilih jenis plot, lalu variabelnya. Hanya baris tanpa data yang hilang pada variabel terpilih yang digambar.
3. Tekan **▶ Generate Graph** dan buka **Chart Guide** di bawah grafik jika Anda tidak yakin cara menafsirkan gambarnya.
4. Ubah palet warna atau transparansi dan tekan Generate Graph lagi (sebuah tab baru ditambahkan; tutup tab lama dengan tanda ✕).
5. Simpan gambarnya (Bagian 6.6).

### 6.5 Grafik yang dihasilkan oleh modul lain

Selain modul Data Visualization, dua belas modul analisis menggambar grafik. Grafik tersebut muncul pada halaman yang sama dengan hasil numerik setiap kali Anda menjalankan analisis; tidak diperlukan pengaturan tambahan kecuali disebutkan lain. Setiap bab modul memiliki bagian "Graphs" dengan sebuah contoh.

| Modul (bab) | Grafik | Yang Anda lakukan untuk mendapatkannya |
|---|---|---|
| Correlation (9) | Heatmap | Pilih dua variabel atau lebih lalu jalankan |
| Compare Means (10) | Raincloud | Jalankan perbandingan sampel independen (parametrik atau nonparametrik) |
| Analysis of Variance (11) | Raincloud | ANOVA satu arah antarsubjek, dan ANOVA pengukuran berulang |
| Regression (12) | Obs vs Pred, Residuals, Q-Q Plot, Cook's D (linear); ROC Curve (logistik) | Pilih jenis model lalu jalankan |
| Mediation (13) | Path Diagram, Bootstrap | Jalankan analisis mediasi |
| CATPCA (14) | Biplot | Pilih variabel lalu jalankan |
| Cluster & Profile Analysis (15) | Profile Plot, PCA View | Jalankan analisis profil laten, *k*-means atau klaster hierarkis |
| Forecasting & Growth (16) | Forecast Plot; Growth Plot | Exponential smoothing, atau model kurva pertumbuhan laten |
| EFA (17) | Scree Plot | Jalankan analisis faktor |
| Network Analysis (20) | Network Plot, Centrality Charts, Bridge Analysis | Jalankan analisis jaringan |
| Power Analysis (21) | Power Curve | Tekan tombol hitung |
| Mixed Models (23) | Fitted Lines, Random Intercepts, Residuals, Q-Q Plot | Jalankan model campuran |
| Multiple Imputation (24) | Trace Plot, Observed & Imputed | Jalankan imputasi (variabel numerik dengan nilai hilang) |

Modul tanpa grafik hasil: *Descriptives & Crosstabs, Item Analysis & CVI, CFA, SEM results* dan *Bayesian Analysis* (keluarannya berupa tabel; modul **SEM (Graph & Syntax)** memiliki kanvas gambar interaktif tempat Anda menggambar model dan memperoleh sintaksnya), serta ANOVA/ANCOVA dua arah (hanya tabel).

Semua grafik memiliki kontrol yang sama (Bagian 6.6) dan mengikuti pengaturan terang/gelap (Bagian 25.4).

### 6.6 Memperbesar, menyimpan, dan mengekspor grafik

* **Toolbar di atas grafik:** home, mundur/maju, geser (pan), zoom-ke-persegi-panjang, konfigurasi subplot, editor sumbu, dan *Save* (toolbar matplotlib yang lazim).
* **Open in Window / Pop Out Chart:** memperbesar grafik di jendelanya sendiri.
* **Save 300 DPI:** menyimpan grafik untuk publikasi sebagai **PNG**, **TIFF** (300 dpi, raster) atau **SVG**, **PDF** (vektor, dapat diskalakan). Pilih jenis berkas pada kotak dialog penyimpanan. Gunakan PDF atau SVG jika jurnal menerima grafik vektor, dan TIFF atau PNG jika tidak.
* **Export to Word/HTML** menyertakan grafik modul di samping tabelnya (Bagian 25.1). Gunakan Save 300 DPI jika jurnal meminta setiap gambar sebagai berkas terpisah.
* Mode terang atau gelap hanya mengubah warna di layar; beralihlah ke mode terang sebelum menyimpan gambar untuk naskah.

### 6.7 Pemecahan masalah grafik

| Masalah | Penyebab dan solusi |
|---|---|
| Tidak ada yang muncul setelah Generate Graph | Ada variabel wajib yang belum dipilih (Y untuk scatterplot/garis, Moderator untuk grafik moderasi), atau semua baris memiliki data yang hilang pada variabel terpilih. |
| Histogram atau scatterplot tampak kosong | Variabelnya berupa teks, atau tidak memiliki variasi. Periksa tipe data di **Data Management**. |
| Label saling tumpang tindih | Buka grafik di jendelanya sendiri lalu perbesar, atau pilih lebih sedikit variabel. |
| Grafik tidak ada setelah analisis | Modul tersebut hanya menggambar grafik untuk opsi yang tercantum di Bagian 6.5 (misalnya kurva ROC hanya muncul untuk regresi logistik). |

---

## 7. Statistik Deskriptif & Tabulasi Silang

*Bilah modul: **Descriptives & Crosstabs**.*

### 7.1 Statistik deskriptif dan frekuensi

1. Pada **Variables to Analyze**, pilih satu variabel atau lebih (jangan pilih apa pun untuk menganalisis semuanya).
2. Centang **Generate Descriptives (Mean, SD, etc.)** dan/atau **Generate Frequencies**.
3. Tekan **▶ Run Selected Analysis**.

**Anda mendapatkan:** untuk setiap variabel numerik, *N (valid)*, *Mean* beserta CI 95%-nya, *Median*, *SD*, *SE*, *Min*, *Max*, *Skewness*, *Kurtosis*, dan dua uji normalitas (*Shapiro–Wilk* dan *Kolmogorov–Smirnov dengan koreksi Lilliefors*). Sebuah tabel melaporkan **data yang hilang** per variabel, dan sebuah catatan menyebutkan berapa banyak baris yang hilang akibat penghapusan listwise. Tabel frekuensi mencantumkan jumlah dan persentase untuk setiap kategori.

**Cara membaca uji normalitas.** Pada sampel besar, uji ini menandai penyimpangan yang sepele, sedangkan pada sampel kecil dayanya kurang. Nilailah normalitas berdasarkan **skewness dan kurtosis** (|skew| < 2 dan |kurtosis| < 7 adalah patokan umum untuk normalitas aproksimasi; West, Finch & Curran, 1995) *serta* berdasarkan histogram, bukan dari nilai *p* saja.

### 7.2 Tabulasi silang (Crosstabs)

1. Pilih **Row Variables** dan **Column Variables** (kategorikal).
2. Pilih persentase yang ingin ditampilkan: **Row**, **Column**, **Total**; centang **Chi-Square Test** untuk uji independensi.
3. Tekan **▶ Run Crosstab**.

**Anda mendapatkan:** tabel kontingensi dengan frekuensi dan persentase yang dipilih, serta **Chi-Square Test of Independence** (χ², df, *p*). Catatan akan memberi peringatan jika frekuensi harapan sel kecil (< 5); dalam kasus itu aproksimasi chi-kuadrat tidak andal, sehingga kategori sebaiknya digabungkan atau digunakan uji eksak.

---

## 8. Item Analysis & CVI

*Module bar: **Item Analysis & CVI**.* Dua alat untuk menyusun dan mengevaluasi kuesioner.

### 8.1 Analisis butir klasik (reliabilitas)

**Kapan digunakan:** Anda memiliki skala dengan banyak butir dan ingin mengetahui konsistensi internalnya serta kualitas setiap butir.

1. **Balikkan skor butir yang berbunyi negatif terlebih dahulu** (Bab 5.4). Jika tidak, α akan sangat terunderestimasi.
2. Pada **Select Items to Analyze** (pilih butir yang dianalisis), pilih butir-butir dari **satu skala**.
3. Untuk tes dengan jawaban benar dan salah, isi **Scoring Key** (kunci jawaban): satu jawaban benar untuk semua butir (`1`), atau satu per butir sesuai urutan daftar, dipisahkan koma (`A, C, B, D`). Butir boleh berisi jawaban teks. Setiap jawaban diberi skor 1 (benar) atau 0 (salah) dan semua statistik menggunakan skor ini. Kosongkan kunci untuk skala penilaian.
4. Tekan **▶ Run Item Analysis**.

**Hasil yang diperoleh:** **Cronbach's α** keseluruhan, **McDonald's ω** (diestimasi dari model satu faktor; tidak mengasumsikan muatan yang sama dan sering kali merupakan estimasi yang lebih akurat), dan **reliabilitas belah dua** (split-half; Spearman–Brown); kemudian, untuk setiap butir, *Mean (Difficulty)*, *SD*, *Item-Rest Correlation (Discrimination)*, *Cronbach's α if Deleted* dan *Factor Loading (λ)*. Sebuah kalimat siap pakai dalam format APA merangkum reliabilitas tersebut. Sebuah catatan melaporkan berapa banyak baris yang hilang akibat penghapusan listwise.

**Interpretasi.** α ≥ .70 umumnya dianggap dapat diterima untuk keperluan penelitian (.80 ke atas baik), tetapi α meningkat seiring bertambahnya jumlah butir dan tidak membuktikan unidimensionalitas; periksa dimensionalitas dengan EFA/CFA. Butir dengan korelasi butir-sisa di bawah sekitar .30, atau yang penghapusannya *menaikkan* α secara nyata, merupakan kandidat untuk direvisi.

### 8.2 Content Validity Index (I-CVI) (indeks validitas isi)

**Kapan digunakan:** para pakar telah menilai relevansi setiap butir, dan Anda menginginkan indeks kesepakatan.

**Tata letak data.** Satu **baris per butir** dan satu **kolom per pakar** (seperti pada `cvi_expert_ratings_example.csv`).

1. Pada **Select Expert Rating Columns**, pilih semua kolom pakar.
2. Atur **Rating counts as 'Relevant' if greater than**: untuk skala relevansi 4 poin (1 = tidak relevan … 4 = sangat relevan) masukkan **2.5** agar penilaian 3 dan 4 dihitung sebagai relevan. Untuk pengodean 0/1 masukkan **0.5**.
3. Tekan **▶ Calculate I-CVI**.

**Hasil yang diperoleh:** untuk setiap butir, jumlah pakar yang menilainya relevan dan **I-CVI** (penilaian relevan ÷ jumlah pakar), beserta status, ditambah **S-CVI/Ave** tingkat skala (rerata I-CVI) dan **S-CVI/UA** (proporsi butir yang disepakati oleh semua pakar). Butir mempertahankan nomor barisnya dari dataset. Butir yang tidak dinilai oleh satu pakar pun ditandai sebagai belum dinilai dan tidak disertakan dalam indeks tingkat skala.

**Pedoman (Lynn, 1986; Polit & Beck, 2006):** dengan 3–5 pakar, setiap butir harus mencapai I-CVI = 1.00; dengan 6 pakar atau lebih, I-CVI ≥ .78 dapat diterima. S-CVI/Ave ≥ .90 direkomendasikan untuk skala secara keseluruhan. Butir yang ditandai *Revise/Reject* sebaiknya diubah redaksinya atau dibuang.

---

## 9. Correlation

*Module bar: **Correlation** (korelasi).*

1. Pilih **dua variabel atau lebih**.
2. Pilih **Method**: *Pearson (Parametric)* untuk hubungan linear antarvariabel kontinu yang kira-kira berdistribusi normal; *Spearman (Non-Parametric)* untuk data ordinal, adanya pencilan, atau hubungan monotonik yang tidak linear; *Kendall's tau-b* untuk data ordinal dengan banyak nilai kembar atau sampel kecil (nilainya lebih kecil daripada *r* untuk hubungan yang sama, sehingga pedoman Cohen tidak berlaku).
3. Pilih **Missing Value Handling** (penanganan data yang hilang): *Listwise* (satu sampel yang sama untuk semua korelasi) atau *Pairwise* (menggunakan semua data yang tersedia untuk setiap pasangan; *N* kemudian berbeda antarsel).
4. Pilih **p-value correction** (koreksi nilai *p*) untuk banyaknya uji dalam sebuah matriks: *None (raw p-values)*, *Bonferroni*, atau *Benjamini–Hochberg (FDR)*.
5. Untuk **korelasi parsial**, pilih satu atau beberapa variabel pada **Control for**. Setiap korelasi kemudian menunjukkan hubungan yang tersisa setelah pengaruh variabel kontrol dikeluarkan dari kedua variabel. Tersedia untuk Pearson dan Spearman; derajat bebasnya *n* − 2 − jumlah variabel kontrol (Kim, 2015).
6. Tekan **▶ Run Correlation**.

**Anda mendapatkan satu halaman dengan tiga bagian:** **Correlations** (matriks, dengan nilai *p* di bawah setiap korelasi), **95% CIs** (interval Fisher's *z*, dengan galat baku Bonett dan Wright, 2000, untuk Spearman dan Kendall) dan **Heatmap**.

**Interpretasi.** Pedoman Cohen (1988): |*r*| ≈ .10 kecil, .30 sedang, .50 besar. Korelasi bukan kausalitas, dan pada banyak variabel sebagian hasil yang "signifikan" muncul secara kebetulan, sehingga tersedia opsi koreksi. Selalu periksa diagram pencar (scatterplot) (Bab 6) sebelum memercayai *r*.

**Contoh pelaporan (data eksperimen).** *"Prasangka pra-tes dan kecemasan antarkelompok berkorelasi positif, r(298) = .45, 95% CI [.35, .53], p < .001."*

### 9.1 Grafik: peta panas (heatmap) korelasi

**Cara menjalankan.** Buka **Correlation**, pilih dua variabel numerik atau lebih dalam daftar, pilih **metode korelasi** (Pearson, Spearman, …) lalu jalankan analisis. **Heatmap** muncul di bawah tabel korelasi.

![Peta panas korelasi](images/corr_heatmap.png)

*Gambar 9.1. Peta panas lima variabel dari `experiment_example.csv` (Pearson).*

**Cara membacanya.** Hanya segitiga bawah yang digambar. Setiap sel menampilkan korelasi *r*; biru berarti negatif, merah berarti positif, dan warna yang lebih gelap berarti hubungan yang lebih kuat. Tanda bintang menandai korelasi yang signifikan (*p* < .05, menggunakan nilai *p* terkoreksi jika Anda memilih koreksi). Variabel muncul sesuai urutan kolom dalam dataset Anda. Pada Gambar 9.1, kualitas kontak berkaitan dengan prasangka yang lebih rendah (*r* = −.47), dan variabel yang tidak berhubungan, `age`, hampir putih.


---

## 10. Compare Means (uji-t)

*Module bar: **Compare Means** (membandingkan rerata).*

### 10.1 Memilih uji

Pada **Test Design**, pilih:

* **Independent Samples** — dua kelompok yang *berbeda* (misalnya Contact vs Control). Memerlukan **Dependent Variable** (numerik) dan **Grouping Variable** dengan tepat dua kategori.
* **Paired Samples** — orang yang *sama* diukur dua kali (misalnya pra dan pasca). Pilih kedua pengukuran tersebut.
* **One Sample** — *satu* kelompok dibandingkan dengan nilai tetap, misalnya titik tengah skala atau norma yang telah dipublikasikan. Pilih **Dependent Variable** dan masukkan **Test Value**. Anda memperoleh uji-*t* satu sampel dengan selisih rerata, CI 95%-nya, dan Cohen's *d*, atau uji Wilcoxon signed-rank pada opsi *Non-Parametric*.

Pada **Assumption**, pilih **Parametric (T-Tests)** atau **Non-Parametric (U/W)** (Mann–Whitney *U* untuk kelompok independen, Wilcoxon signed-rank *W* untuk data berpasangan). Opsi **Use Welch's correction if Levene's test is significant** (sampel independen) membuat PsyStat memeriksa asumsi kesamaan varians dengan uji Levene dan beralih ke uji-*t* Welch, yang tidak mengasumsikan varians yang sama, apabila asumsi itu dilanggar; jika tidak, uji-*t* Student klasik yang dilaporkan. Keluaran menyebutkan uji mana yang digunakan. Selain ujinya, Anda mendapatkan **selisih rerata beserta CI 95%-nya** dan **Cohen's *d* dan Hedges' *g* dengan interval kepercayaan 95%** (metode *t* nonsentral; untuk data berpasangan *d*<sub>z</sub>), dan untuk uji nonparametrik **korelasi rank-biserial**. Nilai *p* Mann–Whitney dan Wilcoxon mengikuti `wilcox.test` di R: eksak untuk sampel di bawah 50 tanpa nilai kembar (ties), selain itu menggunakan pendekatan normal dengan koreksi ties dan kontinuitas.

Untuk kelompok independen, selisihnya adalah *kelompok pertama dikurangi kelompok kedua*, dengan kelompok dalam urutan terurut (angka menaik, teks menurut abjad), seperti di R. Dengan demikian tandanya tidak bergantung pada kelompok mana yang muncul lebih dulu dalam berkas.

Tekan **▶ Run Comparison**.

### 10.2 Hasil yang diperoleh

* Tabel **Compare Means**: statistik deskriptif per kelompok (*Mean, Median, SD, SE*, CI 95%, skewness, kurtosis).
* Tabel **T-Test**: *Statistic* uji, *p-value*, dan **Effect Size** (Cohen's *d*; uji Levene untuk kesamaan varians pada kelompok independen).
* Plot **Raincloud**: distribusi, titik-titik individual, dan ringkasan per kelompok.

### 10.3 Interpretasi dan pelaporan

Cohen's *d*: .2 kecil, .5 sedang, .8 besar. **Selalu laporkan ukuran efek, bukan hanya *p*.**

*"Partisipan pada kondisi kontak melaporkan kualitas kontak yang lebih tinggi (M = 5.06, SD = 0.84) dibandingkan kelompok kontrol (M = 3.93, SD = 0.95), t(295) = 10.93, p < .001, d = 1.27."* (Nilai-nilai ini diperoleh dari dataset eksperimen contoh; uji Levene tidak signifikan, sehingga uji-*t* Student yang digunakan.)

Jika asumsi sangat dilanggar (pencilan yang kuat, sampel yang sangat kecil), beralihlah ke opsi **Non-Parametric** atau gunakan uji-t **Bayesian** (Bab 22).

### 10.4 Grafik: plot raincloud

**Cara menjalankan.** Buka **Compare Means**, pilih **Independent samples**, uji parametrik atau nonparametrik, variabel terikat dan variabel pengelompokan, lalu jalankan. Plot **Raincloud** muncul di bawah tabel.

![Plot raincloud](images/compare_raincloud.png)

*Gambar 10.1. `prejudice_post` menurut `condition`.*

**Cara membacanya.** Setiap kelompok memiliki tiga lapisan: **densitas** yang dihaluskan ("awan"), **diagram kotak** (kotak membentang dari kuartil pertama hingga ketiga dengan median di dalamnya; whisker mencapai 1,5 × IQR) dan **pengamatan mentah** ("hujan"), satu titik per partisipan. Bandingkan posisi kotak untuk melihat perbedaan pusat, dan lebar awan untuk melihat perbedaan sebaran atau bentuk. Plot ini menampilkan data; statistik ujinya ada di tab hasil.


---

## 11. Analysis of Variance

*Module bar: **Analysis of Variance** (analisis varians).* Bandingkan rerata pada **tiga kelompok atau lebih** (atau pada beberapa faktor), dengan opsi penyesuaian untuk kovariat, dan analisis **pengukuran berulang**.

### 11.1 Rancangan antarsubjek (ANOVA, ANCOVA, MANOVA)

1. **Dependent Variables:** pilih **satu** variabel numerik untuk ANOVA/ANCOVA, atau **dua atau lebih** untuk MANOVA.
2. **Fixed Factors (Categorical):** pilih satu atau lebih variabel pengelompokan.
3. **Covariates (Optional Metric):** tambahkan variabel kontrol numerik untuk ANCOVA.
4. Opsi: **Full Factorial (include interaction effects)**; **Also run Kruskal–Wallis** (alternatif nonparametrik satu arah); **Include Descriptive Statistics**.
5. Tekan **▶ Run Analysis of Variance**.

**Hasil yang diperoleh:**

* tabel **ANOVA** dengan ukuran efek (η², η² parsial), dan pemeriksaan asumsi seperti **uji Levene**;
* **uji Levene** (berpusat median, yaitu Brown–Forsythe) pada semua sel rancangan dan, untuk rancangan satu arah, **ANOVA Welch** (robust terhadap varians yang tidak sama; R: `oneway.test`);
* **perbandingan berpasangan** (post-hoc) dengan koreksi untuk pengujian berganda: Tukey, Games–Howell bila varians tidak sama (rancangan satu arah), Bonferroni; dan **uji Dunn** (Dunn, 1964) setelah Kruskal–Wallis dengan tiga kelompok atau lebih. Uji Dunn membandingkan rerata peringkat dan melaporkan nilai *p* mentah serta nilai *p* terkoreksi Holm; gunakan yang terkoreksi. Dengan kovariat (ANCOVA) atau beberapa faktor, perbandingannya **berbasis model**: perbandingan ini membandingkan *rerata yang disesuaikan (estimated marginal means)* dengan suku galat model dan penyesuaian Tukey, persis seperti yang dilakukan `emmeans` di R;
* untuk ANCOVA, **rerata kelompok yang disesuaikan** dan pemeriksaan asumsi **homogenitas kemiringan regresi**;
* untuk beberapa variabel terikat, tabel **MANOVA** (Wilks' λ, Pillai's trace) dengan Box's M untuk homogenitas kovarians;
* plot **Raincloud** per kelompok dan bagian **Syntax** (terlipat) dengan kode **R** (`ez`) dan **Python** (`pingouin`) yang dapat direproduksi.

**Interpretasi.** η² sekitar .01 kecil, .06 sedang, dan .14 besar (Cohen, 1988). *F* omnibus yang signifikan hanya menyatakan bahwa *sebagian* rerata berbeda; gunakan tabel perbandingan berpasangan untuk melihat yang mana. Jika **interaksi** signifikan, interpretasikan efek sederhana (simple effects), bukan hanya efek utama.

### 11.2 Pengukuran berulang (dalam subjek)

Gunakan ini bila **partisipan yang sama** diukur **tiga kali atau lebih**.

1. Pada **Repeated Measures (select 3+, in time order)**, pilih kolom-kolom pengukuran **secara berurutan menurut waktu** (misalnya `prejudice_pre`, `prejudice_post`, `prejudice_followup`).
2. Pilih ujinya: **Repeated-Measures ANOVA (Parametric)**, **Friedman Test (Non-Parametric)**, atau **Both**.
3. Tekan **▶ Run Repeated Measures Test**.

**Hasil yang diperoleh:** uji *F* dalam subjek dengan **uji sfrisitas Mauchly** dan koreksi **Greenhouse–Geisser** (disertai rekomendasi kapan koreksi Huynh–Feldt yang kurang konservatif sesuai digunakan), statistik deskriptif per titik waktu, dan **perbandingan berpasangan terkoreksi Bonferroni** antartitik waktu. Uji **Friedman** disertai tindak lanjut berpasangan berbasis Wilcoxon. Untuk dua titik waktu, gunakan uji-*t* **Paired Samples** di Compare Means.

> **Keterbatasan.** Uji pengukuran berulang menganalisis satu kelompok partisipan. Untuk menganalisis *rancangan campuran* (faktor antarsubjek × waktu), gunakan **Mixed Models** (Bab 23), yang juga mempertahankan partisipan yang melewatkan satu waktu pengukuran.

### 11.3 Grafik: plot raincloud untuk ANOVA

**Antarsubjek (satu arah).** Jalankan ANOVA seperti pada Bagian 11.1 dengan satu variabel terikat dan satu faktor; plot **Raincloud** menampilkan distribusi variabel terikat pada setiap kelompok (lihat Gambar 10.1 untuk cara membacanya). ANOVA dua arah dan ANCOVA hanya menghasilkan tabel.

**Pengukuran berulang.** Buka bagian pengukuran berulang, pilih waktu-waktu pengukuran (misalnya `prejudice_pre`, `prejudice_post`, `prejudice_followup`) dan jalankan. Plot **Raincloud** menampilkan satu awan per waktu pengukuran, hanya dengan partisipan yang datanya lengkap.

![Plot raincloud pengukuran berulang](images/rm_raincloud.png)

*Gambar 11.1. Prasangka pada tiga titik waktu: median turun setelah intervensi dan naik kembali pada tindak lanjut.*


---

## 12. Regresi

*Bilah modul: **Regression**.* Memprediksi suatu hasil (outcome) dari satu atau lebih prediktor.

### 12.1 Pengaturan

1. Pilih **Regression Model Type** (jenis model regresi):

   | Model | Hasil (Y) |
   |---|---|
   | **Linear Regression (OLS – Hierarchical & Moderation)** | numerik |
   | **Logistic Regression (Binary Y)** | dua kategori (0/1) |
   | **Multinomial Logistic Regression** | nominal, 3+ kategori |
   | **Ordinal Logistic Regression** | berurutan (ordinal), 3+ kategori |
   | **Polynomial Regression (Quadratic)** | numerik; hubungan melengkung |
   | **Ridge (L2)** / **Lasso (L1) Regression** | numerik; prediktor banyak atau saling berkorelasi (terpenalti). Penalti λ dipilih melalui **10-fold cross-validation** (λ<sub>min</sub> dan λ<sub>1se</sub> yang lebih konservatif keduanya dilaporkan); koefisien sesuai dengan `glmnet` di R pada λ yang sama |

2. Pilih **Dependent Variable (Y)** (variabel terikat).
3. Masukkan prediktor ke dalam blok. Untuk model **non-OLS**, gunakan **Block 1** untuk semua prediktor. Untuk **OLS hierarkis**, masukkan variabel kontrol pada **Block 1**, prediktor utama pada **Block 2**, serta prediktor tambahan atau **suku interaksi** pada **Block 3**; keluaran menunjukkan bagaimana *R*² berubah pada setiap langkah. (Buat suku hasil kali dengan **Multiply & Create** di Data Management; **pusatkan** kedua variabel terlebih dahulu dengan **Z-Score** untuk mengurangi multikolinearitas.)
4. Jika diinginkan, centang **Remove Outliers Before Running (Cook's distance)** (hapus pencilan sebelum menjalankan analisis) dan pilih batas potongnya: *4/N (recommended — sensitive)*, *1.0 (SPSS default — lenient)* atau *0.5 (moderate)*.
5. Tekan **▶ Run Regression**.

### 12.2 Hasil yang Diperoleh

| Bagian | Isi |
|---|---|
| **Assumptions** | Normalitas residual (Shapiro–Wilk), heteroskedastisitas (Breusch–Pagan), independensi (Durbin–Watson), **multikolinearitas (VIF dan toleransi)**, serta kasus berpengaruh yang ditandai |
| **Results** | Statistik deskriptif, ringkasan model (*R*², *R*² yang disesuaikan, *F*), koefisien (*B*, *SE*, β, *t*, *p*, CI); untuk model logistik: rasio odds, tabel klasifikasi, pseudo-*R*² McFadden/Nagelkerke, dan uji Hosmer–Lemeshow; model ordinal menambahkan parameter ambang (cut-point); Ridge/Lasso menampilkan koefisien terpenalti untuk prediktor yang distandardisasi; **Reproducible Syntax** (R dan Python) di bagian akhir |
| **Obs vs Pred, Residuals, Q-Q Plot, Cook's D** | Grafik diagnostik |
| **ROC Curve** | (Model logistik) kurva ROC dan AUC |

### 12.3 Interpretasi

* *B* adalah perubahan pada Y untuk setiap perubahan satu unit pada prediktor, dengan prediktor lain dipertahankan konstan; β adalah versi terstandardisasinya, yang dapat dibandingkan antarprediktor.
* **VIF** di atas 5 (terlebih di atas 10) menandakan kolinearitas yang bermasalah.
* Jika plot Q-Q atau uji Breusch–Pagan menunjukkan pelanggaran asumsi yang serius, pertimbangkan transformasi, pendekatan yang robust, atau model yang berbeda.
* Laporkan *R*², koefisien beserta interval kepercayaan, dan ukuran sampel. Contoh: *"Prasangka pra-tes, kualitas kontak, dan kecemasan bersama-sama menjelaskan 56% varians prasangka pasca-tes, R² = .56."* (data eksperimen, lihat Bab 27).

### 12.4 Grafik: diagnostik regresi dan kurva ROC

![Modul Regression dengan satu halaman hasil](images/ui_regression.png)

*Gambar 12.1. Modul Regression: satu kali analisis menghasilkan satu halaman. Tombol di bagian atas melompat ke tabel, pemeriksaan asumsi, dan setiap plot diagnostik.*

**Cara menjalankan (regresi linear).** Buka **Regression**, pilih *Linear Regression (OLS)*, variabel terikat, dan prediktor (Block 1, dan jika perlu Block 2), lalu jalankan. Empat grafik muncul setelah tabel: **Obs vs Pred**, **Residuals**, **Q-Q Plot** dan **Cook's D**. Bagian *Assumptions* menjelaskan pemeriksaan asumsi dengan kata-kata.

| Plot | Yang ditampilkan | Yang ingin Anda lihat |
|---|---|---|
| Obs vs Pred | Nilai amatan terstandardisasi terhadap nilai prediksi, dengan garis terpasang | Titik-titik dekat dengan garis, tanpa lengkungan |
| Residuals vs Fitted | Residual terhadap nilai terpasang dengan garis penghalus (smoother) | Awan titik tanpa bentuk di sekitar 0; pola corong berarti varians tidak sama, pola lengkung berarti nonlinearitas |
| Q-Q Plot | Kuantil residual terhadap kuantil normal | Titik-titik dekat garis putus-putus; penyimpangan kuat di ujung (ekor) berarti residual tidak normal |
| Cook's D | Pengaruh setiap kasus; batang merah melebihi 4/*N* | Tidak ada batang yang sangat tinggi dan terpisah. Periksa kasus berwarna merah dalam data Anda sebelum memutuskan tindakan |

![Nilai amatan versus nilai prediksi](images/reg_obs_pred.png)

*Gambar 12.2. Nilai amatan vs nilai prediksi.*

![Residual versus nilai terpasang](images/reg_residuals.png)

*Gambar 12.3. Residual vs nilai terpasang.*

![Plot Q-Q normal](images/reg_qq.png)

*Gambar 12.4. Plot Q-Q normal dari residual.*

![Jarak Cook](images/reg_cooks.png)

*Gambar 12.5. Jarak Cook untuk setiap observasi.*

**Regresi logistik: kurva ROC.** Pilih *Logistic Regression*, variabel terikat dengan dua nilai, dan prediktor, lalu jalankan. Bagian **ROC Curve** menampilkan kurva sensitivitas terhadap 1 − spesifisitas beserta **AUC**. Diagonal putus-putus menunjukkan tingkat peluang (AUC = .50); semakin dekat kurva ke sudut kiri atas, semakin baik model membedakan kedua kelompok.

![Kurva ROC](images/reg_roc.png)

*Gambar 12.6. Kurva ROC model logistik yang memprediksi prasangka di atas median (AUC = .83).*


---

## 13. Analisis Mediasi

*Bilah modul: **Mediation Analysis**.* Menguji apakah efek X terhadap Y berlangsung **melalui** sebuah mediator M (efek tidak langsung *a × b*).

### 13.1 Pengaturan

1. **Independent Variable(s) — X:** pilih satu atau lebih (masing-masing dianalisis bergantian). Gunakan variabel numerik; kodekan variabel dua kelompok sebagai 0/1 (misalnya `condition_code`).
2. **Mediator (M)** dan **Dependent Variable (Y):** pilih dari daftar pilihan.
3. **Covariates** (kovariat; opsional) dimasukkan ke dalam semua persamaan.
4. Atur **Bootstrap Resamples** (disarankan 5.000 atau lebih untuk publikasi) dan **Confidence Level** (95%, 90% atau 99%).
5. Tekan **▶ Run Mediation Analysis**.

### 13.2 Hasil yang Diperoleh

* **Koefisien jalur**: *a* (X→M), *b* (M→Y dengan X dikendalikan), *c′* (efek langsung) dan *c* (efek total), masing-masing dengan *SE*, *t*, *p*.
* **Varians yang dijelaskan (R²)** untuk setiap persamaan regresi (persamaan M, persamaan Y lengkap, dan persamaan efek total), beserta *R*² yang disesuaikan, uji *F*, dan **ΔR²** yang menunjukkan apa yang ditambahkan mediator pada model hasil.
* **Efek tidak langsung *a × b*** dengan **interval kepercayaan bootstrap persentil** (Preacher & Hayes, 2008) dan **uji Sobel** sebagai pembanding.
* **Path Diagram** dan histogram **Bootstrap** dari *a × b*, berdampingan.
* Satu kalimat **tulisan gaya APA** dan sintaks yang dapat direproduksi.

### 13.3 Interpretasi

Efek tidak langsung **signifikan apabila CI bootstrap-nya tidak mencakup nol**. Jika efek tidak langsung signifikan dan efek langsung *c′* tidak signifikan, polanya konsisten dengan mediasi **penuh**; jika keduanya signifikan, mediasi **parsial**. Ingatlah bahwa mediasi merupakan klaim *kausal*: klaim ini hanya sekuat desain penelitian Anda (penugasan acak untuk X, urutan waktu M dan Y, tidak ada perancu yang terlewat). Metode **Bootstrap** lebih disarankan daripada uji Sobel karena distribusi *a × b* tidak normal.

### 13.4 Grafik: diagram jalur dan distribusi bootstrap

**Cara menjalankan.** Buka **Mediation Analysis**, pilih prediktor (X), mediator (M) dan hasil (Y), atur jumlah resampel bootstrap, lalu jalankan. Dua grafik muncul di bawah tabel: **Path Diagram** dan **Bootstrap**.

![Diagram jalur mediasi](images/med_path.png)

*Gambar 13.1. Diagram jalur: a = efek X terhadap M, b = efek M terhadap Y, c′ = efek langsung. Judul grafik menyebutkan efek tidak langsung a × b.*

![Distribusi bootstrap efek tidak langsung](images/med_bootstrap.png)

*Gambar 13.2. Distribusi bootstrap efek tidak langsung.*

**Cara membacanya.** Pada diagram jalur, tanda bintang menandai jalur yang signifikan (*** *p* < .001). Pada histogram bootstrap, garis hijau adalah estimasi titik *a × b* dan garis merah putus-putus adalah batas interval kepercayaan bootstrap 95%. Jika interval tidak mencakup 0 (garis titik-titik), efek tidak langsung signifikan. Gunakan sekurang-kurangnya 2.000 resampel untuk naskah publikasi.


---

## 14. PCA Kategorikal (CATPCA)

*Bilah modul: **Categorical PCA (CATPCA)**.* Metode komponen utama yang dapat menangani **data campuran** (variabel numerik, ordinal dan nominal) melalui **penskalaan optimal** (alternating least squares, seperti pada PRINCALS / SPSS CATPCA): setiap variabel digantikan oleh skor kategori optimal sehingga komponen menjelaskan varians sebanyak mungkin. Variabel numerik mempertahankan nilainya (yang distandardisasi), variabel **ordinal** memperoleh skor yang tidak menurun menurut urutan kategori (regresi monoton), dan variabel **nominal** memperoleh skor bebas. PsyStat menetapkan tingkat pengukuran secara otomatis: kolom teks dan kategori bersifat nominal, bilangan bulat dengan paling banyak 10 nilai berbeda bersifat ordinal, selebihnya numerik. Jika hanya ada variabel numerik, hasilnya adalah PCA biasa dari matriks korelasi.

1. **Select Variables to Reduce (Mixed Data allowed).**
2. Atur **Number of Components to Extract**.
3. Pilih **Missing Value Handling**: *Drop missing rows (Listwise)* atau *Impute missing as separate category*.
4. Tekan **▶ Run CATPCA**.

**Hasil yang diperoleh:** tabel **tingkat penskalaan variabel**, **Model Summary** (eigenvalue = varians yang diperhitungkan, % varians, dan α Cronbach per dimensi, α = m(λ − 1) / ((m − 1)λ), yang bernilai negatif jika λ < 1), **muatan** komponen, **kuantifikasi kategori** dan **Biplot**.

Gunakan CATPCA untuk eksplorasi dan reduksi data. Jika tujuan Anda adalah mengidentifikasi konstruk laten, gunakan EFA/CFA (Bab 17–18).

### 14.1 Grafik: biplot

**Cara menjalankan.** Buka **Categorical PCA (CATPCA)**, pilih variabel, tentukan jumlah dimensi, lalu jalankan. **Biplot** menampilkan dua dimensi pertama.

![Biplot CATPCA](images/catpca_biplot.png)

*Gambar 14.1. Biplot dari 15 butir `survey_example.csv`.*

**Cara membacanya.** Anak panah adalah variabel (muatannya), titik abu-abu adalah partisipan (skor objek yang diskalakan). Variabel yang anak panahnya mengarah ke arah yang sama berhubungan positif, anak panah yang saling tegak lurus tidak berhubungan, dan anak panah yang panjang berarti variabel tersebut terwakili dengan baik oleh kedua dimensi ini. Label sumbu menunjukkan varians yang dijelaskan oleh masing-masing dimensi. Butir-butir dari setiap skala kuesioner membentuk seberkas anak panah.


---

## 15. Analisis Klaster & Profil (LCA)

*Bilah modul: **Cluster & Profile Analysis (LCA)**.* Menemukan **subkelompok orang** yang memiliki profil respons serupa.

1. Pilih **Variables (Indicators)** (indikator; numerik).
2. Pilih **Extraction Method**: **Latent Profile Analysis (Gaussian Mixture)**, **K-Means Clustering** atau **Hierarchical Clustering**.
3. Atur **Number of Classes/Clusters (k)**.
4. Untuk analisis profil laten, pilih **Covariance structure** (nama mengikuti `mclust` di R): **EII**/**VII** (sferis), **EEI**/**VVI** (diagonal: indikator tidak berkorelasi dalam satu kelas) atau **EEE**/**VVV** (penuh: korelasi dalam kelas diperbolehkan); *E* = sama untuk semua kelas, *V* = bebas pada setiap kelas. Pilihan bawaan **EEI** (varians sama, tanpa korelasi dalam kelas) adalah bawaan tidyLPA dan pilihan yang paling stabil. Centang **Also compare all six covariance structures** untuk melihat BIC bagi setiap struktur dan beberapa nilai *k*.
5. Tekan **▶ Run Latent Profile / Cluster Analysis**.

**Hasil yang diperoleh:** ukuran kelas, **profil kelas** (rerata dan SD pada skala asli), **Profile Plot**, tampilan PCA dari solusi tersebut, ANOVA satu arah untuk setiap indikator yang menunjukkan variabel mana yang memisahkan kelas, dan, untuk analisis profil laten, **probabilitas posterior rata-rata** keanggotaan serta **perbandingan kecocokan model di berbagai nilai *k*** (log-likelihood, AIC, BIC, aBIC, entropi, ukuran kelas terkecil, dan seberapa sering solusi terbaik berhasil direproduksi).

**Mengapa suatu solusi dapat ditolak.** Likelihood dari campuran dengan matriks kovarians bebas tidak terbatas: sebuah "kelas" yang terdiri atas beberapa kasus dapat runtuh ke sebuah bidang dan terpasang dengan sempurna. Karena itu, PsyStat memasang setiap model dari banyak titik awal dengan toleransi yang ketat, **membuang solusi singular dan kelas dengan kurang dari *p* + 1 kasus**, serta melaporkan pada berapa titik awal solusi terbaik ditemukan (jumlah yang rendah berarti solusi tidak stabil; Hipp & Bauer, 2006). Struktur tanpa batasan (VVV) sering memisahkan satu kelas kecil berisi pencilan: bandingkan BIC antarstruktur sebelum memilihnya. Tabel kecocokan model dan tabel struktur sengaja menggunakan konvensi BIC yang berbeda: tabel *k* berlaku semakin rendah semakin baik, sedangkan tabel struktur menggunakan skala `mclust` (semakin besar semakin baik) sehingga dapat dibandingkan dengan keluaran R.

**Memilih *k*.** Jalankan analisis untuk beberapa nilai *k* dan bandingkan BIC (semakin rendah semakin baik), entropi (semakin mendekati 1 berarti pemisahan semakin bersih; ≥ .80 umumnya diinginkan), ukuran kelas terkecil (kelas yang sangat kecil jarang bermakna) dan, yang terpenting, **keterinterpretasian** profilnya. Standardisasikan indikator yang berskala sangat berbeda sebelum pengklasteran (Data Management → **Z-Score**).

### 15.1 Grafik: plot profil dan tampilan PCA

**Cara menjalankan.** Buka **Cluster & Profile Analysis (LCA)**, pilih variabel indikator, pilih metode (*Latent Profile Analysis*, *K-Means* atau *Hierarchical*) dan jumlah kelas *k*, lalu jalankan. Dua grafik muncul di bawah tabel: **Profile Plot** dan **PCA View**.

![Plot profil](images/lpa_profile.png)

*Gambar 15.1. Plot profil untuk k = 3 (`experiment_example.csv`, empat variabel pasca-tes).*

![Tampilan PCA](images/lpa_pca.png)

*Gambar 15.2. Tampilan PCA dari solusi yang sama.*

**Cara membacanya.** Plot profil menunjukkan rerata terstandardisasi setiap indikator pada masing-masing kelas (nol = rerata sampel) dengan ukuran kelas pada legenda; kelas yang berbeda dalam *level* atau *bentuk* berbeda secara substantif. Kelas yang sangat kecil (di sini 6%) perlu ditafsirkan dengan hati-hati. Tampilan PCA adalah gambaran dua dimensi dari kasus-kasus yang diwarnai menurut kelas, dan hanya merupakan panduan kasar: warna yang saling tumpang tindih berarti kelas-kelas tidak terpisah dengan baik, sesuai dengan entropi yang rendah pada tabel kecocokan model.


---

## 16. Prakiraan (Deret Waktu) & Kurva Pertumbuhan Laten

*Bilah modul: **Forecasting (Time Series)**.* Opsi **Select Model** (memilih model) beralih di antara dua perangkat analisis.

### 16.1 Pemulusan eksponensial (satu deret)

Gunakan fitur ini untuk memproyeksikan deret yang diukur secara berkala dari waktu ke waktu (misalnya kunjungan klinik per bulan).

1. Pilih **Exponential Smoothing (Single Series)**.
2. Pilih **Time/Date Variable** (variabel waktu/tanggal) dan **Target Variable** (variabel target).
3. Atur **Periods to Forecast** (jumlah periode yang diprakirakan).
4. Tekan **▶ Run Model**.

**Hasil yang Anda peroleh:** **Forecast Stats** (parameter pemulusan α dan β, level dan tren awal, log-likelihood beserta AIC / AICc / BIC, ukuran akurasi RMSE, MAE, MAPE, dan MASE, serta uji Ljung–Box terhadap residual), **tabel prakiraan dengan interval prediksi 95%**, dan **Forecast Plot** yang menampilkan deret teramati, nilai terprediksi (fitted), dan prakiraan beserta pita ketidakpastiannya. Model yang digunakan adalah **pemulusan eksponensial tren linear Holt**, yang diestimasi sebagai model ruang-keadaan (state-space) ETS(A,A,N) dengan metode maximum likelihood (model yang sama dengan `forecast::ets(y, "AAN")` di R; pencarian (α, β) bersifat global di dalam wilayah admisibel ets, sehingga PsyStat tidak berhenti pada optimum lokal yang dapat dicapai oleh pengoptimal generik). Uji Ljung–Box yang signifikan berarti masih terdapat autokorelasi dan model perlu direvisi; MASE < 1 berarti model mengungguli prakiraan naif satu langkah ke depan. Model ini menangkap level dan tren tetapi **tidak menangkap siklus musiman**, sehingga untuk data yang sangat musiman (seperti deret bulanan dengan puncak tahunan), prakiraan hanya mengikuti tren. Gunakan perangkat lain jika musiman penting bagi Anda. Ketidakpastian prakiraan membesar seiring bertambahnya horizon; perlakukan prakiraan jangka panjang dengan hati-hati, dan ingatlah bahwa prakiraan statistik mengasumsikan proses berlanjut seperti di masa lalu.

### 16.2 Latent Growth Curve Modeling (LGCM)

Gunakan fitur ini untuk memodelkan **perubahan individual** pada **tiga gelombang atau lebih** dari ukuran yang sama.

1. Pilih **Latent Growth Curve Modeling (LGCM)**.
2. Pada **Select Repeated Measures (T1, T2, T3… in order)** pilih variabel-variabel gelombang sesuai urutan waktu.
3. Tekan **▶ Run Model**.

**Hasil yang Anda peroleh:** **latent intercept** (intersep laten; level awal rerata) dan **latent slope** (slope laten; laju perubahan rerata) yang diestimasi beserta varians keduanya (apakah orang berbeda dalam titik awal atau dalam perubahan?) dan kovariansnya, serta **Growth Plot** dengan lintasan rerata dan lintasan individual. **Global fit indices** (χ², χ² terskala, CFI robust, TLI, RMSEA, SRMR, log-likelihood, AIC, BIC) dilaporkan: model diestimasi seperti `lavaan::growth(model, estimator = "MLR", missing = "fiml")`, sehingga setiap observasi dengan sedikitnya satu gelombang ikut berkontribusi. Model pertumbuhan membutuhkan ukuran sampel yang memadai dan gelombang dengan jarak yang sama; dengan hanya tiga gelombang, model pertumbuhan linear adalah pilihan yang realistis.

### 16.3 Grafik: plot prakiraan dan plot pertumbuhan

**Pemulusan eksponensial.** Pada **Forecasting (Time Series)** pilih *Exponential smoothing*, pilih deretnya, tentukan jumlah periode yang diprakirakan, lalu jalankan. **Forecast Plot** menampilkan deret historis (hitam), prakiraan (merah putus-putus), dan interval prediksi 95% yang diarsir, yang melebar seiring horizon prakiraan.

![Plot prakiraan](images/forecast.png)

*Gambar 16.1. Prakiraan dua belas periode untuk `counselling_visits` (`timeseries_example.csv`).*

**Kurva pertumbuhan laten.** Pilih *Latent Growth Curve*, pilih pengukuran berulang sesuai urutan waktu, lalu jalankan. **Growth Plot** membandingkan rerata teramati pada setiap gelombang dengan lintasan yang diimplikasikan model (garis lurus). Selisih yang besar di antara keduanya berarti model linear tidak menggambarkan data dengan baik (lihat indeks kecocokan model).

![Plot pertumbuhan](images/lgcm.png)

*Gambar 16.2. Rerata teramati dan lintasan pertumbuhan linear yang diimplikasikan untuk tiga gelombang prasangka.*


---

## 17. Analisis Faktor Eksploratori (EFA)

*Bilah modul: **Exploratory (EFA)**.* Temukan berapa faktor yang mendasari sekumpulan butir dan butir mana yang termasuk pada faktor yang mana.

### 17.1 Sebelum Anda mulai

* Gunakan butir pada skala yang mendekati interval (butir Likert dengan 5 titik atau lebih umumnya diperlakukan demikian). **Reverse-score** (balik skor) butir yang bernada negatif terlebih dahulu (Bab 5.4).
* Anda memerlukan sampel yang memadai: sekitar 5–10 partisipan per butir sebagai minimum dan idealnya 200 atau lebih.

### 17.2 Menjalankan EFA

1. **Select Items for EFA** (pilih butir untuk EFA; hanya butir, bukan ID atau data demografis).
2. **Number of Factors** (jumlah faktor) – masukkan 0 agar PsyStat memakai kriteria Kaiser (nilai eigen > 1), atau masukkan jumlah yang Anda inginkan setelah memeriksa plot scree dan analisis paralel.
3. **Extraction method** (metode ekstraksi)**:** *minres* (minimum residual; bawaan `psych::fa`), *ml* (maximum likelihood), *pa* (principal axis factoring), *uls*, *wls*, *gls*, atau *principal* (komponen utama). Untuk analisis faktor yang sesungguhnya, pilih **minres**, **pa**, atau **ml**; PCA adalah metode reduksi data, bukan model faktor. Perlu diingat bahwa *minres* dan *pa* adalah estimator yang berbeda dan menghasilkan muatan yang sedikit berbeda.
4. **Rotation** (rotasi)**:** *promax*, *oblimin*, *quartimin*, *geominQ*, *bentlerQ* (semuanya membolehkan faktor saling berkorelasi dan biasanya menjadi pilihan yang masuk akal dalam psikologi), *varimax*, *quartimax*, *equamax* (memaksa faktor tidak berkorelasi), atau *none*. Ekstraksi, rotasi, urutan faktor, dan tanda mengikuti `psych::fa` di R (promax dengan normalisasi Kaiser, kriteria GPArotation), dan hasilnya sesuai dengan `fa(data, nfactors, fm, rotate, use = "complete.obs")`.
5. **Suppress Loadings <** (sembunyikan muatan di bawah nilai tertentu) menyembunyikan muatan yang kecil (misalnya 0,30) agar pola muatan mudah dibaca.
6. Tekan **▶ Run EFA**.

### 17.3 Hasil yang Anda peroleh

* **Assumptions** dan **Scree Plot**: ukuran kecukupan sampling **KMO** dan **uji sferisitas Bartlett** (memeriksa apakah korelasi antarbutir cukup besar untuk difaktorkan), **plot scree**, dan **analisis paralel**.
* **Factor Loadings**: *Total Variance Explained*, **muatan faktor dan komunalitas**, **konsistensi internal** (α Cronbach dan ω McDonald) per faktor, serta **matriks korelasi faktor** (untuk rotasi oblik).
* **Syntax** (terlipat): kode R (`psych`, `GPArotation`) yang dapat direproduksi.

### 17.4 Menginterpretasi

* **KMO** ≥ .60 dapat diterima (≥ .80 baik); uji Bartlett seharusnya signifikan.
* Tentukan jumlah faktor dengan **beberapa** kriteria sekaligus (scree, analisis paralel, kemudahan interpretasi), bukan hanya aturan Kaiser, yang cenderung mengekstraksi terlalu banyak faktor.
* Muatan ≥ .40 umumnya bermakna. Butir yang bermuatan lemah di semua faktor, atau bermuatan substansial pada dua faktor (**cross-loading**), merupakan kandidat untuk dihapus. Jalankan ulang analisis setelah menghapus sebuah butir.
* Hasil eksploratori sebaiknya **dikonfirmasi pada sampel baru** dengan CFA (Bab 18); jangan menjalankan EFA dan CFA pada data yang sama lalu menyebut CFA tersebut sebagai konfirmasi.

### 17.5 Grafik: plot scree dengan analisis paralel

**Cara menjalankan.** Buka **Exploratory (EFA)**, pilih butir, tentukan jumlah faktor, metode ekstraksi, dan rotasi, lalu jalankan. Bagian **Scree Plot** memuat plotnya.

![Plot scree dengan analisis paralel](images/efa_scree.png)

*Gambar 17.1. Plot scree dari 15 butir survei; empat faktor dipertahankan.*

**Cara membacanya.** Garis gelap adalah nilai eigen teramati; garis abu-abu dengan kotak adalah rerata nilai eigen dari data acak berukuran sama (analisis paralel); garis merah putus-putus adalah kriteria Kaiser (nilai eigen = 1). **Pertahankan faktor yang nilai eigen teramatinya berada di atas garis analisis paralel**; di sini empat faktor. Area yang diarsir menandai faktor yang dipertahankan.


---

## 18. Analisis Faktor Konfirmatori (CFA)

*Bilah modul: **Confirmatory (CFA)**.* Uji model pengukuran yang Anda tentukan sebelumnya.

### 18.1 Menulis model

Gunakan **sintaks gaya lavaan** pada kotak model. `=~` berarti "diukur oleh":

```
Anxiety    =~ item1 + item2 + item3
Depression =~ item4 + item5 + item6
```

Setiap faktor laten membutuhkan sedikitnya tiga indikator agar solusinya unik (dua indikator dapat berfungsi jika faktor-faktornya berkorelasi dan ada kendala lain). Galat yang berkorelasi (gunakan seperlunya dan hanya dengan alasan teoretis) ditulis `item1 ~~ item2`. Faktor laten secara bawaan dibolehkan berkorelasi. Indikator pertama setiap faktor ditetapkan bernilai 1 untuk memberi skala pada faktor.

### 18.2 Opsi

| Option | Choices | Notes |
|---|---|---|
| **Estimator** | **ML** – Maximum Likelihood (SE teori normal) · **MLR** – ML dengan SE robust (sandwich) dan χ² terskala · **WLSMV** – untuk butir ordinal | Gunakan **WLSMV** untuk butir Likert dengan paling banyak lima pilihan jawaban dan untuk butir ya/tidak (Bagian 18.5). Gunakan **MLR** ketika data jelas menyimpang dari normalitas multivariat (butir yang miring atau berekor berat). Estimasi titiknya sama dengan ML; galat bakunya adalah estimasi sandwich Huber–White (informasi teramati) dan statistik ujinya adalah **χ² terskala Yuan–Bentler** ("varian Mplus" yang digunakan lavaan), dengan CFI, TLI, dan RMSEA terskala serta **robust** (Brosseau-Liard & Savalei, 2014). MLR dapat dikombinasikan dengan FIML. |
| **Data metric** | **Standardised** – data berskor-z (tak terstandar = Std.all) · **Raw data** – estimasi dalam skala asli instrumen | Pilih *Raw* jika Anda menginginkan muatan tak terstandar dalam satuan butir Anda (muatan pertama setiap faktor ditetapkan 1). Std.lv dan Std.all selalu dilaporkan, dihitung dari matriks kovarians implikasi model. Statistik kecocokan model sama pada kedua metrik. |
| **Missing data method** | **Listwise deletion** (bawaan) · **FIML** (memakai semua baris yang memiliki sedikitnya satu nilai teramati) | Keduanya menghasilkan kumpulan indeks kecocokan yang lengkap. FIML mengestimasi struktur rerata (intersep dihitung sebagai parameter, sehingga AIC/BIC dan jumlah parameter lebih besar) dan, bersama MLR, memakai indeks kecocokan robust terkoreksi-FIML dari Zhang & Savalei (2023). Setara dengan `lavaan::cfa(..., missing = "fiml")`; penghapusan listwise adalah bawaan lavaan. |
| **Grouping variable (optional)** | tidak ada, atau variabel dengan 2–10 kelompok | Menguji apakah kuesioner bekerja dengan cara yang sama pada setiap kelompok (Bagian 18.6). |

Tekan **▶ Run CFA**.

### 18.3 Hasil yang Anda peroleh

* **Model Information** (estimator, metrik data, ukuran sampel) dan **Analysis Note** yang menyatakan bagaimana data yang hilang ditangani.
* **Model Fit Indices**: χ² (db, *p*), CFI, TLI, NFI, GFI, RMSEA, SRMR, AIC, dan BIC, masing-masing dengan pedoman (CFI/TLI ≥ .95 sangat baik, ≥ .90 dapat diterima; RMSEA ≤ .06 sangat baik, ≤ .08 dapat diterima; SRMR ≤ .08; Hu & Bentler, 1999). Tabel ini memiliki kolom **Standard** dan, dengan MLR, kolom **Scaled** dan **Robust**; log-likelihood (H0 dan tak terbatas), AIC, BIC, dan BIC yang disesuaikan ukuran sampel bersifat teori normal dan, pada struktur rerata, menghitung intersep sebagai parameter. SRMR adalah versi Bentler dan menyertakan residual rerata ketika struktur rerata dipasang, sebagaimana dilaporkan lavaan.
* **Parameter Estimates**: muatan (tak terstandar, Std.lv, Std.all), varians, dan kovarians beserta SE, *z*, dan *p*; muatan pertama setiap faktor ditetapkan dan tidak memiliki SE.
* **Construct Reliability and Validity**: α Cronbach, ω McDonald, **composite reliability (CR)** (reliabilitas komposit) dan **average variance extracted (AVE)** (rerata varians terekstraksi), beserta pemeriksaan **Fornell–Larcker** untuk validitas diskriminan (akar kuadrat AVE setiap konstruk seharusnya melebihi korelasinya dengan konstruk lain).
* **Residual Correlations**: pasangan butir yang korelasinya paling buruk direproduksi oleh model. Bagian ini menunjukkan letak ketidakcocokan model.

### 18.4 Menginterpretasi dan melaporkan

* Nilai kecocokan model dengan **beberapa indeks sekaligus**. χ² hampir selalu signifikan pada sampel besar dan tidak boleh menjadi satu-satunya kriteria.
* Muatan terstandar .50–.70 atau lebih tinggi menunjukkan indikator yang memadai; AVE ≥ .50 dan CR ≥ .70 adalah patokan yang umum (Fornell & Larcker, 1981).
* **Korelasi residual yang besar** adalah petunjuk yang digerakkan oleh data. Menambahkan jalur hanya karena residualnya besar memanfaatkan kebetulan; lakukan hanya perubahan yang dapat Anda justifikasi secara teoretis, dan nyatakan hal itu dalam makalah.
* **Data ordinal.** Butir Likert dengan lima kategori atau kurang, secara ketat, bersifat ordinal. ML (dan MLR) memperlakukannya sebagai kontinu, yang cukup dapat diterima dengan lima kategori atau lebih dan kemiringan sedang, tetapi menaksir muatan terlalu rendah pada kondisi lain. Pilih **WLSMV** untuk butir seperti itu (Bagian 18.5).
* **Contoh pelaporan.** *"Model empat faktor cocok dengan data secara baik, χ²(84) = 84.0, p = .48, CFI = 1.00, TLI = 1.00, RMSEA = .002, SRMR = .04."* (data survei contoh; lihat Bab 27).

### 18.5 Butir ordinal (WLSMV)

Jawaban pada skala 3 sampai 5 poin adalah kategori berurutan, bukan hasil pengukuran. **WLSMV** mengasumsikan bahwa di balik setiap butir terdapat respons kontinu yang berdistribusi normal. Metode ini mengestimasi **ambang** (titik ketika orang berpindah dari satu pilihan ke pilihan berikutnya) dan **korelasi polikorik**, lalu mencocokkan model dengan korelasi tersebut memakai galat baku robust (Flora & Curran, 2004).

1. Masukkan model dan pilih **Estimator → WLSMV**. Semua butir diperlakukan sebagai ordinal. Opsi metrik data, data hilang, dan kelompok dinonaktifkan, karena WLSMV bekerja dengan kasus lengkap dalam satu kelompok.
2. Tekan **▶ Run CFA**.

**Yang Anda peroleh:** indeks kecocokan dengan kolom **Standard** dan **Scaled**, muatan (Std.all adalah muatan bergaya korelasi pada respons yang mendasarinya), reliabilitas, korelasi residual, serta ambang dan korelasi polikorik. **Laporkan kolom Scaled.** Estimasi, galat baku, dan kecocokan mengikuti `lavaan::cfa(..., ordered = TRUE)`.

* Disarankan sekitar 200 kasus atau lebih. PsyStat memperingatkan jika suatu pilihan jawaban dipilih oleh kurang dari lima orang; menggabungkannya dengan kategori di sebelahnya dapat membantu.
* Untuk ketidakcocokan yang sama, CFI dan RMSEA cenderung tampak lebih baik dengan WLSMV daripada dengan ML (Xia & Yang, 2019), jadi periksa juga SRMR dan korelasi residual.

### 18.6 Membandingkan kelompok: invariansi pengukuran

Apakah sebuah kuesioner mengukur hal yang sama dengan cara yang sama pada perempuan dan laki-laki, atau di dua negara? Tanpa itu, perbedaan skor rata-rata dapat berasal dari butirnya, bukan dari sifat yang diukur.

1. Masukkan model, pilih **ML** atau **MLR**, dan pilih **Grouping variable** dengan 2 sampai 10 kelompok.
2. Tekan **▶ Run CFA**. Empat model diestimasi, masing-masing lebih ketat daripada sebelumnya:

| Tingkat | Sama di semua kelompok | Yang dimungkinkan |
|---|---|---|
| **Configural** | butir yang sama pada faktor yang sama | Strukturnya sama |
| **Metric** | + muatan | Membandingkan hubungan faktor dengan variabel lain |
| **Scalar** | + intersep | Membandingkan rata-rata faktor |
| **Strict** | + varians residual | Membandingkan skor skala teramati |

**Membaca hasil.** Tabel pertama memuat kecocokan setiap model. Tabel kedua memuat perubahan dari model sebelumnya. Suatu tingkat dianggap *supported* jika CFI turun paling banyak .010 dan RMSEA naik paling banyak .015 (Chen, 2007; Cheung & Rensvold, 2002). Uji selisih χ² juga ditampilkan (Satorra & Bentler, 2001, untuk MLR), tetapi uji ini menandai perbedaan kecil pada sampel besar. Di bawahnya terdapat **rata-rata faktor** dibandingkan dengan kelompok pertama (dari model scalar), **muatan per kelompok**, dan semua estimasi per tingkat dalam bagian terlipat.

* Periksa model configural terlebih dahulu. Jika model itu tidak cocok, langkah berikutnya kurang bermakna.
* Kelompok dengan kasus terlalu sedikit untuk modelnya dikeluarkan, dan halaman hasil menyebutkannya. Upayakan 100 sampai 200 orang per kelompok.
* Dengan data skor-z, semua kelompok ditempatkan pada satu skala bersama sehingga tetap dapat dibandingkan.

**Contoh pelaporan.** *"Invariansi metrik antarsekolah didukung (ΔCFI = −.002, ΔRMSEA = −.004), tetapi invariansi skalar tidak (ΔCFI = −.038, ΔRMSEA = .015); karena itu rata-rata faktor tidak dibandingkan."*

---

## 19. Pemodelan Persamaan Struktural (SEM)

*Bilah modul: **SEM (Graph & Syntax)**.* Gabungkan model pengukuran dengan **jalur struktural** di antara variabel laten dan variabel teramati.

### 19.1 Dua cara menentukan model

**A. Interactive Builder** (tab *Interactive Builder*): gambar model pada kanvas.

* **✚ Add Latent** menambahkan variabel laten (lingkaran); **✚ Add Observed** menambahkan variabel teramati (persegi panjang).
* **➚ Draw Path** menghubungkan dua variabel dengan jalur regresi atau muatan (klik sumber, lalu targetnya); **↔ Covariance** menambahkan kovarians; **✖ Delete** menghapus sebuah elemen.
* **Generate Syntax ↓** mengubah gambar menjadi sintaks pada tab *Syntax & Results*.

**B. Syntax** (tab *Syntax & Results*): tulis sintaks gaya lavaan secara langsung:

```
# measurement part
SI =~ si1 + si2 + si3 + si4 + si5
IC =~ ic1 + ic2 + ic3 + ic4
PR =~ pr1 + pr2 + pr3
# structural part
PR ~ IC + SI
```

**Load Example** memasukkan model siap pakai.

### 19.2 Menjalankan

Pilih **Estimator** (**ML** atau **MLR**, seperti pada bab CFA), **Missing data method** (**Listwise deletion** (bawaan) atau **FIML**; keduanya menghasilkan semua indeks kecocokan), centang **ordinal indicators warning** jika relevan, lalu tekan **▶ Estimate Structural Model**.

Model diestimasi pada data mentah. Jika model memuat **prediktor eksogen teramati** (misalnya `y ~ x`), prediktor tersebut diperlakukan sebagai variabel acak (`fixed.x = FALSE` pada lavaan): estimasi, galat baku, dan χ² identik dengan bawaan lavaan, tetapi jumlah parameter, log-likelihood, AIC, dan BIC berbeda dari `fixed.x = TRUE`. Analysis Note memberikan pemanggilan `lavaan::sem()` yang setara.

### 19.3 Keluaran

Tab **SEM Results** memiliki bagian yang sama dengan CFA (informasi model, indeks kecocokan, estimasi parameter dengan Std.lv/Std.all), termasuk **regresi struktural** (jalur) dengan koefisien terstandar. Lihat 18.3 dan 18.4 untuk interpretasi.

### 19.4 Praktik yang baik

Tentukan model berdasarkan teori *sebelum* melihat data; periksa model pengukuran dengan CFA terlebih dahulu; hindari menambahkan banyak jalur demi memperbaiki kecocokan model; dan laporkan model lengkap dengan semua indeks kecocokan. Model yang cocok dengan baik *konsisten dengan* teori Anda tetapi tidak membuktikannya, karena model-model ekuivalen dapat cocok sama baiknya.

---

## 20. Analisis Jaringan

*Bilah modul: **Network Analysis**.* Petakan hubungan antargejala, butir, atau sifat sebagai sebuah **jaringan** (*network*): variabel menjadi *node* (simpul) dan korelasi (parsial) menjadi *edge* (sisi).

### 20.1 Memilih variabel dan metode

1. **Select Variables for Network** (memilih variabel untuk jaringan; numerik, biasanya 5–40 butir atau skor). **Jangan menyertakan skor total bersama butir-butir penyusunnya**: skor total dapat diprediksi secara sempurna dari butir-butirnya, sehingga korelasi parsial menjadi tidak terdefinisi (aplikasi berhenti dengan penjelasan untuk metode korelasi parsial dan memberi peringatan untuk EBICglasso).
2. **Estimation method** (metode estimasi)**:**
   * **EBICglasso (recommended)** – korelasi parsial teregularisasi (graphical lasso; model dipilih dengan Extended BIC, γ = 0.5 secara bawaan; Friedman et al., 2008; Foygel & Drton, 2010; Epskamp & Fried, 2018). Menghasilkan jaringan yang jarang (*sparse*) dan mudah ditafsirkan. Memerlukan **scikit-learn**.
   * **Partial correlations – significant edges** – korelasi parsial tanpa regularisasi yang hanya mempertahankan sisi jika nilai *p* yang **disesuaikan** berada di bawah α. Pilih koreksi **Bonferroni**, **Holm**, atau **Benjamini–Hochberg (FDR)**.
   * **Partial correlations – unregularised** – semua korelasi parsial, yang disaring hanya berdasarkan bobot sisi minimum.
   * **Correlation network (zero-order)** – korelasi mentah; berguna sebagai pembanding, tetapi padat.
3. **Correlation type** (jenis korelasi)**:** **Pearson**, **Spearman (rank-based)**, atau **Nonparanormal (normal scores)**. Gunakan Spearman atau Nonparanormal untuk data yang menceng atau ordinal (Likert).
4. **Minimum |edge weight| to display** (bobot sisi minimum yang ditampilkan) menyembunyikan sisi yang lemah (nilai bawaan: 0 untuk EBICglasso dan jaringan yang diuji signifikansinya; 0.15 untuk korelasi parsial tanpa regularisasi; 0.30 untuk jaringan korelasi).
5. Secara opsional, centang **Bootstrap accuracy & stability analysis** dan tentukan jumlah sampel bootstrap.
6. Pilih **Graph Layout** (tata letak grafik; spring/Fruchterman–Reingold, Kamada–Kawai, circular).

### 20.2 Pengaturan tampilan

* **Node colours** (warna simpul)**:** *Auto – detected communities* mewarnai simpul berdasarkan komunitas yang ditemukan dengan algoritma greedy modularity. *Custom – my own subscales* memungkinkan Anda mengelompokkan variabel ke dalam **subskala atau konstruk bernama** (tombol **Define Subscales & Colours…**), lalu memilih warna untuk masing-masing. Variabel yang Anda biarkan tidak dikelompokkan akan berwarna abu-abu ("Unassigned").
* **Positive / negative edge colour** (warna sisi positif/negatif; bawaan hijau/merah) dan **Draw negative edges dashed** (menggambar sisi negatif dengan garis putus-putus, sehingga tanda hubungan tetap terlihat pada cetakan hitam-putih).
* **Node label font size** (ukuran huruf label simpul), **Node label colour** (warna label simpul; *Auto, Black, White*), dan **Node size** (ukuran simpul; 30–250 %).
* **Reset colours to default** mengembalikan warna ke pengaturan bawaan.

### 20.3 Hasil yang Anda peroleh

* **Network Metrics:** estimator, jenis korelasi, *N*, jumlah sisi, dan tingkat kejarangan (*sparsity*); **strength**, **expected influence** (bertanda), **degree**, **betweenness**, dan **closeness** (berbobot) untuk setiap simpul; **daftar bobot sisi**, serta peringatan jika variabel (hampir) kolinear.
* **Network Plot:** garis hijau tidak terputus menunjukkan hubungan **positif** dan garis merah putus-putus menunjukkan hubungan **negatif**. **Lebar dan opasitas garis bertambah seiring bobot absolut** (relatif terhadap sisi terkuat). Warna simpul menunjukkan komunitas atau subskala, dan sebuah legenda menjelaskan semuanya.
   * **Pindahkan simpul** dengan menyeretnya menggunakan mouse.
   * Untuk jaringan yang besar, grafik dapat **digulir** (roda mouse untuk vertikal, **Shift + roda** untuk horizontal, **Ctrl + roda** untuk memperbesar/memperkecil); gunakan tombol **− / + / Fit** untuk mengatur zoom.
   * **⤢ Open in Window** menampilkan jaringan di jendela terpisah yang ukurannya dapat diubah.
   * **💾 Save 300 DPI** menyimpan PNG atau TIFF pada 300 DPI, atau SVG/PDF vektor.
* **Centrality Charts** dan **Bridge Analysis** (simpul mana yang menghubungkan komunitas).
* Jika bootstrap dipilih: **Bootstrap Summary** (**CS-coefficient** sentralitas dan interval kepercayaan bobot sisi) dan **Stability Plots**.

### 20.4 Menafsirkan hasil

* Sebuah sisi adalah asosiasi antara dua variabel **setelah mengendalikan semua variabel lainnya**. Sisi bukan bukti adanya kausalitas maupun arahnya.
* **Sentralitas** mengidentifikasi simpul yang terhubung kuat, tetapi indeks sentralitas dapat tidak stabil. Tafsirkan indeks tersebut hanya jika bootstrap menunjukkan stabilitas yang memadai: **CS-coefficient sebaiknya di atas 0.25 dan lebih baik lagi di atas 0.50** (Epskamp, Borsboom & Fried, 2018).
* Pada estimasi teregularisasi, interval bootstrap menggambarkan **akurasi** bobot sisi; interval tersebut bukan uji signifikansi, dan interval yang mencakup nol tidak berarti bahwa sisi tersebut tidak ada.
* Bootstrap untuk EBICglasso mencocokkan setiap resampel pada rentang sempit nilai tuning di sekitar solusi awal untuk menghemat waktu; ini adalah aproksimasi yang terdokumentasi. Bootstrap dengan banyak variabel dapat memakan waktu beberapa menit. Tersedia tombol **Cancel**.
* Jaringan dari sampel kecil tidak andal. Sebagai pedoman kasar, Anda memerlukan partisipan yang jauh lebih banyak daripada jumlah sisi yang ingin Anda estimasi, dan Anda sebaiknya melaporkan ukuran sampel serta tingkat kejarangan.

### 20.5 Grafik: plot jaringan, sentralitas, dan jembatan

![Modul Network Analysis](images/ui_network.png)

*Gambar 20.1. Modul Network Analysis.*

**Cara menjalankan.** Buka **Network Analysis**, pilih variabel, pilih metode estimasi, atur opsi tampilan (Bagian 20.2), lalu jalankan. Tiga grafik muncul di bawah metrik: **Network Plot**, **Centrality Charts**, dan **Bridge Analysis**.

![Plot jaringan](images/sna_network.png)

*Gambar 20.2. Jaringan EBICglasso dari 15 butir survei. Warna menunjukkan komunitas; sisi hijau adalah korelasi parsial positif dan sisi merah putus-putus adalah korelasi parsial negatif. Garis yang lebih tebal menunjukkan sisi yang lebih kuat.*

![Grafik sentralitas](images/sna_centrality.png)

*Gambar 20.3. Grafik sentralitas: strength, betweenness, dan closeness untuk setiap simpul.*

![Analisis jembatan](images/sna_bridge.png)

*Gambar 20.4. Bridge strength dan bridge betweenness: simpul yang menghubungkan komunitas yang berbeda.*

**Cara membacanya.** Pada plot jaringan, simpul yang berdekatan dan terhubung kuat termasuk dalam satu kelompok. Pada grafik sentralitas, batang terpanjang menandai simpul yang paling sentral. Pada grafik jembatan, simpul dengan nilai besar menghubungkan komunitas yang berbeda dan menjadi kandidat untuk intervensi yang memengaruhi beberapa klaster gejala.


---

## 21. Analisis Daya Statistik

*Bilah modul: **Power Analysis**.* Rencanakan ukuran sampel (atau nilai studi yang sudah selesai) dengan gaya G*Power.

### 21.1 Memilih rancangan

PsyStat mencakup sepuluh rancangan: **Independent Samples *t*-test**, **Paired Samples *t*-test**, **One-Way ANOVA**, **Two-Way / Factorial ANOVA** (efek utama Faktor A atau B, atau interaksi A × B), **Multiple Regression – Omnibus *R*²**, **Multiple Regression – *R*² Increase / Interaction**, **Logistic Regression** (prediktor kontinu, hasil biner), **Pearson Correlation**, **Chi-Square test**, dan **Mediation** (efek tidak langsung; lihat catatan di dalam modul). Perhitungan uji-*t*, ANOVA, regresi, dan chi-kuadrat sesuai dengan `pwr` pada R; perhitungan korelasi menggunakan **distribusi normal bivariat eksak** dari *r* (seperti metode eksak G*Power), yang berbeda sedikit dari aproksimasi Fisher-*z* pada beberapa kasus, terutama pada sampel kecil.

### 21.2 Tiga mode

| Mode | Pertanyaan | Yang Anda masukkan | Yang Anda peroleh |
|---|---|---|---|
| **A Priori — Required N** | *Berapa partisipan yang saya perlukan?* | Ukuran efek, α, daya target (1 − β) | N yang diperlukan |
| **Post-Hoc — Achieved Power** | *Berapa daya statistik studi saya?* | Ukuran efek, α, N yang Anda miliki | Daya yang dicapai |
| **Sensitivity — Min Detectable Effect** | *Berapa efek terkecil yang dapat saya deteksi?* | N, α, daya target | Efek minimum yang dapat dideteksi |

Pilih **Two-tailed** atau **One-tailed** (uji satu arah memerlukan alasan awal yang kuat). Masukkan input yang khusus untuk rancangan tersebut (jumlah kelompok, jumlah prediktor, dan sebagainya), lalu tekan **▶ Calculate Power**.

### 21.3 Keluaran

Bagian **Results** (ringkasan input dan hasil bergaya G*Power, ditambah konvensi Cohen 1988 untuk efek kecil/sedang/besar) dan **Power Curve** yang menampilkan daya sebagai fungsi dari ukuran sampel.

### 21.4 Praktik yang baik

* Dasarkan **ukuran efek pada literatur sebelumnya atau efek terkecil yang bermakna secara praktis**, bukan pada tebakan "sedang". Ukuran efek dari studi pilot kecil bersifat tidak stabil dan biasanya terlalu besar.
* **Berhati-hatilah dengan mode Post-Hoc.** "Daya teramati" (*observed power*) yang dihitung dari hasil studi yang telah selesai hanya menyatakan ulang nilai *p*-nya dan tidak informatif. Gunakan Post-Hoc dengan ukuran efek yang diambil dari *literatur* (atau efek terkecil yang bermakna), atau gunakan mode sensitivity.
* Usahakan daya minimal 80 %; banyak jurnal kini mengharapkan 90 % untuk penelitian konfirmatori.
* Rencanakan **attrisi** (partisipan yang keluar) dan eksklusi dengan merekrut lebih banyak daripada N yang dihitung.

### 21.5 Grafik: kurva daya dan penggaris ukuran efek

**Cara menjalankan.** Buka **Power Analysis**, pilih uji, mode (misalnya *A priori* untuk menghitung ukuran sampel yang diperlukan), ukuran efek yang diharapkan, α, dan daya, lalu tekan tombol hitung. Bagian **Power Curve** menampilkan dua grafik.

![Kurva daya](images/power_curve.png)

*Gambar 21.1. Analisis daya a priori untuk uji-*t* sampel independen, *d* = 0.5, α = .05, daya = .80: N = 128 secara total.*

**Cara membacanya.** Grafik atas menunjukkan daya yang dicapai pada setiap ukuran sampel total; titik merah menandai daya yang diminta dan ukuran sampel yang diperlukan untuk mencapainya. Grafik bawah menempatkan ukuran efek Anda pada skala kecil / sedang / besar menurut Cohen. Bagian kurva yang sangat curam berarti bahwa menambah beberapa partisipan sangat membantu; bagian yang datar berarti hasil tambahan yang makin menurun.


---

## 22. Analisis Bayesian

*Bilah modul: **Bayesian Analysis**.* Kuantifikasi bukti **untuk dan terhadap** suatu hipotesis, termasuk bukti untuk hipotesis *nol*. Pelaporan mengikuti APA 7 dan pedoman van Doorn et al. (2021).

### 22.1 Analisis yang tersedia

*Independent-samples t-test*, *Paired t-test*, *Pearson correlation*, *Linear regression*, *ANOVA*, dan *Mediation*. Pilih jenis analisis, lalu variabelnya (seret dari daftar *Available Variables* atau gunakan daftar pilihan), dan tekan tombol jalankan.

### 22.2 Prior

* **Cauchy scale *r*** (uji-t): prior untuk ukuran efek terstandar δ adalah Cauchy(0, *r*). Nilai bawaan **r = 0.707** adalah nilai bawaan JASP/BayesFactor (prior "sedang"). Nilai yang lebih kecil mengasumsikan efek yang lebih kecil; nilai yang lebih besar (misalnya 1.0) mengasumsikan efek yang lebih besar.
* **Stretched-beta width κ** (korelasi): prior untuk ρ adalah Beta(1/κ, 1/κ) yang diregangkan pada (−1, 1) (Ly, Verhagen & Wagenmakers, 2016). **κ = 1** adalah prior seragam (bawaan JASP).
* Faktor Bayes untuk **regresi** dan **ANOVA satu arah** adalah **faktor Bayes JZS eksak**: campuran Zellner–Siow dari *g*-prior dengan skala *r* = √2/4 untuk koefisien regresi (Liang et al., 2008) dan *r* = 1/2 untuk efek ANOVA (Rouder et al., 2012), identik dengan `BayesFactor::lmBF` dan `anovaBF`. Faktor Bayes setiap prediktor membandingkan model penuh dengan model tanpa prediktor tersebut. Aproksimasi BIC yang lebih kasar (Raftery, 1995; Wagenmakers, 2007) ditampilkan di sampingnya hanya sebagai rujukan: hasilnya dapat berbeda jauh.
* **Mediation** menggunakan **bootstrap Bayesian** (Rubin, 1981): posterior di bawah prior non-informatif, tanpa faktor Bayes.

Selalu periksa seberapa sensitif kesimpulan terhadap prior dengan menjalankan ulang menggunakan *r* atau κ yang berbeda, dan laporkan hasilnya.

### 22.3 Yang ditampilkan tabel

Setiap analisis menampilkan **dua tabel**:

1. **Descriptive & Frequentist Reference** – statistik sampel, nilai *t* frekuentis, nilai *p*, interval kepercayaan, dan ukuran efek. Semua ini ditandai dengan tanda bintang dan **ditampilkan hanya sebagai pembanding**; tidak berperan dalam inferensi Bayesian.
2. **Bayesian Inference** – **prior**; **median dan rerata posterior** dari efek (δ atau ρ); **interval kredibel 95% (CrI, highest-density)**; **BF₁₀**, **BF₀₁ = 1/BF₁₀**, dan label bukti.

Di bawah tabel, sebuah **catatan** memberikan prior, metode, pernyataan dalam bahasa sehari-hari ("Data 5.1 kali lebih mungkin di bawah H₀ daripada di bawah H₁"), dan, untuk korelasi, saran kalimat pelaporan.

### 22.4 Membaca faktor Bayes

| BF₁₀ | Bukti untuk H₁ | | BF₁₀ | Bukti untuk H₀ (gunakan BF₀₁) |
|---|---|---|---|---|
| 1–3 | Anekdotal | | 1/3–1 | Anekdotal / tidak meyakinkan |
| 3–10 | Sedang | | 1/10–1/3 | Sedang |
| 10–30 | Kuat | | 1/30–1/10 | Kuat |
| 30–100 | Sangat kuat | | 1/100–1/30 | Sangat kuat |
| > 100 | Menentukan | | < 1/100 | Menentukan |

(Jeffreys, 1961; Kass & Raftery, 1995.) BF yang mendekati 1 berarti data tidak membedakan antara kedua hipotesis; ini **bukan** bukti untuk salah satunya. Interval kredibel dibaca secara langsung: *dengan prior dan data yang ada, terdapat probabilitas 95% bahwa efek berada dalam interval ini.*

### 22.5 Contoh pelaporan (nilai ilustratif)

*"A Bayesian independent-samples t-test with a default Cauchy prior (r = 0.707) provided moderate evidence for the null hypothesis of no group difference, BF₀₁ = 5.09 (BF₁₀ = 0.197); the posterior median of δ was −0.03, 95% CrI [−0.36, 0.32]. A prior sensitivity check with r = 1.0 gave BF₀₁ = 7.00."*

---

## 23. Mixed Models

*Bilah modul: **Mixed Models (Multilevel)**.* Regresi linear untuk pengamatan yang saling berkaitan: pengukuran berulang pada orang yang sama, siswa dalam kelas, karyawan dalam tim. Regresi biasa memperlakukan pengamatan seperti itu sebagai independen dan menghasilkan galat baku yang terlalu kecil.

### 23.1 Kapan menggunakannya

* **Data longitudinal**, juga dengan waktu pengukuran yang terlewat. ANOVA pengukuran berulang membuang semua orang yang melewatkan satu waktu; model campuran memakai setiap pengukuran yang ada.
* **Rancangan kelompok × waktu**, misalnya kelompok intervensi dan kontrol yang diukur tiga kali. Interaksinya menunjukkan apakah kedua kelompok berubah secara berbeda.
* **Data bersarang**, misalnya siswa dalam kelas, dengan prediktor tingkat siswa dan tingkat kelas.

Variabel hasil harus numerik. Tersedia satu variabel pengelompokan.

### 23.2 Pengaturan

1. Pilih susunan data Anda di bawah **My data are**:
   * **Long: one row per observation.** Pilih **Dependent Variable** dan **Grouping variable** (orang, kelas, …).
   * **Wide: repeated measurements in columns.** Pilih kolomnya, misalnya `prejudice_pre`, `prejudice_post`, `prejudice_followup`. PsyStat menyusunnya kembali sendiri; data Anda tidak diubah. Urutan dalam dataset dianggap sebagai urutan waktu. Pilih **Time as** *Categories* untuk membandingkan waktu pengukuran, atau *Number* untuk mengestimasi garis lurus.
2. Pilih **Predictors**. Variabel teks, dan variabel yang ditandai *Nominal* di Variable Info, diperlakukan sebagai kategori; sisanya sebagai angka.
3. Opsional: **Random slopes** membiarkan pengaruh prediktor numerik berbeda antarkelompok. Pada data wide, centang **Random slope of time** (memerlukan sedikitnya tiga waktu pengukuran dan waktu sebagai angka).
4. Opsional: **Interactions** (semua interaksi dua arah, atau juga tiga arah) dan **Centre numeric predictors at their mean**.
5. **Estimation:** biarkan pada **REML**. Pilih **ML** hanya untuk membandingkan AIC atau BIC dari model dengan prediktor yang berbeda.
6. Tekan **▶ Run Mixed Model**.

### 23.3 Hasil yang diperoleh

* **Fixed Effects**: estimasi, *SE*, *t*, *p*, dan CI 95%, dengan derajat kebebasan menurut metode Satterthwaite (seperti `lmerTest`; Kuznetsova et al., 2017).
* **Tests of the Terms (Type III)**: satu uji *F* per prediktor dan interaksi, untuk model dengan kategori atau interaksi.
* **Random Effects**: varians dan *SD* antarkelompok dan di dalam kelompok, serta uji untuk bagian acaknya.
* **Model Fit**: *R*² marginal (hanya prediktor), *R*² kondisional (prediktor dan kelompok; Nakagawa & Schielzeth, 2013), **ICC**, log-likelihood, AIC, dan BIC.
* Teks laporan bergaya APA, empat grafik, dan model yang sama sebagai kode R.

![Hasil model campuran](images/ui_mixed.png)

*Gambar 23.1. Rancangan kelompok × waktu dalam format wide.*

### 23.4 Interpretasi

* **ICC** = .70 berarti 70% varians yang tersisa setelah prediktor berada di antara orang (atau kelas). ICC mendekati 0 berarti pengelompokan hampir tidak berpengaruh.
* **Interaksi waktu dan kelompok yang signifikan** menunjukkan bahwa kelompok-kelompok berubah secara berbeda. Tafsirkan efek utama dengan hati-hati: efek itu berlaku untuk kategori pertama dari variabel lainnya.
* **Singular fit** berarti data tidak mendukung suatu efek acak. Hilangkan random slope.
* Dengan kurang dari sekitar 20 kelompok, varians antarkelompok tidak pasti (Maas & Hox, 2005).

![Garis estimasi per orang](images/mixed_lines.png)

*Gambar 23.2. Garis estimasi per orang, dengan rata-rata teramati berwarna merah.*

**Cara membaca grafik.** *Fitted Lines*: apakah orang berbeda dalam tingkat atau dalam perubahan? *Random Intercepts*: kelompok yang jauh dari yang lain perlu diperiksa. *Residuals* seharusnya membentuk pita merata di sekitar nol, dan titik-titik pada *Q-Q Plot* seharusnya mengikuti garis.

### 23.5 Contoh pelaporan (data eksperimen)

*"Model campuran linear dengan intersep acak per orang dicocokkan pada 879 pengamatan dari 300 partisipan. Prasangka berubah secara berbeda pada kedua kondisi, F(2, 577.6) = 13.84, p < .001. Pada kelompok kontak, prasangka turun dari pra-tes ke pasca-tes, b = −0.18, SE = 0.05, p < .001; penurunan ini tidak terdapat pada kelompok kontrol (interaksi b = 0.28, SE = 0.08, p < .001)."*

---

## 24. Multiple Imputation

*Bilah modul: **Multiple Imputation**.* Menangani nilai hilang tanpa membuang kasus dan tanpa berpura-pura bahwa nilai yang hilang itu diketahui.

### 24.1 Gagasannya

1. Setiap nilai hilang diisi beberapa kali (bawaan: 20) dengan nilai yang masuk akal, yang diprediksi dari variabel lain.
2. Analisis dijalankan pada setiap dataset yang telah lengkap.
3. Hasilnya digabungkan dengan **aturan Rubin** (Rubin, 1987). Sebaran antardataset menunjukkan seberapa tidak pasti nilai yang hilang, dan ketidakpastian itu ditambahkan pada galat baku.

Cara ini sahih jika hilangnya data hanya bergantung pada variabel dalam model imputasi (*missing at random*). Tidak ada metode yang dapat memeriksa hal ini dari data saja. **Jangan** mengisi nilai hilang satu kali dengan rata-rata: cara itu membuat pengaruh dan galat baku terlalu kecil.

### 24.2 Pengaturan

1. Di bawah **Variables in the imputation model**, pilih variabel analisis Anda **dan** variabel yang berkaitan dengannya atau dengan hilangnya data. Variabel hasil juga harus masuk ke dalam model; variabel yang Anda pilih untuk analisis ditambahkan secara otomatis.
2. **Method for numbers:** *Predictive mean matching* mengisi dengan nilai yang ada dalam data, sehingga skala mempertahankan rentangnya dan bilangan bulat tetap bulat. Kategori selalu diimputasi dengan regresi logistik.
3. **Number of imputations:** sedikitnya sebesar persentase kasus yang tidak lengkap (White et al., 2011). PsyStat memperingatkan jika jumlahnya terlalu kecil.
4. **Random seed:** seed yang sama memberikan hasil yang sama. Sebutkan dalam makalah Anda.
5. Pilih **Analysis**: *Linear regression*, *Logistic regression*, atau *None: only impute*. Kemudian pilih **Dependent Variable** dan **Predictors**.
6. Tekan **▶ Run Multiple Imputation**.

**Save Imputed Data…** menulis semua dataset lengkap secara berurutan ke bawah, dengan kolom `.imp` (0 = data asli) dan `.id`. Ini adalah format long dari paket R `mice` (dibaca dengan `as.mids()`). Di SPSS, ganti nama `.imp` menjadi `Imputation_` dan pisahkan berkas berdasarkan variabel itu.

### 24.3 Hasil yang diperoleh

* **Regresi gabungan**: estimasi, *SE*, *t*, *p*, dan CI 95%, rasio odds untuk regresi logistik, serta proporsi **informasi yang hilang** per koefisien.
* **Uji bersama** untuk semua prediktor dan untuk setiap prediktor kategorik, serta *R*² gabungan untuk regresi linear.
* Perbandingan dengan **hanya kasus lengkap**.
* **Missing Values**: berapa banyak yang hilang per variabel, bagaimana diimputasi, dan pola mana yang muncul.

![Trace plot imputasi](images/imp_trace.png)

*Gambar 24.1. Trace plot. Setiap garis adalah satu imputasi.*

**Cara membaca grafik.** Pada **Trace Plot**, garis-garis seharusnya bercampur tanpa kecenderungan naik atau turun. Jika di akhir masih naik atau turun, tambah **Iterations**. **Observed & Imputed** membandingkan distribusinya. Keduanya boleh berbeda jika nilai hilang secara *missing at random*; bentuk yang tidak masuk akal menjadi alasan untuk memeriksa model imputasi.

### 24.4 Pelaporan

Sebutkan berapa banyak data yang hilang, metodenya, jumlah imputasi dan iterasi, variabel dalam model imputasi, dan cara penggabungan hasilnya. Teks laporan bergaya APA memuat drafnya. Jika kesimpulannya berbeda dari kasus lengkap, laporkan keduanya.

---

## 25. Mengekspor, menyimpan, dan pengaturan

### 25.1 Mengekspor hasil

Setiap panel hasil memiliki tombol **💾 Export to Word/HTML**. Tombol ini menyimpan **semua tab hasil modul tersebut**, tabel dan grafik, dalam satu berkas. **File → Export All Results (Word/HTML)…** (Ctrl/Cmd + E) melakukan hal yang sama untuk semua modul sekaligus. Pilih:

* **.docx** – dokumen Word dengan tabel asli bergaya APA yang dapat disunting (Times New Roman, hanya garis horizontal). Tabel yang lebar ditempatkan pada halaman lanskap; atau
* **.html** – satu berkas mandiri yang dapat dibuka di peramban apa pun.

Untuk menyimpan satu grafik sebagai berkas gambar, gunakan **Save 300 DPI** di jendela grafik.

### 25.2 APA Mode

Di kanan atas jendela, sakelar **Exploratory Mode / APA Mode** mengatur tampilan tabel hasil.

* **Exploratory Mode** (bawaan): sorotan warna dan lencana membuat hasil mudah dipindai dengan cepat.
* **APA Mode**: tabel hitam-putih bergaya jurnal (Times New Roman, hanya nilai *p* yang dicetak tebal, tanpa warna). Gunakan mode ini jika Anda ingin menempelkan tabel langsung ke naskah.

### 25.3 Angka desimal

**Settings → Decimal Formatting** mengatur 2, 3, atau 4 desimal untuk semua tabel. APA merekomendasikan dua desimal untuk sebagian besar statistik dan tiga desimal untuk nilai *p*; *p* ditampilkan tanpa nol di depan (*p* = .032, *p* < .001).

### 25.4 Mode terang dan gelap

**Settings → Toggle Light/Dark Mode**. Hasil tetap berada di halaman putih pada kedua mode (Bagian 4.5).

---

## 26. Simpan otomatis dan pemulihan setelah crash

PsyStat menyimpan salinan pekerjaan yang belum disimpan (data, label, hasil, dan sintaks model) di latar belakang **setiap dua menit** ke dalam **folder privat di direktori sementara sistem operasi Anda**; tidak ada yang diunggah ke mana pun. Jika program tertutup secara tak terduga (crash, listrik padam), saat Anda menjalankan PsyStat berikutnya program akan menawarkan untuk **memulihkan sesi terakhir Anda**. Jendela PsyStat yang masih terbuka tidak pernah ditawarkan. Sesi yang tidak dipulihkan dalam seminggu akan dihapus.

* Simpan otomatis adalah jaring pengaman, **bukan pengganti penyimpanan manual**. Gunakan **File → Save Project** secara rutin.
* Jika simpan otomatis gagal (misalnya karena disk penuh), PsyStat menampilkan **dialog peringatan** dan pesan di bilah status. Kosongkan ruang disk dan simpan data Anda secara manual.
* **Komputer bersama (laboratorium).** Setiap akun pengguna memiliki folder simpan otomatisnya sendiri. Berkas simpan otomatis dihapus saat Anda menutup program secara normal, tetapi **setelah crash berkas tersebut tetap ada** sampai Anda memulihkan atau membuangnya. Jika Anda menggunakan akun bersama atau akun generik untuk data yang sensitif, buang tawaran pemulihan pada saat program dijalankan berikutnya dan hapus berkas dataset Anda setelah selesai.

---

## 27. Tutorial dengan dataset contoh

PsyStat menyertakan **empat dataset simulasi** (File → Load Sample Data). Dataset ini tidak berisi partisipan nyata. Tutorial di bawah ini memandu Anda melalui setiap modul dan menjelaskan hasil yang dapat Anda harapkan. Deskripsi lengkap setiap variabel tersedia dalam **Examples Guide** (Help → Example Datasets Guide).

| Dataset | Deskripsi | Digunakan dalam |
|---|---|---|
| **Experiment Example (N = 300)** | Eksperimen Contact vs Control dengan pra-tes, pasca-tes, dan tindak lanjut (follow-up) | Tutorial A1–A10 |
| **Survey Example (N = 250)** | 15 butir Likert, 4 konstruk | Tutorial B1–B7 |
| **CVI Example** | 12 butir yang dinilai oleh 6 pakar | Tutorial C1 |
| **Time Series Example** | 60 bulan kunjungan konseling | Tutorial C2 |

### A. Dataset eksperimen (File → Load Sample Data → Experiment Example)

**A1. Statistik deskriptif.** *Descriptives & Crosstabs* → pilih `prejudice_pre`, `prejudice_post`, `contact_quality_post` → **Generate Descriptives** → **Run**. Pastikan rerata masing-masing sekitar 4,0, 4,0, dan 4,5, serta `contact_quality_post` memiliki dua data yang hilang per seratus kasus (sekitar 2%).

**A2. Uji-t sampel independen.** *Compare Means* → **Independent Samples**, *Parametric* → Dependent = `contact_quality_post`, Grouping = `condition` → **Run Comparison**.
*Hasil yang diharapkan:* Contact M = 5.06, SD = 0.84 (*n* = 147); Control M = 3.93, SD = 0.95 (*n* = 150); *t*(295) = 10.93, *p* < .001, *d* Cohen = 1.27 (ukuran efek yang sangat besar). Uji Levene tidak signifikan (*p* = .207), sehingga uji-*t* Student klasik yang digunakan.

**A3. Uji-t sampel berpasangan, dan mengapa subkelompok penting.** *Compare Means* → **Paired Samples** → `prejudice_pre` vs `prejudice_post` untuk **semua** partisipan: *t* ≈ 1.03, *p* = .31, *d* ≈ 0.06 — tidak ada perubahan secara keseluruhan. Kedua kondisi bergerak ke arah yang berlawanan, sehingga rerata keseluruhan menyembunyikan efeknya. Sekarang buka *Data Management*, gunakan **Remove Cases** untuk kasus dengan `condition == Control`, lalu ulangi analisis: pada kelompok Contact, *t*(149) ≈ 3.07, *p* = .003 (prasangka turun dari sekitar 3.96 menjadi 3.78). Tekan **↩ Undo** untuk mengembalikan baris yang telah dihapus.

**A4. ANOVA satu arah.** *Analysis of Variance* → Dependent = `cooperation_post`, Fixed Factor = `condition` → **Run**. *Hasil yang diharapkan:* *F*(1, 290) = 24.2, *p* < .001, η² parsial ≈ .08 (kelompok Contact lebih kooperatif). Kemudian gunakan `age` sebagai variabel terikat dan `gender` (tiga kelompok) sebagai faktor untuk melihat **hasil nol** dengan uji post hoc: *F* = 0.24, *p* = .79.

**A5. ANCOVA.** Dependent = `prejudice_post`, Fixed Factor = `condition`, **Covariate** (kovariat) = `prejudice_pre`. *Hasil yang diharapkan:* efek kondisi tetap signifikan setelah prasangka pra-tes dikendalikan, *F*(1, 297) ≈ 21.6, *p* < .001, dan pra-tes merupakan kovariat yang sangat kuat (*F* ≈ 199).

**A6. ANOVA pengukuran berulang.** Pertama, pertahankan hanya kelompok Contact (A3). *Analysis of Variance* → **Repeated Measures** → pilih `prejudice_pre`, `prejudice_post`, `prejudice_followup` dengan urutan tersebut → **Repeated-Measures ANOVA** → **Run**.
*Hasil yang diharapkan:* *F*(2, 286) ≈ 22.2, *p* < .001; *W* Mauchly = .86 (*p* < .001, sehingga asumsi sferisitas **dilanggar**) dan ε Greenhouse–Geisser = .87 (nilai *p* terkoreksi tetap < .001). Rerata: 3.96 → 3.78 → 4.13: prasangka menurun setelah kontak, lalu **kembali naik** pada tindak lanjut. (*N* = 144 partisipan dengan data lengkap pada ketiga waktu pengukuran.)

**A7. Regresi hierarkis.** *Regression* → **Linear Regression (OLS)**, Dependent = `prejudice_post`, **Block 1** = `prejudice_pre`, **Block 2** = `contact_quality_post` dan `intergroup_anxiety_post` → **Run Regression**.
*Hasil yang diharapkan:* *R*² Blok 1 = .396; penambahan Blok 2 menghasilkan *R*² = .563, Δ*R*² = .167, *F* change(2, 289) = 55.4, *p* < .001. VIF terbesar adalah 1.30, sehingga tidak ada masalah kolinearitas.

**A8. Mediasi.** *Mediation Analysis* → X = `condition_code`, M = `contact_quality_post`, Y = `prejudice_post` → **Run** dengan sedikitnya 2.000 resampel bootstrap.
*Hasil yang diharapkan:* *a* = 1.14 (*p* < .001); *b* = −0.36 (*p* < .001); efek total *c* = −0.37 (*p* < .001); efek langsung *c′* = 0.04 (*p* = .71); **efek tidak langsung *a × b* ≈ −0.41 dengan interval kepercayaan bootstrap yang tidak mencakup nol**. Pola ini konsisten dengan *mediasi penuh*: kontak menurunkan prasangka melalui peningkatan kualitas kontak. (Eksperimen ini dilakukan secara acak, yang mendukung tafsir kausal untuk X→M; hubungan M→Y tidak diacak.)

**A9. Grafik moderasi.** *Data Visualization* → **Moderation Chart** → X = `contact_quality_post`, Y = `prejudice_post`, Moderator = `group_identification_pre` → **Generate Graph**. *Hasil yang diharapkan:* kemiringan negatif kualitas kontak terhadap prasangka lebih curam pada partisipan dengan identifikasi kelompok yang tinggi: interaksi *b* = −0.15, *p* = .002; kemiringan sederhana ≈ −0.21 pada −1 SD, −0.33 pada rerata, dan −0.45 pada +1 SD (lihat Gambar 6.5).

**A9b. Korelasi.** *Correlation* → pilih variabel `…_pre` (`prejudice_pre`, `contact_quality_pre`, `intergroup_anxiety_pre`, `cooperation_pre`, `group_identification_pre`) → **Pearson**, listwise. *Hasil yang diharapkan:* prasangka dan kecemasan berkorelasi positif (*r* = .45), sedangkan prasangka dan kualitas kontak sebelumnya berkorelasi negatif (*r* = −.31).

**A10. Profil laten dan pertumbuhan.** *Cluster & Profile Analysis* → pilih keempat variabel pasca-tes → **Latent Profile Analysis**, *k* = 2 → biarkan struktur kovarians pada **EEI**, centang *Also compare all six covariance structures* → **Run**: modul ini menghasilkan dua kelas (sekitar 56% / 44%), tetapi diagnostiknya mengingatkan Anda agar tidak menafsirkannya secara berlebihan: entropi rendah (≈ .67), BIC hampir tidak berubah dari *k* = 2 hingga 4, dan `mclust` pun lebih memilih satu kelas saja untuk keempat variabel ini. Data dibangkitkan dari tiga kondisi eksperimen, bukan dari kelas laten, sehingga ini menjadi pelajaran yang berguna untuk *tidak* membaca struktur dalam solusi campuran (coba **VVV** dan amati munculnya kelas pencilan yang sangat kecil). *Forecasting* → **Latent Growth Curve Modeling** → pilih `prejudice_pre`, `prejudice_post`, `prejudice_followup` → **Run Model** untuk melihat intersep dan kemiringan rata-rata, lintasan individual, serta indeks kecocokan model (χ², CFI, RMSEA, SRMR, AIC, BIC).

**A11. Model campuran.** *Mixed Models (Multilevel)* → **Wide** → pilih `prejudice_pre`, `prejudice_post`, `prejudice_followup`; Predictors = `condition`; Interactions = **All two-way interactions** → **Run**. *Hasil yang diharapkan:* 879 pengamatan dari 300 orang; Time × condition *F*(2, 577.6) = 13.84, *p* < .001; ICC = .70.

**A12. Imputasi ganda.** *Multiple Imputation* → pilih `prejudice_pre`, `contact_quality_post`, `intergroup_anxiety_post`, `cooperation_post`; Dependent = `prejudice_post`; Predictors = `prejudice_pre` dan `contact_quality_post` → **Run**. Bandingkan estimasi gabungan dengan kasus lengkap: data yang hilang di sini sedikit, sehingga hasilnya hampir sama.

### B. Dataset survei (File → Load Sample Data → Survey Example)

**B1. Skor balik terlebih dahulu.** Butir `si5` bernada kebalikan. *Data Management* → **Reverse-Score Variables** → pilih `si5`, Min = 1, Max = 5 → **Reverse Selected** (biarkan *Create as new variable* tetap tercentang dan gunakan nama `si5` yang baru, atau timpa variabel lama).

**B2. Reliabilitas.** *Item Analysis & CVI* → pilih `si1`–`si5` → **Run Item Analysis**. *Hasil yang diharapkan:* α ≈ .75 untuk Social Identity dengan `si5` yang telah diskor balik. Jalankan ulang **tanpa** membalik `si5` untuk melihat dampak buruknya: α turun menjadi sekitar .40, dan `si5` memiliki korelasi butir-sisa yang negatif. Ulangi untuk skala lainnya: Intergroup Contact (`ic1`–`ic4`) α ≈ .80, Prejudice (`pr1`–`pr3`) α ≈ .74, Wellbeing (`wb1`–`wb3`) α ≈ .67 (dapat diterima, tetapi kurang tinggi).

**B3. Analisis faktor eksploratori.** *Exploratory (EFA)* → pilih ke-15 butir → Number of Factors = 4 (atau 0 untuk aturan Kaiser), **minres**, **oblimin** → **Run EFA**. *Hasil yang diharapkan:* KMO = .77, uji Bartlett signifikan (χ²(105) ≈ 801, *p* < .001), empat nilai eigen di atas 1 (3.48, 2.56, 1.57, 1.31), dan pola empat faktor yang jelas serta sesuai dengan skala yang dimaksudkan.

**B4. Analisis faktor konfirmatori.** *Confirmatory (CFA)* → masukkan model berikut:

```
SI =~ si1 + si2 + si3 + si4 + si5
IC =~ ic1 + ic2 + ic3 + ic4
PR =~ pr1 + pr2 + pr3
WB =~ wb1 + wb2 + wb3
```

→ **ML**, *Standardised*, **Listwise** → **Run CFA**. *Hasil yang diharapkan* (*N* = 207 kasus lengkap): χ²(84) = 84.04, *p* = .48; CFI = 1.00, TLI = 1.00, RMSEA = .002, SRMR = .043. (Kecocokan sebaik ini lazim terjadi pada data yang disimulasikan persis dari model tersebut; data nyata jarang cocok sebaik ini.) Selanjutnya coba **FIML**: model kini menggunakan seluruh 250 partisipan dan tetap melaporkan semua indeks kecocokan (dengan struktur rerata, sehingga AIC/BIC dan jumlah parameter menjadi lebih besar). Coba juga **MLR** dan **Raw data**, lalu bandingkan galat baku dan muatan faktor yang tidak terstandar.
Perhatikan peringatan bahwa 17% baris hilang pada penghapusan listwise: dengan 15 butir dan sekitar 1% data hilang per butir, banyak partisipan melewatkan setidaknya satu jawaban. Inilah alasan FIML berguna.

**B5. SEM.** *SEM (Graph & Syntax)* → *Syntax & Results*:

```
SI =~ si1 + si2 + si3 + si4 + si5
IC =~ ic1 + ic2 + ic3 + ic4
PR =~ pr1 + pr2 + pr3
WB =~ wb1 + wb2 + wb3
PR ~ IC + SI
WB ~ IC + PR
```

→ **Estimate Structural Model**. *Hasil yang diharapkan* (jalur terstandar, *N* = 207): kontak antarkelompok memprediksi **prasangka yang lebih rendah** (β ≈ −.49, *p* < .001); identitas sosial memprediksi prasangka yang sedikit **lebih tinggi** (β ≈ .25, *p* ≈ .01); kontak antarkelompok memprediksi kesejahteraan yang lebih tinggi (β ≈ .24, *p* ≈ .02); prasangka memprediksi kesejahteraan yang lebih rendah, dengan efek yang lebih lemah dan tepat berada di batas signifikansi (β ≈ −.21, *p* ≈ .05). Ini menjadi pengingat yang berguna bahwa jalur dengan *p* mendekati .05 sebaiknya dilaporkan bersama interval kepercayaannya dan ditafsirkan dengan hati-hati.

**B6. Jaringan.** *Network Analysis* → pilih ke-15 butir → **EBICglasso**, **Spearman** → **Run**. *Hasil yang diharapkan:* sekitar 31 dari 105 sisi (edge) yang mungkin (30%) dan **empat komunitas** (Q ≈ .64) yang sesuai dengan keempat skala. Coba **Define Subscales & Colours…** untuk mewarnai simpul (node) berdasarkan skala Anda sendiri dan **Save 300 DPI** untuk membuat gambar. Centang **Bootstrap** (100 sampel) dan baca **CS-coefficients**.

**B7. Korelasi Bayesian dan CATPCA.** Pertama, hitung skor skala: *Data Management* → pilih `si1`–`si5` → beri nama `SI_mean` → **Mean** (demikian pula untuk `IC_mean`, `PR_mean`, `WB_mean`; ingat bahwa `si5` harus diskor balik terlebih dahulu). Kemudian *Bayesian Analysis* → **Pearson correlation**. Untuk `SI_mean` dan `WB_mean` (*r* sampel ≈ .05) Anda akan menemukan **bukti untuk hipotesis nol**: BF₀₁ ≈ 9.4 (BF₁₀ ≈ 0.11), bukti moderat bahwa keduanya tidak berhubungan. Untuk `IC_mean` dan `PR_mean` (*r* sampel ≈ −.33) bukti adanya hubungan sangat kuat (BF₁₀ di atas 100.000). Ubah lebar stretched-beta κ untuk melihat bagaimana faktor Bayes bereaksi terhadap prior. *Categorical PCA* → pilih ke-15 butir, 3 komponen, untuk melihat struktur komponen dan biplot.

**B8. CFA ordinal.** Gunakan model dari B4 dengan **Estimator → WLSMV**. *Hasil yang diharapkan* (*N* = 207): muatannya sedikit lebih tinggi daripada dengan ML, dan halaman hasil menampilkan ambang setiap butir. Bandingkan indeks kecocokan terskala dengan hasil ML.

**B9. Invariansi pengukuran.** Gunakan dua baris pertama model dari B4 (`SI` dan `IC`), **MLR**, dan `gender` sebagai **Grouping variable**. Enam partisipan non-biner terlalu sedikit untuk menjadi kelompok tersendiri; halaman hasil menyebutkan bahwa mereka dikeluarkan. Tentukan tingkat mana yang didukung sebelum membandingkan rata-rata faktor.

### C. Dataset tambahan

**C1. Validitas isi.** *Item Analysis & CVI* → alat CVI → pilih `expert1`–`expert6`, atur ambang batas pada **2.5** → **Calculate I-CVI**. *Hasil yang diharapkan:* butir 1–6, 8, dan 9 mencapai I-CVI = 1.00 dan butir 7 mencapai .83 (semuanya dapat diterima untuk enam pakar, yang patokan umumnya I-CVI ≥ .78); butir 10, 11, dan 12 memiliki I-CVI sebesar .33, .50, dan .33 dan sebaiknya direvisi atau dibuang. S-CVI/Ave = .83 (di bawah patokan .90 karena ketiga butir tersebut); S-CVI/UA = .67.

**C2. Prakiraan.** *Forecasting* → **Exponential Smoothing** → Time = `month`, Target = `counselling_visits`, Periods = 12 → **Run Model**. Deret ini naik dengan siklus tahunan; model yang dicocokkan adalah tren linear Holt dan **tidak** memodelkan siklus musiman, jadi periksalah grafiknya: prakiraan mengikuti tren tetapi tidak mengikuti puncak musiman. Ini adalah pelajaran khas tentang mengapa musiman perlu dimodelkan bila pengaruhnya kuat.

**C3. Daya statistik.** *Power Analysis* → **Independent Samples t-test**, **A Priori**, dua arah, *d* = 0.5, α = .05, daya = .80 → *Hasil yang diharapkan:* **64 partisipan per kelompok (128 secara total)**. Ubah *d* menjadi 0.3 untuk melihat betapa cepat ukuran sampel yang dibutuhkan bertambah (176 per kelompok, 352 secara total).

---

## 28. Pemecahan masalah & FAQ

**Aplikasi tidak mau dimulai / jendela tidak pernah muncul.**
Tunggulah hingga 30 detik pada saat pertama kali dijalankan. Di Windows, pastikan Anda telah mengklik *More info → Run anyway* pada SmartScreen; di macOS, gunakan *klik kanan → Open* untuk pertama kali. Jika Anda menjalankannya dari kode sumber, periksa bahwa Python berversi 3.11 atau 3.12 dan bahwa `pip install -r requirements.txt` selesai tanpa galat.

**"Missing dependency: please run pip install …" (saat dijalankan dari kode sumber).**
Pasang paket yang disebutkan pada lingkungan Python yang sama dengan yang Anda gunakan untuk memulai PsyStat (`pip install <name>`), lalu mulai ulang aplikasi. Unduhan berkemas (packaged) sudah menyertakan semua dependensi.

**File CSV saya terbuka dengan semua variabel dalam satu kolom / muncul karakter aneh.**
File tersebut mungkin menggunakan titik koma atau pengodean (encoding) yang berbeda. Bukalah di Excel dan simpan sebagai *CSV UTF-8*, atau ekspor ulang dari program asalnya.

**Variabel numerik diperlakukan sebagai teks.**
Kemungkinan variabel tersebut berisi isian non-numerik (misalnya "N/A" atau spasi). Buka tab Dataset, perbaiki atau kosongkan sel yang bermasalah, atau gunakan **Duplicate & Convert Variable → Force to Numeric**.

**Analisis menampilkan pesan "not enough complete cases".**
Penghapusan listwise membuang terlalu banyak baris. Periksa kolom *Missing Values* pada Variable Info, hapus variabel yang sebagian besar kosong, gunakan FIML pada CFA/SEM, atau gunakan **Multiple Imputation** (Bab 24).

**CFA/SEM menampilkan peringatan tentang data ordinal.**
Butir Likert dengan lima kategori atau kurang bersifat ordinal. Hasil ML/MLR hanyalah pendekatan. Pada CFA, pilih estimator **WLSMV** (Bagian 18.5).

**Analisis menyatakan bahwa suatu variabel "has no variation" atau "needs at least … complete cases".**
Setiap nilai variabel tersebut identik pada baris-baris yang dianalisis (atau baris yang tersisa terlalu sedikit). Hapus variabel tersebut, atau periksa kolom *Missing Values* pada Variable Info. PsyStat menolak model semacam itu daripada menampilkan angka yang tidak bermakna.

**File CSV berpemisah titik koma saya menampilkan angka sebagai teks.**
File yang disimpan Excel di banyak pengaturan regional Eropa menggunakan `;` di antara bidang dan `,` sebagai tanda desimal. PsyStat mendeteksi hal ini secara otomatis; jika suatu kolom masih berupa teks, periksa adanya karakter nyasar di dalam file. Ekstensi huruf besar (`DATA.CSV`) serta file `.tsv`/`.txt` didukung.

**Solusi campuran (profil) memiliki kelas yang sangat kecil atau jumlah "reproduced" yang rendah.**
Lihat Bab 15: pilih struktur kovarians yang lebih terbatas (EEI, EEE) atau jumlah kelas yang lebih sedikit.

**Plot jaringan terpotong atau terlalu kecil.**
Gunakan roda gulir (Ctrl + roda untuk memperbesar), tombol **Fit**, atau **⤢ Open in Window** untuk tampilan yang lebih besar. Perkecil **Node size** bila variabelnya banyak.

**EBICglasso menyatakan bahwa scikit-learn diperlukan.**
Pasang paket tersebut (`pip install scikit-learn`) bila menjalankan dari kode sumber. Unduhan berkemas sudah menyertakannya.

**Hasil sedikit berbeda dari SPSS / R / JASP.**
Perbedaan pada desimal terakhir hanyalah pembulatan. Perbedaan yang lebih besar biasanya berasal dari pengaturan bawaan yang berbeda (uji-*t* Welch versus Student, penghapusan listwise versus FIML, `fixed.x` pada SEM, struktur kovarians atau nilai awal pada model campuran, `minres` versus `pa` pada analisis faktor). Rutin estimasi PsyStat telah diperiksa terhadap R (`lavaan`, `psych`, `mclust`, `emmeans`, `glmnet`, `forecast`, `qgraph`, `BayesFactor`, `pwr`, dan lainnya) pada dataset nyata; lihat `docs/VALIDATION.md`. Periksa *Note* di bawah setiap tabel untuk mengetahui metode yang persis digunakan. Jika perbedaannya besar, mohon laporkan (lihat di bawah).

**Bagaimana cara melaporkan masalah?**
Buka isu (issue) di <https://github.com/terysetn02-source/psystat/issues> dan sertakan: sistem operasi serta versi PsyStat Anda (Help → About), apa yang Anda lakukan, apa yang Anda harapkan, apa yang terjadi, dan (jika memungkinkan) dataset contoh kecil dengan informasi identitas yang sudah dihapus. Jangan pernah mengunggah data partisipan yang sebenarnya.

**Apakah data saya dikirim ke tempat lain?**
Tidak. PsyStat berjalan sepenuhnya di komputer Anda dan tidak mengunggah data maupun memerlukan koneksi internet.

---
## 29. Catatan statistik, keterbatasan, dan referensi

### 29.1 Prinsip

* **Tabel melaporkan apa yang dihitung.** Setiap hasil mencantumkan metode yang digunakan dan, bila relevan, cara penanganan data yang hilang (penghapusan listwise, FIML), sehingga analisis dapat direproduksi.
* **Nilai *p* dan ukuran efek.** Laporkan ukuran efek beserta interval kepercayaan di samping nilai *p*. Nilai *p* yang signifikan tidak berarti efeknya besar atau penting.
* **Pengujian berganda.** Ketika banyak uji dijalankan, gunakan opsi koreksi (Correlation, ANOVA post-hoc, Network) atau praregistrasikan analisis Anda.
* **Asumsi.** Periksalah asumsi (tabel dan grafik membantu hal ini), tetapi ingatlah bahwa uji asumsi itu sendiri sensitif terhadap ukuran sampel.

### 29.2 Keterbatasan yang diketahui pada versi ini

* **Mixed models** bersifat linear (variabel hasil numerik) dengan satu variabel pengelompokan: tidak ada efek acak bersilang atau tiga tingkat, tidak ada model campuran logistik, dan tidak ada pilihan struktur kovarians residual.
* **WLSMV** dan **perbandingan kelompok** tersedia di CFA, tidak di SEM, dan tidak dapat digabungkan (tidak ada uji invariansi untuk estimasi ordinal). WLSMV menggunakan kasus lengkap. CFI, TLI, dan RMSEA robust yang dicetak versi baru `lavaan` untuk WLSMV tidak diberikan.
* **Invariansi** diuji untuk satu tingkat secara utuh. Invariansi parsial (membebaskan muatan atau intersep tertentu) memerlukan R.
* **Imputasi ganda** digabungkan dengan regresi linear dan logistik. Untuk analisis lain, simpan data hasil imputasi dan gabungkan hasilnya di program lain. Data berkelompok diimputasi seolah-olah semua kasus independen.
* Model SEM dengan prediktor eksogen teramati memperlakukan prediktor tersebut sebagai acak (`fixed.x = FALSE`); analisis profil laten menawarkan enam struktur kovarians (EII, VII, EEI, VVI, EEE, VVV), tidak keempat belas struktur yang ada pada `mclust`.
* Prakiraan menggunakan penghalusan eksponensial linear Holt tanpa komponen musiman.
* CATPCA tidak memiliki rotasi dan tidak memiliki plot skor objek per kategori; penskalaan ordinal menggunakan regresi monoton tanpa opsi spline.
* Bootstrap jaringan untuk EBICglasso menggunakan jendela parameter penyetelan yang dibatasi demi kecepatan.
* Hasil divalidasi melalui pengujian terhadap implementasi acuan (R) dan simulasi (lihat `docs/VALIDATION.md`); modul Data Management dan modul pembuatan grafik tidak divalidasi secara numerik. Tidak ada perangkat lunak yang bebas dari galat: verifikasilah hasil yang krusial secara independen.

### 29.3 Referensi

Asparouhov, T., & Muthén, B. (2010). *Simple second order chi-square correction* (Mplus technical appendix). Muthén & Muthén.

Barnard, J., & Rubin, D. B. (1999). Small-sample degrees of freedom with multiple imputation. *Biometrika, 86*, 948–955.

Bates, D., Mächler, M., Bolker, B., & Walker, S. (2015). Fitting linear mixed-effects models using lme4. *Journal of Statistical Software, 67*(1), 1–48.

Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery rate. *Journal of the Royal Statistical Society B, 57*, 289–300.

Bentler, P. M. (1990). Comparative fit indexes in structural models. *Psychological Bulletin, 107*, 238–246.

Bernaards, C. A., & Jennrich, R. I. (2005). Gradient projection algorithms and software for arbitrary rotation criteria in factor analysis. *Educational and Psychological Measurement, 65*, 676–696.

Bonett, D. G., & Wright, T. A. (2000). Sample size requirements for estimating Pearson, Kendall and Spearman correlations. *Psychometrika, 65*, 23–28.

Brosseau-Liard, P. E., & Savalei, V. (2014). Adjusting incremental fit indices for nonnormality. *Multivariate Behavioral Research, 49*, 460–470.

Chen, F. F. (2007). Sensitivity of goodness of fit indexes to lack of measurement invariance. *Structural Equation Modeling, 14*, 464–504.

Cheung, G. W., & Rensvold, R. B. (2002). Evaluating goodness-of-fit indexes for testing measurement invariance. *Structural Equation Modeling, 9*, 233–255.

Cohen, J. (1988). *Statistical power analysis for the behavioral sciences* (2nd ed.). Lawrence Erlbaum.

Dallal, G. E., & Wilkinson, L. (1986). An analytic approximation to the distribution of Lilliefors's test statistic for normality. *The American Statistician, 40*, 294–296.

Dunn, O. J. (1964). Multiple comparisons using rank sums. *Technometrics, 6*, 241–252.

Epskamp, S., & Fried, E. I. (2018). A tutorial on regularized partial correlation networks. *Psychological Methods, 23*, 617–634.

Epskamp, S., Borsboom, D., & Fried, E. I. (2018). Estimating psychological networks and their accuracy: A tutorial paper. *Behavior Research Methods, 50*, 195–212.

Feldt, L. S. (1965). The approximate sampling distribution of Kuder–Richardson reliability coefficient twenty. *Psychometrika, 30*, 357–370.

Field, A. (2013). *Discovering statistics using IBM SPSS Statistics* (4th ed.). Sage.

Flora, D. B., & Curran, P. J. (2004). An empirical evaluation of alternative methods of estimation for confirmatory factor analysis with ordinal data. *Psychological Methods, 9*, 466–491.

Fornell, C., & Larcker, D. F. (1981). Evaluating structural equation models with unobservable variables and measurement error. *Journal of Marketing Research, 18*, 39–50.

Foygel, R., & Drton, M. (2010). Extended Bayesian information criteria for Gaussian graphical models. *Advances in Neural Information Processing Systems, 23*, 604–612.

Friedman, J., Hastie, T., & Tibshirani, R. (2008). Sparse inverse covariance estimation with the graphical lasso. *Biostatistics, 9*, 432–441.

Harel, O. (2009). The estimation of R² and adjusted R² in incomplete data sets using multiple imputation. *Journal of Applied Statistics, 36*, 1109–1118.

Hipp, J. R., & Bauer, D. J. (2006). Local solutions in the estimation of growth mixture models. *Psychological Methods, 11*, 36–53.

Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics, 6*, 65–70.

Hu, L., & Bentler, P. M. (1999). Cutoff criteria for fit indexes in covariance structure analysis. *Structural Equation Modeling, 6*, 1–55.

Hyndman, R. J., Koehler, A. B., Ord, J. K., & Snyder, R. D. (2008). *Forecasting with exponential smoothing: The state space approach*. Springer.

Jeffreys, H. (1961). *Theory of probability* (3rd ed.). Oxford University Press.

Johnson, P. C. D. (2014). Extension of Nakagawa & Schielzeth's R²GLMM to random slopes models. *Methods in Ecology and Evolution, 5*, 944–946.

Kass, R. E., & Raftery, A. E. (1995). Bayes factors. *Journal of the American Statistical Association, 90*, 773–795.

Kerby, D. S. (2014). The simple difference formula: An approach to teaching nonparametric correlation. *Comprehensive Psychology, 3*, Article 11.IT.3.1.

Kim, S. (2015). ppcor: An R package for a fast calculation to semi-partial correlation coefficients. *Communications for Statistical Applications and Methods, 22*, 665–674.

Kline, R. B. (2016). *Principles and practice of structural equation modeling* (4th ed.). Guilford Press.

Kuznetsova, A., Brockhoff, P. B., & Christensen, R. H. B. (2017). lmerTest package: Tests in linear mixed effects models. *Journal of Statistical Software, 82*(13), 1–26.

Li, K. H., Raghunathan, T. E., & Rubin, D. B. (1991). Large-sample significance levels from multiply imputed data using moment-based statistics and an F reference distribution. *Journal of the American Statistical Association, 86*, 1065–1073.

Liang, F., Paulo, R., Molina, G., Clyde, M. A., & Berger, J. O. (2008). Mixtures of *g* priors for Bayesian variable selection. *Journal of the American Statistical Association, 103*, 410–423.

Ly, A., Verhagen, J., & Wagenmakers, E.-J. (2016). Harold Jeffreys's default Bayes factor hypothesis tests. *Journal of Mathematical Psychology, 72*, 19–32.

Lynn, M. R. (1986). Determination and quantification of content validity. *Nursing Research, 35*, 382–385.

Maas, C. J. M., & Hox, J. J. (2005). Sufficient sample sizes for multilevel modeling. *Methodology, 1*, 86–92.

Meulman, J. J., Van der Kooij, A. J., & Heiser, W. J. (2004). Principal components analysis with nonlinear optimal scaling transformations for ordinal and nominal data. In D. Kaplan (Ed.), *The Sage handbook of quantitative methodology for the social sciences* (pp. 49–70). Sage.

Nakagawa, S., & Schielzeth, H. (2013). A general and simple method for obtaining R² from generalized linear mixed-effects models. *Methods in Ecology and Evolution, 4*, 133–142.

Polit, D. F., & Beck, C. T. (2006). The content validity index: Are you sure you know what's being reported? *Research in Nursing & Health, 29*, 489–497.

Polit, D. F., Beck, C. T., & Owen, S. V. (2007). Is the CVI an acceptable indicator of content validity? Appraisal and recommendations. *Research in Nursing & Health, 30*, 459–467.

Preacher, K. J., & Hayes, A. F. (2008). Asymptotic and resampling strategies for assessing and comparing indirect effects in multiple mediator models. *Behavior Research Methods, 40*, 879–891.

Raftery, A. E. (1995). Bayesian model selection in social research. *Sociological Methodology, 25*, 111–163.

Reiter, J. P. (2007). Small-sample degrees of freedom for multi-component significance tests with multiple imputation for missing data. *Biometrika, 94*, 502–508.

Rosenberg, J. M., Beymer, P. N., Anderson, D. J., van Lissa, C. J., & Schmidt, J. A. (2018). tidyLPA: An R package to easily carry out latent profile analysis (LPA) using open-source or commercial software. *Journal of Open Source Software, 3*(30), 978.

Rouder, J. N., Morey, R. D., Speckman, P. L., & Province, J. M. (2012). Default Bayes factors for ANOVA designs. *Journal of Mathematical Psychology, 56*, 356–374.

Rouder, J. N., Speckman, P. L., Sun, D., Morey, R. D., & Iverson, G. (2009). Bayesian t tests for accepting and rejecting the null hypothesis. *Psychonomic Bulletin & Review, 16*, 225–237.

Rubin, D. B. (1981). The Bayesian bootstrap. *The Annals of Statistics, 9*, 130–134.

Rubin, D. B. (1987). *Multiple imputation for nonresponse in surveys*. Wiley.

Satorra, A., & Bentler, P. M. (1994). Corrections to test statistics and standard errors in covariance structure analysis. In A. von Eye & C. C. Clogg (Eds.), *Latent variables analysis* (pp. 399–419). Sage.

Satorra, A., & Bentler, P. M. (2001). A scaled difference chi-square test statistic for moment structure analysis. *Psychometrika, 66*, 507–514.

van Buuren, S., & Groothuis-Oudshoorn, K. (2011). mice: Multivariate imputation by chained equations in R. *Journal of Statistical Software, 45*(3), 1–67.

van Doorn, J., van den Bergh, D., Böhm, U., et al. (2021). The JASP guidelines for conducting and reporting a Bayesian analysis. *Psychonomic Bulletin & Review, 28*, 813–826.

Wagenmakers, E.-J. (2007). A practical solution to the pervasive problems of *p* values. *Psychonomic Bulletin & Review, 14*, 779–804.

West, S. G., Finch, J. F., & Curran, P. J. (1995). Structural equation models with nonnormal variables. In R. H. Hoyle (Ed.), *Structural equation modeling* (pp. 56–75). Sage.

White, I. R., Royston, P., & Wood, A. M. (2011). Multiple imputation using chained equations: Issues and guidance for practice. *Statistics in Medicine, 30*, 377–399.

Xia, Y., & Yang, Y. (2019). RMSEA, CFI, and TLI in structural equation modeling with ordered categorical data: The story they tell depends on the estimation methods. *Behavior Research Methods, 51*, 409–428.

Yuan, K.-H., & Bentler, P. M. (2000). Three likelihood-based methods for mean and covariance structure analysis with nonnormal missing data. *Sociological Methodology, 30*, 165–200.

Zhang, X., & Savalei, V. (2023). Examining the effect of missing data on RMSEA and CFI under normal theory full-information maximum likelihood. *Structural Equation Modeling*.

---

## 30. Cara mengutip PsyStat

Jika Anda menggunakan PsyStat dalam karya yang dipublikasikan, kutiplah PsyStat, dan kutip pula metode statistik yang Anda gunakan.

> Setiawan, T. (2026). *PsyStat: A statistical analysis application for psychology and the social sciences* (Version 2.1.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.21702055

Berkas sitasi yang dapat dibaca mesin (`CITATION.cff`) disertakan dalam repositori; GitHub menampilkan tombol **"Cite this repository"** berdasarkan berkas tersebut.

### Penggunaan AI

PsyStat digagas, dirancang, dan dikembangkan oleh Tery Setiawan. Asisten AI (Claude, Anthropic) digunakan untuk peninjauan kode, perbaikan bug, fitur tambahan, pengujian, dan dokumentasi. Penulis telah meninjau semua perubahan dan bertanggung jawab penuh atas perangkat lunak ini.

PsyStat dirilis di bawah **MIT License**. Aplikasi ini dibangun di atas proyek sumber terbuka NumPy, pandas, SciPy, statsmodels, scikit-learn, matplotlib, pingouin, semopy, networkx, dan Qt (PyQt6), masing-masing dengan lisensinya sendiri.
