# NeuroSeg 3D — 3B Çok Sekanslı Beyin MR Tümör Segmentasyonu ve İnteraktif 3B Sunum Platformu

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-3D%20Deep%20Learning-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![MONAI](https://img.shields.io/badge/MONAI-3D%20Residual%20U--Net-00A8E8?style=flat-square)](https://monai.io/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Three.js](https://img.shields.io/badge/Three.js-WebGL%203D-000000?style=flat-square&logo=threedotjs&logoColor=white)](https://threejs.org/)
[![BraTS 2021](https://img.shields.io/badge/Dataset-BraTS%202021-183A63?style=flat-square)](https://www.synapse.org/brats)
[![Mean Dice](https://img.shields.io/badge/Val%20Mean%20Dice-0.8745-10B981?style=flat-square)](#5-eğitim-süreci-ve-bağımsız-test-performansı)
[![License: MIT](https://img.shields.io/badge/License-MIT-C87D32?style=flat-square)](LICENSE)

> **BraTS 2021** veri seti üzerinde eğitilmiş **3B Residual U-Net** (19.22M parametre) ile çok sekanslı beyin MR hacimlerinden otomatik tümör alt bölge segmentasyonu, milimetrik hacim/boyut analizi ve **FastAPI + Three.js** tabanlı tam ekran interaktif 3B web sunum/laboratuvar platformu.

<p align="center">
  <img src="assets/mri_slice_sweep.gif" alt="BraTS2021_01374 3B U-Net Aksiyal MR Kesit Taraması" width="88%" />
</p>

<p align="center">
  <img src="assets/3d_brain_turntable.gif" alt="BraTS2021_01374 360 Derece Şeffaf 3B Beyin ve Parlayan Tümör Katmanları" width="66%" />
</p>

---

## 1. Proje Özeti ve Temel Özellikler

Nöroradyoloji pratiğinde bir beyin tümörünün 3 boyutlu olarak (yaklaşık **155 aksiyal kesit** boyunca) ödem, nekrotik çekirdek ve kontrast tutan aktif doku sınırlarına ayrıştırılması uzman bir radyolog için vaka başına **45–90 dakika** sürebilmektedir. **NeuroSeg 3D**, bu süreci NVIDIA GPU üzerinde **~3.6 saniyeye** (CPU destekli otomatik yedekleme ile) indirerek hem nicel hacim ölçümü (`mL`) hem de etkileşimli 3B görselleştirme sunar.

### Platformun İki Ana Gücü
* **10 Slaytlık Klavye Kontrollü İnteraktif Akademik Sunum:** Klinik MR fiziği (Kan-Beyin Bariyeri & Gadolinyum), 4 vs. 5 dosya ayrımı, interaktif MR sekans rehberi, 3B U-Net mimarisi, 50 epoch canlı öğrenme grafikleri, 189 hasta test istatistikleri ve Doktor Maskesi vs. Model Fark Analizi.
* **Canlı 3B WebGL Tümör Laboratuvarı & 2B Aksiyal Kesit İnceleyici:** Hazır görülmemiş test hastaları veya kullanıcının yüklediği 4 `.nii.gz` sekansı üzerinde canlı 3B U-Net çıkarımı, `Marching Cubes` ile ortak merkezli `.glb` üretimi, şeffaf cam beyin içinde nabız gibi parlayan tümör katmanları ve senkronize 2B kesit inceleyici.

---

## 2. Klinik Arka Plan: Çok Sekanslı Beyin MR ve 4 vs. 5 Dosya Mantığı

### MR Öncesi Hazırlık ve Kan-Beyin Bariyeri (BBB)
Çekim öncesinde böbrek fonksiyonları (`eGFR / kreatinin`) kontrol edildikten sonra hastaya damar yolundan paramanyetik **Gadolinyum bazlı kontrast madde (GBCA)** uygulanır. Sağlıklı beyin damarlarındaki sıkı **Kan-Beyin Bariyeri (Blood-Brain Barrier — BBB)** kontrast maddenin dokuya geçmesini engellerken, tümörün oluşturduğu geçirgen yeni damarlar (*anjiyogenez*) Gadolinyumu **aktif tümör çeperine** sızdırarak **T1ce** görüntüsünde parlak bir halka oluşturur.

### MR Sekansları ve Görevleri

| Dosya Uzantısı | Sekans | Biyofiziksel Özellik | Klinik / Segmentasyon Rolü |
| :--- | :--- | :--- | :--- |
| `_flair.nii.gz` | **FLAIR** | Beyin-omurilik sıvısı (BOS) baskılanmış T2 | Normal sıvı kararırken yalnızca tümör kaynaklı **Ödem (ED)** parlar; **WT** sınırının birincil kaynağıdır. |
| `_t1ce.nii.gz` | **T1ce** | Gadolinyum kontrastlı T1 | Bariyerin bozulduğu **Aktif Tümör (ET)** halkasını parlak, damarsız **Nekrotik Çekirdeği (NCR)** koyu gösterir. |
| `_t1.nii.gz` | **T1** | Kontrastsız anatomik MR | Gri/beyaz cevher sınırlarını, yapısal kitle etkisini ve orta hat kaymasını net gösterir. |
| `_t2.nii.gz` | **T2** | Sıvı hassas sekans | Ödem, kist ve BOS gibi su içeriği yüksek dokuları parlak göstererek kaba lezyon yayılımını destekler. |
| `_seg.nii.gz` | **SEG** | Uzman etiketi / Model çıktısı | Voksel sınıfları: `0: Arka Plan`, `1: NCR`, `2: ED`, `4→3: ET`. |

> **Kritik Ayrım — Eğitimde 5 Dosya, Canlı Tahminde Yalnızca 4 Dosya:**
> * **Eğitim & Test Ölçümü (5 Dosya):** `FLAIR + T1ce + T1 + T2` (4 girdi) + `_seg.nii.gz` (5. dosya — doktorun elle çizdiği cevap anahtarı / *Ground Truth*).
> * **Canlı Tahmin / Klinik Kullanım (4 Dosya):** Modele **yalnızca 4 ham MR sekansı** verilir; `_seg.nii.gz` kesinlikle modele verilmez. 3B Residual U-Net o 5. dosyayı sıfırdan kendisi üretir.

### BraTS Klinik Alt Bölge Formülleri
* **WT (Whole Tumor — Tüm Tümör):** `ED + NCR + ET` *(Yeşil — Cerrahi/radyoterapi dış sınırı)*
* **TC (Tumor Core — Tümör Çekirdeği):** `NCR + ET` *(Kırmızı — Esas rezeksiyon çekirdeği)*
* **ET (Enhancing Tumor — Aktif Tümör):** `ET` *(Sarı/Amber — Kontrast tutan agresif doku)*

---

## 3. Veri Seti Protokolü ve 3B Residual U-Net Mimarisi

* **Veri Seti:** BraTS 2021 (RSNA-ASNR-MICCAI) — **1.251** etiketli hasta; veri sızıntısını önlemek için **hasta bazlı %70 / %15 / %15** bölünme (**875 Eğitim / 187 Doğrulama / 189 Bağımsız Test**).
* **Hacim & Çözünürlük:** `240 × 240 × 155`, izotropik `1.0 mm³` (`1.000 voksel = 1.0 mL`).
* **Ön İşleme Hattı (`MONAI Compose`):**
  1. Girdi Kanal Sırası: `[FLAIR, T1ce, T1, T2]`
  2. `Orientationd(axcodes="RAS")` → `CropForegroundd` → `SpatialPadd((128, 128, 128))`
  3. `NormalizeIntensityd(nonzero=True, channel_wise=True)` → `float32`

| Bileşen | Yapılandırma |
| :--- | :--- |
| **Mimari** | MONAI 3B Residual `UNet` (`spatial_dims=3`, `in_channels=4`, `out_channels=3`) |
| **Kanal & Adımlar** | `channels=(32, 64, 128, 256, 512)`, `strides=(2, 2, 2, 2)`, `num_res_units=2` |
| **Normalizasyon & Parametre** | `Norm.INSTANCE` (`InstanceNorm3d`) · **19.22M** parametre |
| **3B Yama (Patch) & Çıkarım** | `128 × 128 × 128` · `sliding_window_inference(overlap=0.5)` |
| **Kayıp & Optimizasyon** | `DiceCELoss(sigmoid=True)` · `AdamW (lr=1e-4)` · `CosineAnnealingLR` |
| **Eğitim Donanımı** | NVIDIA A100 40GB (`bfloat16`), **50 Epoch** |

---

## 4. Eğitim Süreci ve Bağımsız Test Performansı

<p align="center">
  <img src="assets/training_curves.png" alt="50 Epoch Eğitim Kaybı ve Doğrulama Dice Grafikleri" width="96%" />
</p>

### Doğrulama (Validation) vs. Bağımsız Test Seti (189 Görülmemiş Hasta)

| Değerlendirme Kümesi | Ortalama Dice | Medyan Dice | WT Dice | TC Dice | ET Dice |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Doğrulama (Epoch 50 — En İyi)** | **0.8745** | — | **0.9086** | **0.8804** | **0.8346** |
| **Bağımsız Test (189 Hasta)** | **0.8782** | **0.9202** | **0.9120** | **0.8930** | **0.8300** |

* Bağımsız test setindeki 189 hastanın **%63.0'ünde** `Mean Dice ≥ 0.90`, **%87.3'ünde** ise `Mean Dice ≥ 0.80` başarısı elde edilmiştir.

---

## 5. Nitel Analiz: Başarılı ve Zorlu Vakalar

<p align="center">
  <img src="assets/cases_comparison.png" alt="4 Görülmemiş Test Vakası — Doktor Maskesi vs. 3B U-Net Fark Haritası" width="100%" />
</p>

| Test Vakası | Mean Dice | WT / TC / ET | Gerçek vs. Tahmin WT | Teknik Yorum |
| :--- | :---: | :---: | :---: | :--- |
| **`BraTS2021_01374`** | **0.9751** | `0.976 / 0.988 / 0.962` | `140.46 mL` vs `142.20 mL` | Yüksek kontrastlı aktif halka ve keskin ödem sınırı; fark haritası neredeyse tamamen **Yeşil (TP)**. |
| **`BraTS2021_01564`** | **0.9712** | `0.974 / 0.980 / 0.961` | `97.76 mL` vs `98.54 mL` | Geniş çevresel ödem ve net çekirdek/aktif halka ayrımı (+%0.8 hacim farkı). |
| **`BraTS2021_01313`** | **0.9202** | `0.961 / 0.977 / 0.823` | `182.01 mL` vs `173.78 mL` | Medyan performansı temsil eden büyük hacimli karmaşık lezyon. |
| **`BraTS2021_01502`** | **0.4591** | `0.629 / 0.748 / 0.000` | `74.87 mL` vs `41.62 mL` | **Zorlu sınır vakası:** Kontrast tutmayan (`ET = 0.000`) ve FLAIR'da sağlıklı dokuya çok yakın soluk ödem sınırına sahip düşük dereceli vaka. Çekirdek (`TC: 0.748`) büyük ölçüde yakalansa da soluk ödemin bir kısmı kaçırıldığı için fark haritasında **Kırmızı (FN)** alan oluşmuştur. |

---

## 6. İnteraktif Web Uygulaması ve 10 Slaytlık Sunum Mimarisi

* **Backend (`FastAPI`):** `/api/presentation-data`, `/api/demo-patients`, `/api/predict/demo/{patient_id}`, `/api/predict/upload`, `/api/mesh/{analysis_id}` ve `/api/slice/{analysis_id}/{z_index}` uçları. `Marching Cubes` ile üretilen 4 katman (`brain_shell`, `tumor_edema`, `tumor_core`, `tumor_enhancing`) ortak merkezleme ile tek bir `.glb` dosyasına paketlenir ve `cache/` altında saklanır.
* **Frontend (Derlemesiz Saf HTML5 + CSS3 + ES6 + Three.js + Chart.js):** Ekstra Node.js/React derlemesine ihtiyaç duymadan doğrudan FastAPI üzerinden sunulur. Three.js tarafında `MeshPhysicalMaterial` şeffaf cam beyin kabuğu ve `UnrealBloomPass` + sinüs dalgalı nabız animasyonlu aktif tümör katmanları bulunur.

### Sunum Klavye Kısayolları
| Tuş | İşlev |
| :--- | :--- |
| `→` / `PageDown` | Sonraki slayta geç (slider/input odaklıyken devre dışı kalır) |
| `←` / `PageUp` | Önceki slayta geç |
| `G` veya `Esc` | 10 slaytlık **Slayt Haritası** modalını aç / kapat |
| `F` | Tarayıcı **Tam Ekran** modunu aç / kapat |
| `Home` / `End` | İlk slayta (`01 / 10`) veya son slayta (`10 / 10`) atla |

---

## 7. Proje Klasör Yapısı

```text
brain_tumor_3d/
├── assets/                          # README GIF ve karşılaştırma grafikleri
│   ├── mri_slice_sweep.gif
│   ├── 3d_brain_turntable.gif
│   ├── cases_comparison.png
│   └── training_curves.png
├── backend/
│   ├── main.py                      # FastAPI sunucusu ve REST API uçları
│   ├── model_engine.py              # 3B Residual U-Net yükleme, ön işleme & çıkarım
│   ├── mesh_generator.py            # Marching Cubes ile hizalı 3B .glb üreticisi
│   └── slice_renderer.py            # 2B aksiyal kesit (FLAIR/T1ce/Maske) PNG üreticisi
├── frontend/
│   ├── index.html                   # 10 slaytlık sunum + Canlı 3B Laboratuvar arayüzü
│   ├── styles.css                   # Krem/Beyaz akademik tema + Koyu 3B stüdyo kutusu
│   ├── app.js                       # Slayt motoru, Three.js 3B sahne & Chart.js grafikleri
│   └── assets/                      # Slayt 8 Doktor vs. Model karşılaştırma görselleri
├── data/
│   └── model_metadata.json          # Sunum metinleri ve eğitim kilometre taşları
├── scripts/
│   └── generate_readme_assets.py    # GIF ve grafik üretim scripti
├── training_log.csv                 # 50 epoch eğitim/doğrulama logu
├── test_results.csv                 # 189 bağımsız test hastası sonuçları
├── requirements.txt
├── LICENSE
└── README.md
```

---

## 8. Kurulum ve Çalıştırma

### 1. Depoyu Klonlayın ve Sanal Ortamı Kurun
```bash
git clone https://github.com/Furk4n3nes/3d-brain-tumor-segmentation.git
cd 3d-brain-tumor-segmentation

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Model Ağırlığı ve Örnek MR Verilerini Yerleştirin
Büyük boyutları nedeniyle `best_3d_unet.pth` (~74 MB) ve BraTS 2021 `.nii.gz` MR hacimleri doğrudan Git geçmişine dahil edilmemiştir:
1. **Model Ağırlığı:** Bu deponun **GitHub Releases** sayfasından `best_3d_unet.pth` dosyasını indirip proje kök dizinine (`./best_3d_unet.pth`) koyun.
2. **Örnek Test Hastaları (İsteğe Bağlı):** BraTS 2021 hasta klasörlerinizi (her birinde `_flair`, `_t1ce`, `_t1`, `_t2` `.nii.gz` dosyaları olacak şekilde) `./demo_patients/<Hasta_ID>/` altına yerleştirin — veya web arayüzündeki yükleme alanından doğrudan 4 `.nii.gz` dosyasını sürükleyip bırakın.

### 3. Web Uygulamasını Başlatın
```bash
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
Tarayıcınızda açın: **http://127.0.0.1:8000**

### 4. README Görsellerini Yeniden Üretmek İçin
```bash
python scripts/generate_readme_assets.py
```

---

## 9. Tıbbi Sorumluluk Reddi (Disclaimer) ve Lisans

> **UYARI:** Bu yazılım ve derin öğrenme modeli **yalnızca akademik araştırma, eğitim ve görselleştirme amaçlıdır**. Klinik tanı, tedavi planlaması veya cerrahi karar desteği için onaylı bir tıbbi cihaz değildir; uzman hekim değerlendirmesinin yerine geçemez.

### Atıflar
* **BraTS 2021:** Baid et al., *"The RSNA-ASNR-MICCAI BraTS 2021 Benchmark on Brain Tumor Segmentation and Radiogenomic Classification"*, arXiv:2107.02314.
* **MONAI:** Medical Open Network for AI — [monai.io](https://monai.io/).

Bu proje [MIT Lisansı](LICENSE) altında lisanslanmıştır.
