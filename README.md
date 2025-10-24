# 🎯 YOLOv8 Object Detection & Training Suite

<div align="center">

![YOLO](https://img.shields.io/badge/YOLOv8-Ultralytics-blue?style=for-the-badge&logo=yolo&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.8+-yellow?style=for-the-badge&logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.12-green?style=for-the-badge&logo=opencv&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.9-red?style=for-the-badge&logo=pytorch&logoColor=white)

**Solusi lengkap untuk Object Detection menggunakan YOLOv8**

[Fitur](#-fitur) • [Instalasi](#-instalasi) • [Quick Start](#-quick-start) • [Training](#-training-custom-model) • [Dokumentasi](#-dokumentasi-lengkap)

</div>

---

## 📋 Daftar Isi

- [Tentang Project](#-tentang-project)
- [Fitur](#-fitur)
- [Instalasi](#-instalasi)
- [Quick Start](#-quick-start)
- [Labeling Dataset](#-labeling-dataset)
- [Training Custom Model](#-training-custom-model)
- [Struktur Dataset](#-struktur-dataset)
- [Penggunaan Script](#-penggunaan-script)
- [Parameter Training](#-parameter-training)
- [Tips & Tricks](#-tips--tricks)
- [Troubleshooting](#-troubleshooting)
- [Referensi](#-referensi)

---

## 🚀 Tentang Project

Project ini menyediakan **dua script utama** untuk bekerja dengan YOLOv8:

1. **`yolo.py`** - Script untuk deteksi objek menggunakan model pre-trained atau custom
2. **`yolo_train.py`** - Script untuk training model custom dengan dataset sendiri

### Keunggulan Project Ini:

✅ **User-Friendly** - Interface interaktif dengan menu yang mudah dipahami  
✅ **Modular** - Fungsi-fungsi yang terpisah dan mudah dikustomisasi  
✅ **Lengkap** - Dari labeling, training, validasi, hingga testing  
✅ **Dokumentasi Jelas** - Setiap fungsi memiliki dokumentasi lengkap  
✅ **Flexible** - Support gambar, video, dan real-time webcam  

---

## ✨ Fitur

### 🔍 Object Detection (`yolo.py`)

- ✅ Deteksi objek pada gambar
- ✅ Deteksi objek pada video
- ✅ Deteksi real-time dari webcam
- ✅ Visualisasi hasil dengan bounding boxes
- ✅ Export hasil ke file

### 🎓 Model Training (`yolo_train.py`)

- ✅ Setup otomatis struktur dataset
- ✅ Pembuatan file konfigurasi (data.yaml)
- ✅ Training dengan custom dataset
- ✅ Validasi model
- ✅ Testing dengan gambar baru
- ✅ Full pipeline (setup sampai training)
- ✅ Support multiple model sizes (nano - extra large)

---

## 📦 Instalasi

### 1️⃣ Clone Repository

```bash
git clone https://github.com/farinchan/yolo.git
cd yolo
```

### 2️⃣ Buat Virtual Environment (Opsional tapi Direkomendasikan)

```bash
# Windows
python -m venv venv
.\venv\Scripts\activate

# Linux/Mac
python3 -m venv venv
source venv/bin/activate
```

### 3️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

### 4️⃣ Verifikasi Instalasi

```bash
python -c "from ultralytics import YOLO; print('✓ Ultralytics YOLO installed successfully!')"
```

---

## 🎬 Quick Start

### Deteksi Objek Cepat

```bash
# Jalankan script deteksi
python yolo.py

# Pilih mode:
# 1 = Deteksi pada gambar
# 2 = Deteksi pada video
# 3 = Real-time webcam
```

**Contoh Penggunaan:**

```python
from ultralytics import YOLO

# Load model
model = YOLO('yolov8n.pt')

# Deteksi pada gambar
results = model('path/to/image.jpg')

# Lihat hasil
results[0].show()
```

---

## 🏷️ Labeling Dataset

Sebelum training, Anda perlu melabel dataset. Ada beberapa tools yang bisa digunakan:

### 🌟 **Rekomendasi: LabelImg** (Paling Mudah)

#### Instalasi:
```bash
pip install labelImg
```

#### Cara Pakai:
```bash
labelImg
```

**Langkah-langkah:**

1. **Open Dir** → Pilih folder gambar Anda
2. **Change Save Dir** → Pilih folder untuk menyimpan label
3. Klik **"Create RectBox"** (W) untuk menggambar bounding box
4. Pilih class label untuk objek
5. Save (Ctrl+S)
6. Next Image (D) untuk gambar berikutnya

⚠️ **PENTING:** Pilih format **YOLO** di menu **PascalVOC**!

---

### 🎨 Alternatif Tools Labeling:

#### 1. **Roboflow** (Online, AI-Assisted)
- 🌐 Website: [roboflow.com](https://roboflow.com)
- ✅ Auto-labeling dengan AI
- ✅ Data augmentation otomatis
- ✅ Export langsung ke format YOLO
- ✅ Gratis untuk dataset kecil

**Cara Pakai:**
1. Daftar di Roboflow
2. Upload gambar
3. Annotate (bisa pakai auto-labeling)
4. Export → YOLO format
5. Download dan extract ke folder `dataset/`

#### 2. **CVAT** (Computer Vision Annotation Tool)
- 🌐 Website: [cvat.ai](https://www.cvat.ai)
- ✅ Support multi-user
- ✅ Tracking untuk video
- ✅ Semi-automatic annotation

#### 3. **Makesense.ai** (Simple & Browser-based)
- 🌐 Website: [makesense.ai](https://www.makesense.ai)
- ✅ No installation needed
- ✅ Langsung di browser
- ✅ Export YOLO format

---

## 🎓 Training Custom Model

### Pipeline Lengkap

```bash
python yolo_train.py
```

Pilih opsi **6** untuk Full Pipeline, atau ikuti langkah per langkah:

### 📁 Langkah 1: Setup Dataset Structure

```bash
# Pilih opsi 1
python yolo_train.py
# Pilih: 1
```

Ini akan membuat struktur folder:
```
dataset/
├── train/
│   ├── images/
│   └── labels/
├── valid/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

### 📝 Langkah 2: Siapkan Dataset

1. **Copy gambar** ke folder `images/` masing-masing split
2. **Copy label** (.txt) ke folder `labels/` dengan nama yang sama

**Contoh:**
```
train/images/image001.jpg  →  train/labels/image001.txt
train/images/image002.jpg  →  train/labels/image002.txt
```

**Format Label YOLO:**
```txt
<class_id> <x_center> <y_center> <width> <height>
```

Semua nilai **normalized** (0-1):
```txt
0 0.5 0.5 0.3 0.4
1 0.2 0.3 0.15 0.25
```

### ⚙️ Langkah 3: Create Data YAML

```bash
python yolo_train.py
# Pilih: 2
# Path dataset: dataset
# Class names: person,car,dog,cat
```

Ini membuat `dataset/data.yaml`:
```yaml
path: D:\Project python\YOLO\dataset
train: train/images
val: valid/images
test: test/images
nc: 4
names:
  - person
  - car
  - dog
  - cat
```

### 🏋️ Langkah 4: Train Model

```bash
python yolo_train.py
# Pilih: 3
# Path ke data.yaml: [Enter] (otomatis dataset/data.yaml)
# Model size: n (nano) atau s/m/l/x
# Epochs: 100
# Image size: 640
# Batch size: 16
```

**Training akan dimulai!** ⚡

Output:
```
runs/detect/yolo_custom_training/
├── weights/
│   ├── best.pt      ← Model terbaik
│   └── last.pt      ← Model terakhir
├── confusion_matrix.png
├── F1_curve.png
├── P_curve.png
├── R_curve.png
└── results.csv
```

### ✅ Langkah 5: Validate Model

```bash
python yolo_train.py
# Pilih: 4
# Path ke model: [Enter] (otomatis best.pt)
# Path ke data.yaml: [Enter] (otomatis dataset/data.yaml)
```

Output metrics:
- **mAP50** - Mean Average Precision @ IoU 0.5
- **mAP50-95** - mAP dari IoU 0.5 sampai 0.95
- **Precision** - Ketepatan deteksi
- **Recall** - Tingkat deteksi objek

### 🧪 Langkah 6: Test Model

```bash
python yolo_train.py
# Pilih: 5
# Path ke model: [Enter] (otomatis best.pt)
# Path ke gambar test: path/to/test/image.jpg
```

Hasil disimpan di folder `predictions/`

---

## 📊 Struktur Dataset

### Rekomendasi Pembagian Data:

- **Training:** 70-80% (minimal 100 gambar per class)
- **Validation:** 15-20%
- **Testing:** 5-10%

### Contoh Dataset Lengkap:

```
dataset/
├── train/
│   ├── images/
│   │   ├── img_001.jpg (500 files)
│   │   ├── img_002.jpg
│   │   └── ...
│   └── labels/
│       ├── img_001.txt (500 files)
│       ├── img_002.txt
│       └── ...
├── valid/
│   ├── images/ (100 files)
│   └── labels/ (100 files)
├── test/
│   ├── images/ (50 files)
│   └── labels/ (50 files)
└── data.yaml
```

---

## 🎮 Penggunaan Script

### Script 1: `yolo.py` - Object Detection

```bash
python yolo.py
```

**Mode 1: Deteksi Gambar**
```
Enter your choice: 1
Enter image path: test_images/sample.jpg
```
Output: `output/detected_sample.jpg`

**Mode 2: Deteksi Video**
```
Enter your choice: 2
Enter video path: test_videos/sample.mp4
```
Output: `output/video_output.mp4`

**Mode 3: Webcam Real-time**
```
Enter your choice: 3
```
Tekan **'q'** untuk keluar

---

### Script 2: `yolo_train.py` - Training & Testing

**Mode 1: Setup Dataset Structure**
```bash
python yolo_train.py
# Pilih: 1
```

**Mode 2: Create Data YAML**
```bash
python yolo_train.py
# Pilih: 2
```

**Mode 3: Train Model**
```bash
python yolo_train.py
# Pilih: 3
```

**Mode 4: Validate Model**
```bash
python yolo_train.py
# Pilih: 4
```

**Mode 5: Test Model**
```bash
python yolo_train.py
# Pilih: 5
```

**Mode 6: Full Pipeline** (Recommended untuk pemula)
```bash
python yolo_train.py
# Pilih: 6
```

---

## ⚙️ Parameter Training

### Model Sizes

| Model | Size | Speed | mAP | Use Case |
|-------|------|-------|-----|----------|
| **YOLOv8n** | 3.2M | ⚡⚡⚡⚡⚡ | Good | Real-time, Edge devices |
| **YOLOv8s** | 11.2M | ⚡⚡⚡⚡ | Better | Balanced |
| **YOLOv8m** | 25.9M | ⚡⚡⚡ | Great | High accuracy |
| **YOLOv8l** | 43.7M | ⚡⚡ | Excellent | Professional |
| **YOLOv8x** | 68.2M | ⚡ | Best | Maximum accuracy |

### Epochs

- **Small Dataset** (<500 images): 100-150 epochs
- **Medium Dataset** (500-2000): 150-300 epochs
- **Large Dataset** (>2000): 300+ epochs

### Batch Size

Sesuaikan dengan VRAM GPU Anda:

| VRAM | Batch Size | Image Size |
|------|------------|------------|
| 4GB | 8 | 640 |
| 6GB | 12 | 640 |
| 8GB | 16 | 640 |
| 12GB+ | 32+ | 640-1280 |

**CPU Only?** Gunakan batch size 4-8 (akan lebih lambat)

### Image Size

- **640x640** - Standard, recommended
- **1280x1280** - High detail, perlu VRAM lebih besar
- **320x320** - Faster, less detail

---

## 💡 Tips & Tricks

### 🎯 Untuk Dataset Berkualitas:

1. **Variasi Kondisi:**
   - Berbagai pencahayaan (terang, gelap, backlight)
   - Berbagai sudut (depan, samping, atas)
   - Berbagai jarak (dekat, jauh)

2. **Labeling Akurat:**
   - Bounding box pas dengan objek
   - Tidak terlalu ketat, tidak terlalu longgar
   - Konsisten untuk semua gambar

3. **Balance Dataset:**
   - Jumlah sample per class yang seimbang
   - Minimal 100 gambar per class
   - Lebih banyak lebih baik!

### ⚡ Untuk Training Cepat:

1. **Gunakan GPU:**
   ```python
   # Cek GPU tersedia
   import torch
   print(torch.cuda.is_available())
   ```

2. **Data Augmentation:**
   - Sudah otomatis di script training
   - Flip, rotate, scale, color adjustment

3. **Transfer Learning:**
   - Model YOLOv8 sudah pre-trained di COCO dataset
   - Training akan lebih cepat!

### 🎨 Untuk Hasil Optimal:

1. **Monitor Training:**
   - Lihat `results.csv` untuk tracking loss
   - Cek `confusion_matrix.png` untuk class performance
   - Jika loss plateau, stop training

2. **Hyperparameter Tuning:**
   - Coba berbagai learning rate
   - Adjust augmentation parameters
   - Experiment dengan model size

3. **Post-Processing:**
   - Adjust confidence threshold (default: 0.25)
   - Non-Max Suppression (NMS) threshold

---

## 🔧 Troubleshooting

### ❌ Error: "No module named 'ultralytics'"

**Solusi:**
```bash
pip install ultralytics
```

---

### ❌ Error: "CUDA out of memory"

**Solusi:**
1. Reduce batch size:
   ```bash
   # Saat training, pilih batch size lebih kecil
   Batch size: 8  # atau 4
   ```

2. Reduce image size:
   ```bash
   Image size: 416  # default 640
   ```

3. Use smaller model:
   ```bash
   Model size: n  # nano, paling kecil
   ```

---

### ❌ Error: "FileNotFoundError: data.yaml not found"

**Solusi:**
1. Pastikan sudah membuat `data.yaml`:
   ```bash
   python yolo_train.py
   # Pilih: 2
   ```

2. Cek path yang benar:
   ```bash
   Path ke data.yaml: dataset/data.yaml
   ```

---

### ❌ Model Training Stuck / Loss tidak turun

**Solusi:**
1. **Check dataset:**
   - Pastikan label benar
   - Cek format YOLO (normalized 0-1)
   - Minimal 100 gambar per class

2. **Adjust learning rate:**
   Edit di `yolo_train.py`:
   ```python
   lr0=0.001  # lebih kecil
   ```

3. **Increase epochs:**
   ```bash
   Jumlah epochs: 200  # atau lebih
   ```

---

### ❌ Webcam tidak terdeteksi

**Solusi:**
1. Cek index webcam:
   ```python
   # Edit di yolo.py
   cap = cv2.VideoCapture(0)  # coba 1, 2, dst
   ```

2. Test webcam:
   ```python
   import cv2
   cap = cv2.VideoCapture(0)
   print(cap.isOpened())
   ```

---

### ⚠️ Performance Issues

**Solusi:**
1. **Untuk CPU:**
   ```bash
   # Gunakan model nano
   Model size: n
   Batch size: 4
   ```

2. **Untuk GPU tua:**
   ```bash
   # Update PyTorch
   pip install --upgrade torch torchvision
   ```

3. **Memory optimization:**
   ```python
   # Tambahkan di script
   torch.cuda.empty_cache()
   ```

---

## 📚 Referensi

### Dokumentasi Official:

- 📖 [Ultralytics YOLOv8 Docs](https://docs.ultralytics.com/)
- 🎓 [YOLOv8 Tutorial](https://docs.ultralytics.com/quickstart/)
- 💻 [GitHub - Ultralytics](https://github.com/ultralytics/ultralytics)

### Dataset Public:

- 🌐 [Roboflow Universe](https://universe.roboflow.com/)
- 🗂️ [COCO Dataset](https://cocodataset.org/)
- 🎯 [Open Images](https://storage.googleapis.com/openimages/web/index.html)

### Tools Labeling:

- 🏷️ [LabelImg](https://github.com/heartexlabs/labelImg)
- 🎨 [Roboflow](https://roboflow.com)
- 🖼️ [CVAT](https://www.cvat.ai/)
- 🌐 [Makesense.ai](https://www.makesense.ai/)

### Tutorial & Resources:

- 📺 [YOLOv8 Training Tutorial](https://www.youtube.com/results?search_query=yolov8+training)
- 📝 [Medium - YOLOv8 Guide](https://medium.com/search?q=yolov8)
- 💬 [Ultralytics Discord](https://discord.gg/ultralytics)

---

## 🤝 Contributing

Kontribusi selalu welcome! Jika Anda ingin berkontribusi:

1. Fork repository ini
2. Buat branch baru (`git checkout -b feature/AmazingFeature`)
3. Commit perubahan (`git commit -m 'Add some AmazingFeature'`)
4. Push ke branch (`git push origin feature/AmazingFeature`)
5. Buat Pull Request

---

## 📝 License

Project ini menggunakan lisensi MIT. Lihat file `LICENSE` untuk detail.

---

## 👨‍💻 Author

**Farinchan**
- GitHub: [@farinchan](https://github.com/farinchan)
- Repository: [yolo](https://github.com/farinchan/yolo)

---

## ⭐ Support

Jika project ini membantu Anda, jangan lupa kasih **Star ⭐** di GitHub!

Punya pertanyaan? Buat **Issue** atau hubungi via GitHub.

---

<div align="center">

**Happy Coding & Object Detecting! 🚀**

Made with ❤️ using YOLOv8

</div>
