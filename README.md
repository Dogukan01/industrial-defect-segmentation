# Bilgisayarlı Görü Tabanlı Desen Kusuru Tespiti ve CAD Entegreli Robotik Kalite Kontrol Sistemi

Bu depo, bitirme projesi kapsamında geliştirilen yüzey kusuru tespiti (Object Detection) ve piksel düzeyinde kusur segmentasyonu (Instance Segmentation) modellerinin eğitim, karşılaştırmalı değerlendirme, karar eşiği optimizasyonu ve üretim çıkarımı (inference) mimarisini içerir.

## 1. Ortam ve Python Yorumlayıcı Notu (Önemli)

Bu bilgisayarda varsayılan `python` komutu `C:\msys64\ucrt64\bin\python.exe` (Python 3.11) yoluna düşmekte olup içinde `torch` ve `ultralytics` kurulu değildir. CUDA (RTX 4060 Laptop GPU, PyTorch + Ultralytics) paketlerinin kurulu olduğu Python 3.13 ortamını doğrudan çağırmak için PowerShell'de şu yolu kullanın:

```powershell
$PY = "C:\Users\Dogukan\AppData\Local\Programs\Python\Python313\python.exe"
& $PY egitim.py audit
```

### CUDA `torchvision::nms` Uyumsuzluğu (Önceki Hatanın Nedeni)
Önceki eğitim denemesinde `torch 2.14.1+cu132` (CUDA) ile birlikte CPU derlemesi olan `torchvision 0.29.2+cpu` kurulu olduğu için doğrulama aşamasında `NotImplementedError: Could not run 'torchvision::nms' with arguments from the 'CUDA' backend` hatası oluşmaktaydı. Başka bir bilgisayarda kurulum yaparken `torch` ve `torchvision` sürümlerinin aynı CUDA indeksinden kurulduğundan emin olun:

```powershell
& $PY -m pip install --force-reinstall --no-deps torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu132
```

(Ek güvenlik olarak `trainer.py` içinde CUDA NMS çalışmazsa otomatik CPU NMS yedeği de devreye girer.)

## 2. Mimari ve Klasör Yapısı

```text
industrial-defect-segmentation/
├── configs/
│   └── benchmark.yaml          # Model listesi, GPU/Windows ayarları, artırma ve değerlendirme profilleri
├── src/defect_vision/
│   ├── config.py               # YAML konfigürasyon yükleyici ve dataclass tanımları
│   ├── dataset_tools.py        # Veri denetimi, detect/segment veri hazırlama ve grup bazlı bölme
│   ├── trainer.py              # YOLO & RT-DETR eğitim döngüsü, CUDA temizliği, run_manifest.json
│   ├── evaluator.py            # mAP/F1, parça seviyesi OK/NOK eşik taraması (FPR/FNR) ve GPU hız ölçümü
│   ├── reporting.py            # Tez tabloları (CSV/JSON) ve 300 DPI karşılaştırma grafikleri
│   ├── inference.py            # Homografi & 3D CAD hattına hazır DefectDetector sınıfı + ONNX export
│   └── cli.py                  # Birleşik komut satırı arayüzü
├── egitim.py                   # Ana giriş noktası (python egitim.py ...)
├── requirements.txt            # Python bağımlılıkları
├── dataset/                    # Ham Roboflow verisi (dokunulmaz)
├── prepared_datasets/          # Otomatik üretilen temiz detect/ ve segment/ veri görünümleri
└── experiments/                # Denetim raporları, ağırlıklar, eğitim günlükleri ve tez grafikleri
```

## 3. Adım Adım Kullanım

### A. Veri Kümesi Denetimi (`audit`)
Ham Roboflow etiketlerini, sınıf dağılımını, kusur piksel boyutlarını ve bölünme sızıntılarını raporlar:
```powershell
& "C:\Users\Dogukan\AppData\Local\Programs\Python\Python313\python.exe" egitim.py audit
```
Çıktılar: `experiments/dataset_audit.json` ve `experiments/dataset_audit.md`.

### B. Temiz Detect & Segment Veri Hazırlama (`prepare`)
Ham `dataset/` klasörüne dokunmadan `prepared_datasets/detect/` (100% BBox) ve `prepared_datasets/segment/` (100% Polygon) veri setlerini üretir:
```powershell
& "C:\Users\Dogukan\AppData\Local\Programs\Python\Python313\python.exe" egitim.py prepare
```

### C. Tam Karşılaştırmalı Benchmark (`benchmark`)
Varsayılan etkin modelleri (`yolo26s_det`, `yolo11s_det`, `rtdetr_l`, `yolo26s_seg`) sırayla eğitir, `val` ve `test` kümelerinde değerlendirir, parça seviyesi OK/NOK eşik optimizasyonu yapar ve grafik/CSV raporlarını üretir:
```powershell
& "C:\Users\Dogukan\AppData\Local\Programs\Python\Python313\python.exe" egitim.py benchmark
```

### D. Seçili Modellerle Eğitim veya Hızlı Deneme (`train` / `evaluate`)
```powershell
# Sadece YOLO26s ve RT-DETR-L eğitmek için:
& "C:\Users\Dogukan\AppData\Local\Programs\Python\Python313\python.exe" egitim.py train --models yolo26s_det rtdetr_l --exp-name hizli_test

# Eğitilmiş bir deneyin değerlendirme ve grafiklerini yeniden üretmek için:
& "C:\Users\Dogukan\AppData\Local\Programs\Python\Python313\python.exe" egitim.py evaluate --exp-dir experiments/hizli_test
```

### E. Tek Görsel / Klasör Çıkarımı (`predict`) ve ONNX Dışa Aktarım (`export`)
```powershell
& "C:\Users\Dogukan\AppData\Local\Programs\Python\Python313\python.exe" egitim.py predict --weights experiments/bitirme_benchmark/runs/yolo26s_det/weights/best.pt --source dataset/test/images/10b_png.rf.2d84fb37ba07d0d4918e2ce1b2c8175f.jpg --conf 0.25

# ONNX için (gerekirse önce: pip install onnx onnxruntime):
& "C:\Users\Dogukan\AppData\Local\Programs\Python\Python313\python.exe" egitim.py export --weights experiments/bitirme_benchmark/runs/yolo26s_det/weights/best.pt
```

## 4. Mevcut Veri Kümesi Denetim Bulguları ve Roboflow v2 Önerileri

`dataset/` üzerinde yapılan otomatik denetimde şu kritik noktalar tespit edilmiştir:
1. **Sağlam (Negatif) Örnek Desteği:** `train` içinde 594/1014, `valid` içinde 24/50, `test` içinde 18/29 boş `.txt` (sağlam parça) vardır. Mimari bu boş etiketleri koruyarak yanlış alarm (FPR) azaltımını destekler.
2. **Karışık Etiket Formatı (Otomatik Düzeltildi):** Ham eğitim setinde 473 adet polygon satırı yanında 1 adet 5-token BBox satırı (`79b_png.rf.1727136ed2746b2dafa69602cb5e2dd9.txt`) bulunmaktadır. `prepare` adımı bunu `detect` için saf BBox, `segment` için saf Polygon formatına dönüştürür.
3. **Çok Küçük Kusur Boyutu (`nok_pit`):** `nok_pit` kusurları 640×640 çözünürlükte yalnızca **3–8 piksel** genişliğindedir. Bu yüzden eğitim konfigürasyonunda `erasing=0.0` olarak ayarlanmıştır (Random Erasing küçük kusuru silebilir).
4. **Test Kümesinde Eksik Sınıf (`nok_pit`):** Mevcut `test` kümesinde `nok_pit` sınıfından **0 örnek** vardır (`valid` kümesinde 3 örnek). Değerlendirici (`evaluator.py`) eksik sınıflarda çökmeyecek şekilde tasarlanmıştır, ancak sağlıklı test kıyaslaması için v2 dışa aktarım önerilir.
5. **Parça ID Sızıntısı:** Aynı parça numarasına ait çekimler (`10a/10b/10c`, `13a/13b/13c` vb.) `train`, `valid` ve `test` kümelerine dağılmıştır.

### Roboflow v2 Dışa Aktarım Önerileri (En Yüksek Doğruluk İçin)
- Roboflow'da **artırma (augmentation) ve 640×640 stretch uygulamadan**, ham çözünürlükte (veya orantılı 960–1280px) dışa aktarın.
- Özellikle **90° döndürme** artırmasını kapatın veya dikkatli yönetin (`nok_wrong_direction` sınıfı yön bilgisine duyarlıdır).
- Ham veriyi dışa aktardıktan sonra `defect_vision.dataset_tools.create_grouped_split(...)` fonksiyonunu kullanarak aynı parça numaralarını tek bir split içinde toplayın ve `configs/benchmark.yaml` içinde `augmentation_profile: "raw_controlled"` seçin.

## 5. Sonraki Aşamalarla Entegrasyon (Homografi + Three.js + Seri Haberleşme)

`src/defect_vision/inference.py` içindeki `DefectDetector.predict()` çıktısı doğrudan sonraki modüllere bağlanacak şekilde tasarlanmıştır:
- `decision`: `"NOK"` veya `"OK"` (seri haberleşme üzerinden ayırma mekanizması tetikleyicisi).
- `defects[i].center_px`: Sınırlayıcı kutu merkezi `(cx, cy)` — OpenCV düzlemsel homografi matrisi ile milimetre koordinatına çevrilip Three.js 3B CAD modeli üzerinde kırmızı işaretçi olarak gösterilmek üzere.
- `defects[i].mask_centroid_px`: Segmentasyon modeli kullanıldığında kusur maskesinin ağırlık merkezi.
