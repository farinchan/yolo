from ultralytics import YOLO
import os, shutil
import cv2
import yaml
from pathlib import Path

def prepare_dataset_structure():
    """
    Membuat struktur folder untuk dataset YOLO
    Format yang diperlukan:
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
    """
    print("Membuat struktur dataset...")
    
    base_path = 'dataset'
    splits = ['train', 'valid', 'test']
    
    for split in splits:
        os.makedirs(os.path.join(base_path, split, 'images'), exist_ok=True)
        os.makedirs(os.path.join(base_path, split, 'labels'), exist_ok=True)
    
    print(f"✓ Struktur dataset dibuat di: {os.path.abspath(base_path)}")
    print("\nSilakan letakkan:")
    print("  - Gambar di folder images/")
    print("  - Label (.txt) di folder labels/")
    print("\nFormat label (YOLO format):")
    print("  <class_id> <x_center> <y_center> <width> <height>")
    print("  (semua nilai normalized 0-1)")
    
    return base_path

def create_data_yaml(dataset_path, class_names):
    """
    Membuat file data.yaml untuk konfigurasi dataset
    
    Args:
        dataset_path: Path ke folder dataset
        class_names: List nama class, contoh: ['person', 'car', 'dog']
    """
    data_yaml = {
        'path': os.path.abspath(dataset_path),
        'train': 'train/images',
        'val': 'valid/images',
        'test': 'test/images',
        'nc': len(class_names),  # number of classes
        'names': class_names
    }
    
    yaml_path = os.path.join(dataset_path, 'data.yaml')
    with open(yaml_path, 'w') as f:
        yaml.dump(data_yaml, f, sort_keys=False)
    
    print(f"✓ File data.yaml dibuat di: {yaml_path}")
    print(f"  Jumlah class: {len(class_names)}")
    print(f"  Class names: {class_names}")
    
    return yaml_path

def train_yolo_model(data_yaml_path, model_size='n', epochs=100, img_size=640, batch_size=16):
    """
    Train model YOLO dengan custom dataset
    
    Args:
        data_yaml_path: Path ke file data.yaml
        model_size: Ukuran model ('n', 's', 'm', 'l', 'x')
                    n = nano (tercepat, paling kecil)
                    s = small
                    m = medium
                    l = large
                    x = extra large (paling akurat, paling berat)
        epochs: Jumlah epoch training
        img_size: Ukuran input image
        batch_size: Batch size untuk training
    """
    print(f"\n{'='*60}")
    print("MEMULAI TRAINING YOLO MODEL")
    print(f"{'='*60}")
    
    # Load pretrained model
    model_name = f'yolov8{model_size}.pt'
    print(f"Loading model: {model_name}")
    model = YOLO(model_name)
    
    # Training parameters
    print(f"\nParameter Training:")
    print(f"  - Epochs: {epochs}")
    print(f"  - Image size: {img_size}")
    print(f"  - Batch size: {batch_size}")
    print(f"  - Model: YOLOv8{model_size}")
    
    # Start training
    results = model.train(
        data=data_yaml_path,
        epochs=epochs,
        imgsz=img_size,
        batch=batch_size,
        name='yolo_custom_training',
        save=True,
        plots=True,
        verbose=True,
        # Optimizer settings
        optimizer='auto',
        lr0=0.01,
        lrf=0.01,
        # Augmentation
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=0.0,
        translate=0.1,
        scale=0.5,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.5,
        mosaic=1.0,
    )
    
    print(f"\n{'='*60}")
    print("TRAINING SELESAI!")
    print(f"{'='*60}")
    print(f"Model tersimpan di: runs/detect/yolo_custom_training/")
    print(f"Best model: runs/detect/yolo_custom_training/weights/best.pt")
    
    return model

def validate_model(model_path, data_yaml_path):
    """
    Validasi model yang sudah di-train
    """
    print(f"\n{'='*60}")
    print("VALIDASI MODEL")
    print(f"{'='*60}")
    
    model = YOLO(model_path)
    metrics = model.val(data=data_yaml_path)
    
    print(f"\nMetrics:")
    print(f"  - mAP50: {metrics.box.map50:.4f}")
    print(f"  - mAP50-95: {metrics.box.map:.4f}")
    print(f"  - Precision: {metrics.box.mp:.4f}")
    print(f"  - Recall: {metrics.box.mr:.4f}")
    
    return metrics

def test_trained_model(model_path, test_image_path, output_path='predictions'):
    """
    Test model yang sudah di-train dengan gambar baru
    """
    print(f"\n{'='*60}")
    print("TESTING MODEL")
    print(f"{'='*60}")
    
    model = YOLO(model_path)
    
    # Run prediction
    results = model(test_image_path, save=True, conf=0.25)
    
    # Create output directory
    os.makedirs(output_path, exist_ok=True)
    
    # Process and save results
    for i, result in enumerate(results):
        img_with_boxes = result.plot()
        output_file = os.path.join(output_path, f'prediction_{i}.jpg')
        cv2.imwrite(output_file, img_with_boxes)
        print(f"✓ Hasil prediksi disimpan: {output_file}")
        
        # Print detections
        print(f"\nObjek terdeteksi:")
        for box in result.boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            class_name = model.names[class_id]
            print(f"  - {class_name}: {confidence:.2%}")

def main():
    """
    Main function untuk training YOLO
    """
    print("=" * 70)
    print("YOLO CUSTOM TRAINING SCRIPT")
    print("=" * 70)
    
    print("\nPilih mode:")
    print("1. Setup Dataset Structure (buat folder dataset)")
    print("2. Create Data YAML (buat konfigurasi dataset)")
    print("3. Train Model (mulai training)")
    print("4. Validate Model (validasi hasil training)")
    print("5. Test Model (test dengan gambar baru)")
    print("6. Full Pipeline (setup + train)")
    
    choice = input("\nPilih mode (1-6): ").strip()
    
    if choice == '1':
        prepare_dataset_structure()
        
    elif choice == '2':
        dataset_path = input("Path dataset (default: 'dataset'): ").strip() or 'dataset'
        
        # Input class names
        print("\nMasukkan nama class (pisahkan dengan koma)")
        print("Contoh: person,car,dog,cat")
        class_input = input("Class names: ").strip()
        class_names = [c.strip() for c in class_input.split(',')]
        
        create_data_yaml(dataset_path, class_names)
        
    elif choice == '3':
        yaml_path = input("Path ke data.yaml (default: 'dataset/data.yaml'): ").strip() or 'dataset/data.yaml'
        
        if not os.path.exists(yaml_path):
            print(f"Error: File {yaml_path} tidak ditemukan!")
            print(f"Pastikan file data.yaml sudah dibuat di folder dataset.")
            return
        
        # Training settings
        print("\nPilih ukuran model:")
        print("  n = nano (tercepat)")
        print("  s = small")
        print("  m = medium")
        print("  l = large")
        print("  x = extra large (paling akurat)")
        model_size = input("Model size (default: n): ").strip() or 'n'
        
        epochs = int(input("Jumlah epochs (default: 100): ").strip() or 100)
        img_size = int(input("Image size (default: 640): ").strip() or 640)
        batch_size = int(input("Batch size (default: 16): ").strip() or 16)
        
        train_yolo_model(yaml_path, model_size, epochs, img_size, batch_size)
        
    elif choice == '4':
        model_path = input("Path ke model (.pt file, default: 'runs/detect/yolo_custom_training/weights/best.pt'): ").strip() or 'runs/detect/yolo_custom_training/weights/best.pt'
        yaml_path = input("Path ke data.yaml (default: 'dataset/data.yaml'): ").strip() or 'dataset/data.yaml'
        
        if os.path.exists(model_path) and os.path.exists(yaml_path):
            validate_model(model_path, yaml_path)
        else:
            print("Error: File tidak ditemukan!")
            if not os.path.exists(model_path):
                print(f"  Model tidak ditemukan: {model_path}")
            if not os.path.exists(yaml_path):
                print(f"  Data.yaml tidak ditemukan: {yaml_path}")
            
    elif choice == '5':
        model_path = input("Path ke model (.pt file, default: 'runs/detect/yolo_custom_training/weights/best.pt'): ").strip() or 'runs/detect/yolo_custom_training/weights/best.pt'
        image_path = input("Path ke gambar test: ").strip()
        
        if os.path.exists(model_path) and os.path.exists(image_path):
            test_trained_model(model_path, image_path)
        else:
            print("Error: File tidak ditemukan!")
            if not os.path.exists(model_path):
                print(f"  Model tidak ditemukan: {model_path}")
            if not os.path.exists(image_path):
                print(f"  Gambar tidak ditemukan: {image_path}")
            
    elif choice == '6':
        print("\n--- FULL PIPELINE MODE ---")
        
        # Step 1: Setup structure
        dataset_path = prepare_dataset_structure()
        
        print("\n\nPENTING: Silakan letakkan gambar dan label Anda ke folder yang sudah dibuat.")
        input("Tekan Enter setelah selesai menyiapkan dataset...")
        
        # Step 2: Create YAML
        print("\nMasukkan nama class (pisahkan dengan koma)")
        print("Contoh: person,car,dog,cat")
        class_input = input("Class names: ").strip()
        class_names = [c.strip() for c in class_input.split(',')]
        
        yaml_path = create_data_yaml(dataset_path, class_names)
        
        # Step 3: Train
        print("\nPilih ukuran model (n/s/m/l/x, default: n): ")
        model_size = input().strip() or 'n'
        
        epochs = int(input("Jumlah epochs (default: 100): ").strip() or 100)
        batch_size = int(input("Batch size (default: 16): ").strip() or 16)
        
        train_yolo_model(yaml_path, model_size, epochs, 640, batch_size)
        
    else:
        print("Pilihan tidak valid!")

if __name__ == "__main__":
    main()

