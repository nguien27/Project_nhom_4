from pathlib import Path
from PIL import Image, ImageOps
import numpy as np
import io

DUOI_ANH_HOP_LE = (".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp")  # Cac duoi file anh hop le
MAX_FILE_SIZE = 5 * 1024 * 1024  # Kich thuoc file toi da: 5MB

# Cau hinh cho tung loai model
MODEL_CONFIGS = {
    "cnn": {
        "img_size": (224, 224),  # Kich thuoc anh dau vao
        "normalize": "simple",  # chia 255 -> [0, 1]
    },
    "mobilenetv2": {
        "img_size": (224, 224),
        "normalize": "tf",  # scale ve [-1, 1]
    },
    "resnet50": {
        "img_size": (224, 224),
        "normalize": "caffe",  # BGR + tru mean ImageNet
    },
}


class ImagePreprocessingError(Exception):
    """Exception cho lỗi preprocessing ảnh"""
    pass


def kiem_tra_anh(thu_muc, duoi_anh=DUOI_ANH_HOP_LE):
    """Kiem tra tinh hop le cua cac file anh trong thu muc"""
    ok, not_img, err = [], [], []  # Khoi tao 3 list rong
    for p in Path(thu_muc).rglob("*"):  # Duyet tat ca file trong thu muc
        if not p.is_file():  # Bo qua neu khong phai file
            continue
        if p.suffix.lower() not in duoi_anh:  # Kiem tra duoi file
            not_img.append(str(p))
            continue
        try:
            Image.open(p).verify()  # Kiem tra file anh co hop le khong
            ok.append(str(p))  # Anh hop le
        except Exception:
            err.append(str(p))  # Anh bi loi
    return ok, not_img, err


def dem_anh_theo_lop(thu_muc, duoi_anh=DUOI_ANH_HOP_LE):
    """Dem so luong anh trong tung lop (thu muc con)"""
    return {
        d.name: sum(  # Ten thu muc con la ten lop
            f.is_file() and f.suffix.lower() in duoi_anh
            for f in d.iterdir()  # Duyet qua cac file trong thu muc con
        )
        for d in Path(thu_muc).iterdir() if d.is_dir()  # Chi lay thu muc con
    }


def bao_cao_kiem_tra(ten, thu_muc):
    """In bao cao kiem tra anh trong thu muc"""
    ok, not_img, err = kiem_tra_anh(thu_muc)  # Goi ham kiem tra
    print(
        f"Kiểm tra {ten}:"
        f"\n- Ảnh hợp lệ: {len(ok)}"  # So luong anh hop le
        f"\n- File không phải ảnh: {len(not_img)}"
        f"\n- Ảnh lỗi: {len(err)}"
    )
    return ok, not_img, err


def center_crop_resize(image, target_size):
    """Resize ảnh với center-crop giữ tỉ lệ"""
    # Truong hop 1: Input la bytes
    if isinstance(image, bytes):
        if not image or len(image) == 0:  # Kiem tra du lieu rong
            raise ImagePreprocessingError("Dữ liệu ảnh rỗng")
        if len(image) > MAX_FILE_SIZE:  # Kiem tra kich thuoc file
            raise ImagePreprocessingError(
                f"File quá lớn ({len(image)/(1024*1024):.1f}MB). Giới hạn: {MAX_FILE_SIZE/(1024*1024):.0f}MB"
            )
        try:
            image = Image.open(io.BytesIO(image))  # Chuyen bytes thanh PIL Image
        except Exception as e:
            raise ImagePreprocessingError(f"Không thể mở ảnh: {str(e)}")
    # Truong hop 2: Input khong phai bytes va khong phai PIL Image
    elif not isinstance(image, Image.Image):
        raise ImagePreprocessingError(f"Input phải là bytes hoặc PIL Image, nhận: {type(image)}")
    
    # Xu ly EXIF transpose
    try:
        image = ImageOps.exif_transpose(image)  # Xoay anh theo EXIF metadata
    except Exception:
        pass  # Bo qua neu khong co EXIF
    
    # Chuyen sang RGB neu can
    if image.mode != "RGB":
        image = image.convert("RGB")  # Chuyen sang 3 kenh mau
    
    # Center crop va resize
    image = ImageOps.fit(
        image,
        target_size,  # Kich thuoc mong muon
        method=Image.Resampling.BILINEAR,  # Phuong phap noi suy
        centering=(0.5, 0.5)  # Cat tu trung tam
    )
    
    return np.array(image, dtype=np.float32)  # Chuyen sang numpy array


def _normalize(img, model_type="cnn"):
    """Normalize ảnh theo model type"""
    config = MODEL_CONFIGS.get(model_type, MODEL_CONFIGS["cnn"])  # Lay cau hinh
    
    # Normalize kieu TensorFlow cho MobileNetV2
    if config["normalize"] == "tf":
        from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
        return preprocess_input(img)  # Scale ve [-1, 1]
    # Normalize kieu Caffe cho ResNet50
    elif config["normalize"] == "caffe":
        from tensorflow.keras.applications.resnet50 import preprocess_input
        return preprocess_input(img)  # BGR + tru mean
    # Normalize don gian cho CNN
    else:
        return img / 255.0  # Chia 255


def preprocess_image(image, model_type="cnn", target_size=None):
    """Preprocessing thống nhất cho inference"""
    config = MODEL_CONFIGS.get(model_type, MODEL_CONFIGS["cnn"])
    target_size = target_size or config["img_size"]  # Lay kich thuoc tu config
    
    img = center_crop_resize(image, target_size)  # Resize anh
    img = _normalize(img, model_type)  # Normalize
    img = np.expand_dims(img, axis=0)  # Them chieu batch
    
    return img


def preprocess_for_training(image, model_type="cnn"):
    """Preprocessing cho training - KHÔNG expand dims"""
    config = MODEL_CONFIGS.get(model_type, MODEL_CONFIGS["cnn"])
    target_size = config["img_size"]  # Lay kich thuoc anh
    
    # Chuyen numpy array sang PIL Image neu can
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image.astype(np.uint8))
    
    img = center_crop_resize(image, target_size)
    return _normalize(img, model_type)  # Normalize va tra ve


import tensorflow as tf


class CustomDataGenerator(tf.keras.utils.Sequence):
    """Custom Data Generator cho training"""
    
    def __init__(self, directory, model_type="cnn", batch_size=32, 
                 shuffle=True, augment=False, seed=42):
        import random
        
        self.directory = Path(directory)  # Chuyen thanh Path object
        self.model_type = model_type  # Loai model de chon cach normalize
        self.batch_size = batch_size  # So anh moi batch
        self.shuffle = shuffle  # Co xao tron du lieu khong
        self.augment = augment  # Co augmentation khong
        self.seed = seed  # Seed de tai tao ket qua
        
        config = MODEL_CONFIGS.get(model_type, MODEL_CONFIGS["cnn"])
        self.target_size = config["img_size"]  # Lay kich thuoc anh
        
        # Lay danh sach cac class va sap xep
        self.class_names = sorted([d.name for d in self.directory.iterdir() if d.is_dir()])
        self.class_indices = {name: i for i, name in enumerate(self.class_names)}  # Map ten sang index
        self.num_classes = len(self.class_names)  # So luong class
        
        self.samples = []  # Danh sach duong dan file anh
        self.classes = []  # Danh sach nhan tuong ung
        
        # Duyet qua tung class de lay danh sach file anh
        for class_name in self.class_names:
            class_dir = self.directory / class_name
            for img_path in class_dir.iterdir():
                if img_path.suffix.lower() in DUOI_ANH_HOP_LE:  # Chi lay file anh hop le
                    self.samples.append(str(img_path))
                    self.classes.append(self.class_indices[class_name])
        
        self.samples = np.array(self.samples)  # Chuyen sang numpy array
        self.classes = np.array(self.classes)
        self.n = len(self.samples)  # Tong so mau
        
        np.random.seed(seed)  # Dat seed
        self.indices = np.arange(self.n)  # Tao mang chi so
        if shuffle:
            np.random.shuffle(self.indices)  # Xao tron chi so

    def __len__(self):
        """Tra ve so batch trong moi epoch"""
        return int(np.ceil(self.n / self.batch_size))  # Lam tron len
    
    def __getitem__(self, idx):
        """Lay batch thu idx"""
        start_idx = idx * self.batch_size  # Chi so bat dau
        end_idx = min((idx + 1) * self.batch_size, self.n)  # Chi so ket thuc
        batch_indices = self.indices[start_idx:end_idx]  # Lay chi so trong batch
        
        batch_samples = self.samples[batch_indices]  # Lay duong dan anh
        batch_classes = self.classes[batch_indices]  # Lay nhan
        
        batch_x = []  # List chua anh da xu ly
        for img_path in batch_samples:
            img = Image.open(img_path)  # Mo anh bang PIL
            
            if self.augment:
                img = self._augment(img)  # Thuc hien augmentation
            
            processed = preprocess_for_training(img, self.model_type)
            batch_x.append(processed)
        
        batch_x = np.array(batch_x)  # Chuyen sang numpy array
        
        # One-hot encode nhan
        batch_y = np.zeros((len(batch_classes), self.num_classes))
        for i, cls in enumerate(batch_classes):
            batch_y[i, cls] = 1  # Dat gia tri 1 tai vi tri class
        
        return batch_x, batch_y
    
    def _augment(self, img):
        """Data augmentation"""
        import random
        from PIL import ImageEnhance, ImageFilter
        
        # Random horizontal flip
        if random.random() > 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)  # Lat ngang
        
        # Random vertical flip
        if random.random() > 0.5:
            img = img.transpose(Image.FLIP_TOP_BOTTOM)  # Lat doc
        
        # Random rotation
        angle = random.uniform(-30, 30)  # Goc xoay ngau nhien
        img = img.rotate(angle, fillcolor=(128, 128, 128))  # Xoay anh
        
        # Random brightness
        if random.random() > 0.5:
            factor = random.uniform(0.7, 1.3)  # He so sang
            enhancer = ImageEnhance.Brightness(img)
            img = enhancer.enhance(factor)  # Thay doi do sang
        
        # Random contrast
        if random.random() > 0.5:
            factor = random.uniform(0.8, 1.2)  # He so contrast
            enhancer = ImageEnhance.Contrast(img)
            img = enhancer.enhance(factor)  # Thay doi do tuong phan
        
        # Random saturation
        if random.random() > 0.5:
            factor = random.uniform(0.8, 1.2)  # He so saturation
            enhancer = ImageEnhance.Color(img)
            img = enhancer.enhance(factor)  # Thay doi do bao hoa mau
        
        # Random Gaussian blur
        if random.random() > 0.8:
            img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.5, 1.0)))
        
        # Random zoom
        if random.random() > 0.5:
            w, h = img.size  # Lay kich thuoc anh
            zoom_factor = random.uniform(0.85, 1.0)  # He so zoom
            new_w, new_h = int(w * zoom_factor), int(h * zoom_factor)
            left = random.randint(0, w - new_w)  # Vi tri cat
            top = random.randint(0, h - new_h)
            img = img.crop((left, top, left + new_w, top + new_h))  # Cat anh
            img = img.resize((w, h), Image.Resampling.BILINEAR)  # Resize lai
        
        return img

    def on_epoch_end(self):
        """Shuffle data sau moi epoch"""
        if self.shuffle:
            np.random.shuffle(self.indices)  # Xao tron lai chi so
    
    def reset(self):
        """Reset generator ve dau (dung cho evaluation)"""
        if self.shuffle:
            np.random.shuffle(self.indices)


def create_data_generators(train_dir, val_dir, model_type="cnn", batch_size=32, seed=42):
    """Tạo train và validation generators"""
    # Tao generator cho tap train
    train_gen = CustomDataGenerator(
        train_dir,
        model_type=model_type,
        batch_size=batch_size,
        shuffle=True,  # Xao tron du lieu
        augment=True,  # Bat augmentation cho training
        seed=seed
    )
    
    # Tao generator cho tap validation
    val_gen = CustomDataGenerator(
        val_dir,
        model_type=model_type,
        batch_size=batch_size,
        shuffle=False,  # Khong xao tron cho validation
        augment=False,  # Khong augment
        seed=seed
    )
    
    return train_gen, val_gen


if __name__ == "__main__":
    import sys
    import json
    from datetime import datetime

    current_dir = Path.cwd()  # Lay thu muc hien tai
    script_dir = Path(__file__).parent  # Lay thu muc chua script

    # Danh sach cac duong dan co the chua du lieu
    possible_paths = [
        (current_dir / 'data' / 'train', current_dir / 'data' / 'val'),
        (script_dir.parent / 'data' / 'train', script_dir.parent / 'data' / 'val'),
        (Path('train'), Path('val')),
    ]

    TRAIN_DIR = None
    VAL_DIR = None

    # Tim duong dan du lieu
    for train, val in possible_paths:
        if train.exists():  # Neu tim thay thu muc train
            TRAIN_DIR = str(train)
            VAL_DIR = str(val)
            print(f"Đã tìm thấy dữ liệu tại: {TRAIN_DIR}\n")
            break

    # Thoat neu khong tim thay du lieu
    if TRAIN_DIR is None:
        print("KHÔNG TÌM THẤY THƯ MỤC DỮ LIỆU!")
        sys.exit(1)  # Thoat voi ma loi 1

    print("KIỂM TRA DỮ LIỆU - PREPROCESSING")
    print("-" * 40)

    # Kiem tra anh trong tap train va val
    train_ok, train_not_img, train_err = bao_cao_kiem_tra("TRAIN", TRAIN_DIR)
    val_ok, val_not_img, val_err = bao_cao_kiem_tra("VAL", VAL_DIR)

    # Dem so anh theo tung lop
    train_counts = dem_anh_theo_lop(TRAIN_DIR)
    val_counts = dem_anh_theo_lop(VAL_DIR)

    print("\nĐếm ảnh theo lớp:")
    print(f"- Train: {train_counts} | Tổng = {sum(train_counts.values())}")
    print(f"- Val  : {val_counts} | Tổng = {sum(val_counts.values())}")
    
    # In cau hinh cac model
    print("\nMODEL CONFIGS:")
    for model_type, cfg in MODEL_CONFIGS.items():
        print(f"  {model_type}: img_size={cfg['img_size']}, normalize={cfg['normalize']}")
    
    print("\nLUU KET QUA")
    print("-" * 40)
    
    # Tao thu muc outputs/results
    results_dir = script_dir.parent / 'outputs' / 'results'
    results_dir.mkdir(parents=True, exist_ok=True)  # Tao thu muc neu chua co
    
    # Tao dictionary chua ket qua
    preprocess_data = {
        'thoi_gian': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),  # Thoi gian
        'kiem_tra_du_lieu': {
            'tap_train': {
                'anh_hop_le': len(train_ok),  # So anh hop le
                'file_khong_phai_anh': len(train_not_img),
                'anh_bi_loi': len(train_err),
                'so_anh_theo_lop': train_counts,  # So anh theo lop
                'tong_so_anh': sum(train_counts.values())  # Tong so anh
            },
            'tap_val': {
                'anh_hop_le': len(val_ok),
                'file_khong_phai_anh': len(val_not_img),
                'anh_bi_loi': len(val_err),
                'so_anh_theo_lop': val_counts,
                'tong_so_anh': sum(val_counts.values())
            }
        },
        'cau_hinh_tien_xu_ly': {
            model_type: {
                'kich_thuoc_anh': list(cfg['img_size']),
                'phuong_phap_normalize': cfg['normalize']
            }
            for model_type, cfg in MODEL_CONFIGS.items()
        },
        'danh_sach_lop': sorted(train_counts.keys()),  # Danh sach ten lop
        'so_luong_lop': len(train_counts)  # So luong lop
    }
    
    # Luu ra file JSON
    json_file = results_dir / 'preprocessing_results.json'
    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump(preprocess_data, f, indent=2, ensure_ascii=False)  # Luu voi encoding UTF-8
    
    print(f"Da luu: {json_file}")
