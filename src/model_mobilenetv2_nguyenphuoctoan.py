import os
import random
import warnings
import numpy as np
import tensorflow as tf
from pathlib import Path
import matplotlib.pyplot as plt

from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.applications import MobileNetV2

from preprocessing import MODEL_CONFIGS, create_data_generators

# Thiet lap seed de dam bao reproducibility
SEED = 42
os.environ['PYTHONHASHSEED'] = str(SEED)  # Thiet lap bien moi truong
random.seed(SEED)  # Co dinh seed cho random
np.random.seed(SEED)  # Co dinh seed cho numpy
tf.random.set_seed(SEED)  # Co dinh seed cho tensorflow

# An canh bao
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # An log cua TensorFlow
tf.get_logger().setLevel('ERROR')

# Cau hinh
CONFIG = MODEL_CONFIGS["mobilenetv2"]  # Lay cau hinh cho MobileNetV2
IMG_SIZE = CONFIG["img_size"]  # Kich thuoc anh: (224, 224)
BATCH_SIZE = 32  # So anh moi batch
EPOCHS = 150  # So epoch toi da
NUM_CLASSES = 3  # So lop phan loai

LR_BASE = 1e-3  # Learning rate cho Feature Extraction
LR_FT = 1e-5  # Learning rate cho Fine-tuning (nho hon)


def tim_duong_dan_data():
    """Tu dong tim duong dan thu muc data"""
    current_dir = Path.cwd()  # Lay thu muc hien tai
    script_dir = Path(__file__).parent  # Lay thu muc chua script

    # Danh sach cac duong dan co the chua du lieu
    possible_paths = [
        (current_dir / 'data' / 'train', current_dir / 'data' / 'val'),
        (script_dir.parent / 'data' / 'train', script_dir.parent / 'data' / 'val'),
        (Path('train'), Path('val')),
    ]

    # Duyet qua cac duong dan de tim
    for train, val in possible_paths:
        if train.exists():  # Neu tim thay thu muc train
            return str(train), str(val)

    return None, None

TRAIN_DIR, VAL_DIR = tim_duong_dan_data()  # Goi ham de lay duong dan


def tao_data_generators():
    """Tao data generators tu preprocessing.py"""
    return create_data_generators(
        train_dir=TRAIN_DIR,
        val_dir=VAL_DIR,
        model_type="mobilenetv2",  # Loai model de chon cach normalize
        batch_size=BATCH_SIZE,
        seed=SEED
    )


def tao_mobilenetv2_finetune(input_shape=(224, 224, 3), num_classes=3):
    """Tao mo hinh MobileNetV2 voi transfer learning"""
    # Load MobileNetV2 pretrained tren ImageNet
    base_model = MobileNetV2(
        weights='imagenet',  # Su dung trong so pretrained
        include_top=False,  # Khong lay lop classification goc
        input_shape=input_shape
    )

    # Dong bang toan bo backbone
    for layer in base_model.layers:
        layer.trainable = False  # Khong train backbone

    # Them classification head moi
    x = base_model.output  # Lay output cua backbone
    x = GlobalAveragePooling2D()(x)  # Global average pooling
    x = Dense(256, activation='relu')(x)  # Lop fully connected
    x = Dropout(0.5)(x)  # Dropout de giam overfitting
    outputs = Dense(num_classes, activation='softmax')(x)  # Lop output

    model = Model(inputs=base_model.input, outputs=outputs)
    return model, base_model


def ve_lich_su_huan_luyen(history, save_path):
    """Ve bieu do accuracy va loss"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))  # Tao figure voi 2 subplot

    # Bieu do 1: Accuracy
    axes[0].plot(history.history['accuracy'], label='Train Accuracy', linewidth=2)
    axes[0].plot(history.history['val_accuracy'], label='Val Accuracy', linewidth=2)
    axes[0].set_title('MobileNetV2 - Accuracy', fontsize=14)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Bieu do 2: Loss
    axes[1].plot(history.history['loss'], label='Train Loss', linewidth=2)
    axes[1].plot(history.history['val_loss'], label='Val Loss', linewidth=2)
    axes[1].set_title('MobileNetV2 - Loss', fontsize=14)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()  # Tu dong dieu chinh layout
    plt.savefig(save_path, dpi=300, bbox_inches='tight')  # Luu bieu do
    plt.show()
    print(f"Đã lưu biểu đồ: {save_path}")


def main():
    """Ham chinh de huan luyen MobileNetV2"""
    print("HUẤN LUYỆN MOBILENETV2 - NGUYEN PHUOC TOAN")
    print("-" * 50)

    # Kiem tra duong dan du lieu
    if TRAIN_DIR is None:
        print("KHÔNG TÌM THẤY DỮ LIỆU!")
        return

    print(f"\nDữ liệu train: {TRAIN_DIR}")
    print(f"Dữ liệu val: {VAL_DIR}")
    print(f"IMG_SIZE: {IMG_SIZE}")
    print(f"Normalize: {CONFIG['normalize']} (MobileNetV2 preprocess_input)")

    # Buoc 1: Tao data generators
    print("\n1. Tạo data generators...")
    train_gen, val_gen = tao_data_generators()
    print(f"   Train samples: {train_gen.n}")  # So mau train
    print(f"   Val samples: {val_gen.n}")  # So mau validation
    print(f"   Classes: {train_gen.class_indices}")

    # Thiet lap callbacks
    callbacks = [
        EarlyStopping(
            monitor='val_loss',  # Theo doi validation loss
            patience=10,  # Cho 10 epochs khong cai thien
            restore_best_weights=True,  # Khoi phuc trong so tot nhat
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.2,  # Giam LR xuong 20%
            patience=5,
            min_lr=1e-7,
            verbose=1
        ),
    ]

    # Buoc 2: Tao mo hinh
    print("\n2. Tạo mô hình MobileNetV2...")
    model, base_model = tao_mobilenetv2_finetune(
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
        num_classes=NUM_CLASSES
    )

    # Compile mo hinh
    model.compile(
        optimizer=Adam(learning_rate=LR_BASE),  # Su dung Adam optimizer
        loss='categorical_crossentropy',  # Ham loss cho phan loai da lop
        metrics=['accuracy']
    )

    print(f"   Tổng tham số: {model.count_params():,}")  # In so tham so
    trainable = sum([tf.keras.backend.count_params(w) for w in model.trainable_weights])
    print(f"   Trainable: {trainable:,}")  # So tham so trainable

    # Buoc 3: Phase 1 - Train head
    print("\n3. [Phase 1] Training classifier head...")
    print("-" * 50)
    history_head = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS // 2,  # Nua so epoch
        callbacks=callbacks,
        verbose=1
    )

    # Buoc 4: Phase 2 - Fine-tuning
    print("\n4. [Phase 2] Fine-tuning MobileNetV2...")
    
    # Mo khoa 30 layers cuoi cua backbone
    for layer in base_model.layers[-30:]:
        layer.trainable = True  # Cho phep train

    # Compile lai voi learning rate nho hon
    model.compile(
        optimizer=Adam(learning_rate=LR_FT),  # LR nho hon de fine-tune
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    trainable_ft = sum([tf.keras.backend.count_params(w) for w in model.trainable_weights])
    print(f"   Trainable sau fine-tune: {trainable_ft:,}")

    print("-" * 50)
    history_ft = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS // 2,  # Nua so epoch con lai
        callbacks=callbacks,
        verbose=1
    )

    # Buoc 5: Luu model
    script_dir = Path(__file__).parent
    models_dir = script_dir.parent / 'models'
    models_dir.mkdir(exist_ok=True)  # Tao thu muc neu chua co

    model_path = models_dir / 'mobilenetv2_model.keras'
    model.save(model_path)  # Luu model ra file
    print(f"\n5. Đã lưu model tại: {model_path}")

    # Buoc 6: Danh gia
    print("\n6. Đánh giá trên tập validation:")
    val_loss, val_acc = model.evaluate(val_gen, verbose=0)  # Danh gia
    print(f"   Val Accuracy: {val_acc:.4f}")
    print(f"   Val Loss: {val_loss:.4f}")

    # Buoc 7: Ve bieu do
    print("\n7. Vẽ biểu đồ...")
    plots_dir = script_dir.parent / 'outputs' / 'plots'
    plots_dir.mkdir(parents=True, exist_ok=True)
    ve_lich_su_huan_luyen(
        history_ft,
        str(plots_dir / 'mobilenetv2_training_history.png')
    )

    # Buoc 8: Grad-CAM
    print("\n8. Tạo Grad-CAM visualization...")
    from feature_engineering import visualize_gradcam
    
    gradcam_dir = script_dir.parent / 'outputs' / 'gradcam'
    gradcam_dir.mkdir(parents=True, exist_ok=True)
    
    visualize_gradcam(
        model=model,
        val_dir=VAL_DIR,
        img_size=IMG_SIZE,
        alpha=0.4,
        save_dir=gradcam_dir,
        model_type="mobilenetv2"  # Loai model de preprocessing dung
    )

    print("\nHOÀN THÀNH!")


if __name__ == "__main__":
    main()
