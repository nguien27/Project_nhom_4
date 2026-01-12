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
from tensorflow.keras.applications import ResNet50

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

# Cau hinh deterministic cho TensorFlow
os.environ['TF_DETERMINISTIC_OPS'] = '1'
tf.config.threading.set_inter_op_parallelism_threads(1)  # Gioi han thread
tf.config.threading.set_intra_op_parallelism_threads(1)

# Cau hinh model
CONFIG = MODEL_CONFIGS["resnet50"]  # Lay cau hinh cho ResNet50
IMG_SIZE = CONFIG["img_size"]  # Kich thuoc anh: (224, 224)
BATCH_SIZE = 32  # So anh moi batch
EPOCHS = 50  # So epoch toi da
NUM_CLASSES = 3  # So lop phan loai

LR_HEAD = 1e-3  # Learning rate cho train head
LR_FINE_TUNE = 1e-5  # Learning rate cho fine-tune (nho hon)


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
        model_type="resnet50",  # Loai model de chon cach normalize
        batch_size=BATCH_SIZE,
        seed=SEED
    )


def tao_resnet50_finetune(input_shape=(224, 224, 3), num_classes=3):
    """Tao mo hinh ResNet50 voi transfer learning"""
    # Load ResNet50 pretrained tren ImageNet
    base_model = ResNet50(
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
    axes[0].plot(history.history['accuracy'], label='Train Accuracy')
    axes[0].plot(history.history['val_accuracy'], label='Val Accuracy')
    axes[0].set_title('Accuracy')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Bieu do 2: Loss
    axes[1].plot(history.history['loss'], label='Train Loss')
    axes[1].plot(history.history['val_loss'], label='Val Loss')
    axes[1].set_title('Loss')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()  # Tu dong dieu chinh layout
    plt.savefig(save_path, dpi=300)  # Luu bieu do
    plt.show()


def main():
    """Ham chinh de huan luyen ResNet50"""
    print("HUẤN LUYỆN RESNET50 FINE-TUNING - NHÓM 4")
    print("-" * 50)

    # Kiem tra duong dan du lieu
    if TRAIN_DIR is None:
        print("KHÔNG TÌM THẤY DỮ LIỆU!")
        return

    # Buoc 1: Tao data generators
    train_gen, val_gen = tao_data_generators()

    # Buoc 2: Tao mo hinh
    model, base_model = tao_resnet50_finetune(
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
        num_classes=NUM_CLASSES
    )

    # Compile mo hinh
    model.compile(
        optimizer=Adam(learning_rate=LR_HEAD),  # Su dung Adam optimizer
        loss='categorical_crossentropy',  # Ham loss cho phan loai da lop
        metrics=['accuracy']
    )

    # Thiet lap callbacks
    callbacks = [
        EarlyStopping(
            monitor='val_loss',  # Theo doi validation loss
            patience=8,  # Cho 8 epochs khong cai thien
            restore_best_weights=True,  # Khoi phuc trong so tot nhat
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.2,  # Giam LR xuong 20%
            patience=4,
            min_lr=1e-7,
            verbose=1
        ),
    ]

    # Phase 1: Train classifier head
    print("\n[1] Training classifier head...")
    history_head = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1
    )

    # Phase 2: Fine-tuning
    print("\n[2] Fine-tuning ResNet50...")

    # Mo khoa 30 layers cuoi cua backbone
    for layer in base_model.layers[-30:]:
        layer.trainable = True  # Cho phep train

    # Compile lai voi learning rate nho hon
    model.compile(
        optimizer=Adam(learning_rate=LR_FINE_TUNE),  # LR nho hon de fine-tune
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    history_ft = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS // 2,  # Nua so epoch
        callbacks=callbacks,
        verbose=1
    )

    # Luu model
    script_dir = Path(__file__).parent
    models_dir = script_dir.parent / 'models'
    models_dir.mkdir(exist_ok=True)  # Tao thu muc neu chua co

    model_path = models_dir / 'resnet50_model.keras'
    model.save(model_path)  # Luu model ra file
    print(f"\nĐã lưu model tại: {model_path}")

    # Danh gia tren tap validation
    val_loss, val_acc = model.evaluate(val_gen, verbose=0)  # Danh gia
    print(f"\nVal Accuracy: {val_acc:.4f}")
    print(f"Val Loss: {val_loss:.4f}")

    # Ve bieu do
    plots_dir = script_dir.parent / 'outputs' / 'plots'
    plots_dir.mkdir(parents=True, exist_ok=True)  # Tao thu muc neu chua co
    ve_lich_su_huan_luyen(
        history_ft,
        str(plots_dir / 'resnet50_training_history.png')
    )

    # Tao Grad-CAM visualization
    print("\nTạo Grad-CAM visualization...")
    from feature_engineering import visualize_gradcam
    
    gradcam_dir = script_dir.parent / 'outputs' / 'gradcam'
    gradcam_dir.mkdir(parents=True, exist_ok=True)
    
    visualize_gradcam(
        model=model,
        val_dir=VAL_DIR,
        img_size=IMG_SIZE,
        alpha=0.4,
        save_dir=gradcam_dir,
        model_type="resnet50"  # Loai model de preprocessing dung
    )

    print("\nHOÀN THÀNH!")


if __name__ == "__main__":
    main()
