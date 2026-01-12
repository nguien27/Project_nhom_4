import os
import random
import warnings
import numpy as np
import tensorflow as tf
from pathlib import Path
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import matplotlib.pyplot as plt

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

# Dam bao deterministic
os.environ['TF_DETERMINISTIC_OPS'] = '1'  # Co dinh thu tu operations
tf.config.threading.set_inter_op_parallelism_threads(1)  # Tat multithreading
tf.config.threading.set_intra_op_parallelism_threads(1)

# Cau hinh
CONFIG = MODEL_CONFIGS["cnn"]  # Lay cau hinh cho CNN
IMG_SIZE = CONFIG["img_size"]  # Kich thuoc anh: (224, 224)
BATCH_SIZE = 64  # So anh moi batch
EPOCHS = 70  # So epoch toi da
NUM_CLASSES = 3  # So lop phan loai
LR_CNN = 1e-3  # Learning rate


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


def tao_cnn_co_ban(input_shape=(224, 224, 3), num_classes=3):
    """Tao mo hinh CNN co ban 4 lop convolution"""
    model = Sequential([
        # Block 1: 32 filters
        Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),  # Lop conv dau tien
        MaxPooling2D(2, 2),  # Giam kich thuoc feature map

        # Block 2: 64 filters
        Conv2D(64, (3, 3), activation='relu'),  # Tang so filter
        MaxPooling2D(2, 2),

        # Block 3: 128 filters
        Conv2D(128, (3, 3), activation='relu'),  # Hoc dac trung cap cao
        MaxPooling2D(2, 2),

        # Block 4: 256 filters
        Conv2D(256, (3, 3), activation='relu'),  # Dac trung truu tuong
        MaxPooling2D(2, 2),

        # Fully connected
        Flatten(),  # Chuyen tensor 2D thanh 1D
        Dense(512, activation='relu'),  # Lop fully connected
        Dropout(0.5),  # Dropout 50% de giam overfitting
        Dense(num_classes, activation='softmax'),  # Lop output
    ])

    return model


def tao_data_generators():
    """Tao data generators tu preprocessing.py"""
    return create_data_generators(
        train_dir=TRAIN_DIR,
        val_dir=VAL_DIR,
        model_type="cnn",  # Loai model de chon cach normalize
        batch_size=BATCH_SIZE,
        seed=SEED
    )


def ve_lich_su_huan_luyen(history, save_path='training_history.png'):
    """Ve bieu do loss va accuracy qua cac epoch"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))  # Tao figure voi 2 subplot
    
    # Bieu do 1: Accuracy
    axes[0].plot(history.history['accuracy'], label='Train Accuracy', linewidth=2)
    axes[0].plot(history.history['val_accuracy'], label='Val Accuracy', linewidth=2)
    axes[0].set_title('Độ Chính Xác Qua Các Epoch', fontsize=14)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Bieu do 2: Loss
    axes[1].plot(history.history['loss'], label='Train Loss', linewidth=2)
    axes[1].plot(history.history['val_loss'], label='Val Loss', linewidth=2)
    axes[1].set_title('Loss Qua Các Epoch', fontsize=14)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()  # Tu dong dieu chinh layout
    plt.savefig(save_path, dpi=300, bbox_inches='tight')  # Luu bieu do
    plt.show()
    print(f"Đã lưu biểu đồ: {save_path}")


def main():
    """Ham chinh de huan luyen mo hinh CNN"""
    
    print("HUẤN LUYỆN MÔ HÌNH CNN - NHÓM 4")
    print("-" * 50)
    
    # Kiem tra duong dan du lieu
    if TRAIN_DIR is None or not Path(TRAIN_DIR).exists():
        print("\nKHONG TIM THAY THU MUC DU LIEU!")
        return
    
    print(f"\nDu lieu train: {TRAIN_DIR}")
    print(f"Du lieu val: {VAL_DIR}")
    
    # Buoc 1: Tao data generators
    print("\n1. Tạo data generators...")
    train_gen, val_gen = tao_data_generators()
    print(f"   Train samples: {train_gen.n}")  # So mau train
    print(f"   Val samples: {val_gen.n}")  # So mau validation
    print(f"   Class indices: {train_gen.class_indices}")
    
    # Buoc 2: Tao mo hinh
    print("\n2. Tạo mô hình CNN...")
    model_cnn = tao_cnn_co_ban(
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),  # Kich thuoc anh + 3 kenh mau
        num_classes=NUM_CLASSES
    )
    print('Đã tạo mô hình CNN cơ bản.')
    
    # Buoc 3: Compile mo hinh
    model_cnn.compile(
        optimizer=Adam(learning_rate=LR_CNN),  # Su dung Adam optimizer
        loss='categorical_crossentropy',  # Ham loss cho phan loai da lop
        metrics=['accuracy'],
    )
    
    print('\n3. Cấu trúc mô hình CNN:')
    model_cnn.summary()  # Hien thi cau truc mo hinh
    
    # Buoc 4: Thiet lap callbacks
    print("\n4. Thiết lập callbacks...")
    cb = [
        EarlyStopping(
            monitor='val_loss',  # Theo doi validation loss
            patience=10,  # Cho 10 epochs khong cai thien
            restore_best_weights=True,  # Khoi phuc trong so tot nhat
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.2,  # Giam LR xuong 20%
            patience=5,  # Cho 5 epochs khong cai thien
            min_lr=1e-7,  # Learning rate toi thieu
            verbose=1
        ),
    ]
    
    # Buoc 5: Huan luyen
    print('\n5. Bắt đầu huấn luyện CNN')
    print("-" * 50)
    print(f'\nTổng số tham số: {model_cnn.count_params():,}')  # In so tham so
    
    print('\nBắt đầu huấn luyện...')
    history_cnn = model_cnn.fit(
        train_gen,  # Data generator cho training
        validation_data=val_gen,  # Data generator cho validation
        epochs=EPOCHS,
        callbacks=cb,
        verbose=1
    )
    
    print("\nHOÀN THÀNH HUẤN LUYỆN")
    print("-" * 50)
    
    # Buoc 6: Ve bieu do
    print("\n6. Vẽ lịch sử huấn luyện...")
    script_dir = Path(__file__).parent
    plots_dir = script_dir.parent / 'outputs' / 'plots'
    plots_dir.mkdir(parents=True, exist_ok=True)  # Tao thu muc neu chua co
    ve_lich_su_huan_luyen(history_cnn, str(plots_dir / 'cnn_training_history.png'))
    
    # Buoc 7: Danh gia
    print("\n7. Đánh giá trên tập validation:")
    val_loss, val_accuracy = model_cnn.evaluate(val_gen, verbose=0)  # Danh gia
    print(f"   Val Loss: {val_loss:.4f}")
    print(f"   Val Accuracy: {val_accuracy:.4f}")
    
    # Buoc 8: Grad-CAM
    print("\n8. Tạo Grad-CAM visualization...")
    from feature_engineering import visualize_gradcam
    
    gradcam_dir = script_dir.parent / 'outputs' / 'gradcam'
    gradcam_dir.mkdir(parents=True, exist_ok=True)
    
    visualize_gradcam(
        model=model_cnn,
        val_dir=VAL_DIR,
        img_size=IMG_SIZE,
        alpha=0.4,
        save_dir=gradcam_dir
    )
    print("   Đã tạo xong Grad-CAM visualization!")
    
    # Buoc 9: Luu mo hinh
    models_dir = script_dir.parent / 'models'
    models_dir.mkdir(exist_ok=True)
    
    model_save_path = models_dir / 'cnn_model.keras'
    model_cnn.save(str(model_save_path))  # Luu model ra file
    print(f'\n9. Đã lưu mô hình CNN tại: {model_save_path}')
    
    # In ket qua cuoi cung
    print(f'\nKết quả cuối cùng:')
    print(f'- Val Accuracy: {val_accuracy:.3f}')
    print(f'- Val Loss: {val_loss:.3f}')
    
    print("\nHoan thanh!")


if __name__ == "__main__":
    main()
