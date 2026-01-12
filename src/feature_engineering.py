import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.models import Model
from PIL import Image
from pathlib import Path
import matplotlib.pyplot as plt

from preprocessing import preprocess_image, center_crop_resize, MODEL_CONFIGS

tf.config.run_functions_eagerly(True)  # Bat Eager Execution cho Grad-CAM


def tim_layer_conv_cuoi(model):
    """Tìm layer Conv2D cuối cùng trong mô hình"""
    # Lay danh sach ten cac layer Conv2D
    conv_names = [l.name for l in model.layers if isinstance(l, tf.keras.layers.Conv2D)]
    if not conv_names:
        raise ValueError("Không có layer Conv2D trong model.")
    return conv_names[-1]  # Tra ve layer cuoi cung


def grad_cam_train_model(model, img_array, layer_name, class_index):
    """Tính toán Grad-CAM cho một ảnh và một lớp cụ thể"""
    x = tf.convert_to_tensor(img_array, dtype=tf.float32)  # Chuyen sang tensor
    
    conv_layer = model.get_layer(layer_name)  # Lay layer convolution
    # Tao model moi de lay output cua conv layer va prediction
    grad_model = Model(inputs=model.inputs, outputs=[conv_layer.output, model.outputs[0]])
    
    # Su dung GradientTape de tinh gradient
    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(x, training=False)  # Chay forward pass
        tape.watch(conv_out)  # Theo doi conv_out
        loss = preds[:, class_index]  # Lay gia tri du doan cho class can visualize
    
    grads = tape.gradient(loss, conv_out)  # Tinh gradient
    
    if grads is None:
        raise ValueError(f"grads=None ở layer '{layer_name}'. Thử layer Conv2D khác hoặc bật eager.")
    
    # Tinh trong so trung binh cua gradient theo spatial dimensions
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))
    cam = tf.reduce_sum(conv_out[0] * weights, axis=-1)  # Tinh CAM
    cam = tf.maximum(cam, 0)  # Ap dung ReLU
    cam = cam / (tf.reduce_max(cam) + 1e-8)  # Normalize ve [0, 1]
    
    return cam.numpy()


def overlay_heatmap(img_uint8_rgb, heatmap, alpha=0.4):
    """Chồng heatmap lên ảnh gốc"""
    # Resize heatmap ve cung kich thuoc voi anh goc
    heatmap_resized = cv2.resize(heatmap, (img_uint8_rgb.shape[1], img_uint8_rgb.shape[0]))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)  # Chuyen sang uint8
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)  # Ap dung colormap
    
    img_bgr = cv2.cvtColor(img_uint8_rgb, cv2.COLOR_RGB2BGR)  # Chuyen RGB sang BGR
    overlay_bgr = cv2.addWeighted(img_bgr, 1 - alpha, heatmap_color, alpha, 0)  # Chong 2 anh
    overlay_rgb = cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB)  # Chuyen lai sang RGB
    
    return heatmap_resized, overlay_rgb


def lay_1_anh_moi_lop(val_dir, class_names, duoi_anh=(".jpg", ".jpeg", ".png")):
    """Lấy 1 ảnh đại diện từ mỗi lớp"""
    val_dir = Path(val_dir)  # Chuyen thanh Path object
    ds = {}  # Dictionary luu ket qua
    for c in class_names:
        folder = val_dir / c  # Duong dan thu muc lop
        if not folder.exists():
            continue
        # Lay danh sach file anh trong thu muc
        files = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in duoi_anh]
        if files:
            ds[c] = str(files[3])  # Lay anh thu 4
    return ds


def visualize_gradcam(model, val_dir, img_size=(224, 224), layer_name=None, 
                      class_names=None, alpha=0.4, save_dir=None, model_type="cnn"):
    """Visualize Grad-CAM cho tất cả các lớp"""
    # Tu dong xac dinh thu muc luu
    if save_dir is None:
        script_dir = Path(__file__).parent  # Thu muc chua file hien tai
        save_dir = script_dir.parent / 'outputs' / 'gradcam'
        save_dir.mkdir(parents=True, exist_ok=True)  # Tao thu muc neu chua co
    else:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
    
    # Build model bang cach goi voi input gia
    _ = model(tf.zeros((1, img_size[0], img_size[1], 3), dtype=tf.float32), training=False)
    
    # Tu dong lay layer Conv2D cuoi neu khong chi dinh
    if layer_name is None:
        layer_name = tim_layer_conv_cuoi(model)
    
    # Tu dong lay class_names tu thu muc
    if class_names is None:
        val_path = Path(val_dir)
        class_names = sorted([d.name for d in val_path.iterdir() if d.is_dir()])
    
    print("Class names:", class_names)
    print("Grad-CAM layer:", layer_name)
    print(f"Preprocessing: center-crop + normalize (model_type={model_type})")
    
    # Lay anh dai dien cho moi lop
    anh_dai_dien = lay_1_anh_moi_lop(val_dir, class_names)
    print("\nẢnh đại diện mỗi lớp:")
    for k, v in anh_dai_dien.items():
        print(f"- {k}: {v}")
    
    # Chay Grad-CAM cho tung anh
    for lop, anh_path in anh_dai_dien.items():
        pil_img = Image.open(anh_path)  # Mo anh bang PIL
        
        # Lay anh goc de hien thi (center-crop nhung khong normalize)
        img_display = center_crop_resize(pil_img, img_size)
        img_uint8 = np.uint8(img_display)  # Chuyen sang uint8
        
        # Preprocess cho model
        x = preprocess_image(pil_img, model_type=model_type, target_size=img_size)
        
        # Du doan
        pred = model(x, training=False).numpy()[0]
        pred_class = int(np.argmax(pred))  # Lay class du doan
        pred_name = class_names[pred_class]  # Ten lop du doan
        pred_conf = float(pred[pred_class])  # Do tin cay
        
        # Tao figure de ve
        plt.figure(figsize=(20, 4))
        plt.suptitle(f"Ảnh thuộc lớp: {lop} | Dự đoán: {pred_name} (conf={pred_conf:.3f})", y=1.05)
        
        # Cot 1: Anh goc
        plt.subplot(1, 4, 1)
        plt.imshow(img_uint8)
        plt.title("Ảnh gốc")
        plt.axis("off")
        
        # Cot 2-4: Grad-CAM cho tung lop
        for i, cname in enumerate(class_names):
            heatmap = grad_cam_train_model(model, x, layer_name, class_index=i)
            heatmap_resized, overlay = overlay_heatmap(img_uint8, heatmap, alpha=alpha)
            
            plt.subplot(1, 4, i + 2)
            plt.imshow(overlay)
            plt.title(f"Grad-CAM: {cname}\nscore={pred[i]:.3f}")
            plt.axis("off")
        
        plt.tight_layout()  # Tu dong dieu chinh layout
        
        # Luu anh
        save_file = save_dir / f"gradcam_class_{lop}.png"
        plt.savefig(str(save_file), dpi=300, bbox_inches='tight')
        print(f"Đã lưu: {save_file}")
        
        plt.show()


if __name__ == "__main__":
    import sys
    from tensorflow.keras.models import load_model
    
    current_dir = Path.cwd()  # Lay thu muc hien tai
    script_dir = Path(__file__).parent  # Lay thu muc chua script
    
    # Danh sach cac duong dan co the chua validation
    possible_val_paths = [
        current_dir / 'data' / 'val',
        script_dir.parent / 'data' / 'val',
        current_dir / 'val',
        Path('val'),
    ]
    
    # Tim thu muc validation
    VAL_DIR = None
    for val_path in possible_val_paths:
        if val_path.exists():
            VAL_DIR = str(val_path)
            print(f"Đã tìm thấy thư mục validation: {VAL_DIR}\n")
            break
    
    if VAL_DIR is None:
        print("KHÔNG TÌM THẤY THƯ MỤC VALIDATION!")
        sys.exit(1)  # Thoat voi ma loi 1
    
    # Tim file model
    possible_model_paths = [
        current_dir / 'models' / 'cnn_model.keras',
        script_dir.parent / 'models' / 'cnn_model.keras',
        Path('models/cnn_model.keras'),
    ]
    
    MODEL_PATH = None
    for model_path in possible_model_paths:
        if model_path.exists():
            MODEL_PATH = str(model_path)
            print(f"Đã tìm thấy model: {MODEL_PATH}\n")
            break
    
    if MODEL_PATH is None:
        print("KHÔNG TÌM THẤY FILE MODEL!")
        sys.exit(1)
    
    print("GRAD-CAM FEATURE EXTRACTION & VISUALIZATION")
    print("-" * 50)
    
    print("\nĐang load model...")
    model = load_model(MODEL_PATH)  # Tai model tu file
    print("Đã load model thành công!")
    
    print("\nĐang tạo Grad-CAM visualization...")
    visualize_gradcam(
        model=model,
        val_dir=VAL_DIR,
        img_size=(224, 224),
        alpha=0.4
    )
    
    print("\nHoàn thành!")
