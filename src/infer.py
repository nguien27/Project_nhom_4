# src/infer.py
"""
Module inference dùng chung cho web:
- Load model 1 lần
- Load class_names.json
- Predict top-k
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Any

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model


# Cache để server load 1 lần
#_MODEL_CACHE = None
_MODEL_CACHE: Dict[str, tf.keras.Model] = {}
_CLASS_NAMES_CACHE: List[str] | None = None


def load_model_once(model_path: str):
    global _MODEL_CACHE
    model_path = str(Path(model_path))

    if model_path not in _MODEL_CACHE:
        print(f"🔄 Loading model: {model_path}")
        _MODEL_CACHE[model_path] = load_model(
            model_path,
            compile=False   # ⭐ BẮT BUỘC cho ResNet + CAM
        )

        # build model
        _ = _MODEL_CACHE[model_path](
            tf.zeros((1, 224, 224, 3)), training=False
        )

    return _MODEL_CACHE[model_path]

def load_class_names_once(class_names_path: str) -> List[str]:
    """
    Load class_names.json 1 lần (cache).
    """
    global _CLASS_NAMES_CACHE
    if _CLASS_NAMES_CACHE is None:
        class_names_path = str(Path(class_names_path))
        with open(class_names_path, "r", encoding="utf-8") as f:
            _CLASS_NAMES_CACHE = json.load(f)

        # sanity check
        if not isinstance(_CLASS_NAMES_CACHE, list) or not _CLASS_NAMES_CACHE:
            raise ValueError("class_names.json không hợp lệ (phải là list không rỗng).")

    return _CLASS_NAMES_CACHE


def predict_topk(model, x: np.ndarray, class_names: List[str], topk: int = 3) -> Dict[str, Any]:
    """
    Predict top-k cho 1 ảnh đã preprocess.
    """
    if not isinstance(x, np.ndarray):
        x = np.array(x, dtype=np.float32)

    x = x.astype(np.float32)
    if x.ndim != 4 or x.shape[0] != 1:
        raise ValueError("x phải có shape (1,H,W,3).")

    # dự đoán
    probs = model.predict(x, verbose=0)[0]  # (num_classes,)
    probs = np.asarray(probs, dtype=np.float32)

    if len(probs) != len(class_names):
        raise ValueError(
            f"Số output ({len(probs)}) != số class_names ({len(class_names)})."
        )

    # top-k
    k = int(min(max(topk, 1), len(probs)))
    idxs = np.argsort(probs)[::-1][:k]

    pred_idx = int(idxs[0])
    pred_label = class_names[pred_idx]
    pred_conf = float(probs[pred_idx])

    topk_list = [{"label": class_names[int(i)], "prob": float(probs[int(i)])} for i in idxs]

    return {
        "pred_label": pred_label,
        "pred_conf": pred_conf,
        "topk": topk_list,
    }

MODEL_VERSION = "cnn_v7"

# Đường dẫn mặc định cho model và class_names (dùng cho test_infer.py)
_DEFAULT_MODEL_PATH = None
_DEFAULT_CLASS_PATH = None


def _get_default_paths():
    """Tìm đường dẫn mặc định cho model và class_names"""
    global _DEFAULT_MODEL_PATH, _DEFAULT_CLASS_PATH
    if _DEFAULT_MODEL_PATH is None:
        script_dir = Path(__file__).parent
        models_dir = script_dir.parent / "models"
        _DEFAULT_MODEL_PATH = str(models_dir / "best_cnn_model.keras")
        _DEFAULT_CLASS_PATH = str(models_dir / "class_names.json")
    return _DEFAULT_MODEL_PATH, _DEFAULT_CLASS_PATH


def load_model_once_default():
    """Load model với đường dẫn mặc định (cho test_infer.py)"""
    model_path, _ = _get_default_paths()
    return load_model_once(model_path)


def load_class_names():
    """Load class_names với đường dẫn mặc định (cho test_infer.py)"""
    _, class_path = _get_default_paths()
    return load_class_names_once(class_path)


def predict(x, topk=3, model=None, class_names=None):
    """
    Hàm predict đơn giản (backward compatible với test_infer.py)
    """
    if model is None:
        model = load_model_once_default()
    if class_names is None:
        class_names = load_class_names()
    
    result = predict_topk(model, x, class_names, topk=topk)
    result["model_version"] = MODEL_VERSION
    result["probs"] = [item["prob"] for item in result["topk"]]
    return result


# ======================= GRAD-CAM FOR INFERENCE =======================
import cv2
from tensorflow.keras.models import Model

def get_last_conv_layer_name(model) -> str:
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer.name
    raise ValueError("Không tìm thấy Conv2D layer.")

def compute_gradcam(model, img_array: np.ndarray, class_index: int, layer_name: str = None) -> np.ndarray:
    """
    Tính Grad-CAM heatmap cho một ảnh.
    
    Args:
        model: Keras model đã load
        img_array: Ảnh đã preprocess, shape (1, H, W, 3)
        class_index: Index của class cần visualize
        layer_name: Tên layer Conv2D (None = tự động lấy layer cuối)
    
    Returns:
        heatmap: numpy array shape (H, W), giá trị [0, 1]
    """
    if layer_name is None:
        layer_name = get_last_conv_layer_name(model)
    
    # Tạo model để lấy output của conv layer và prediction
    conv_layer = model.get_layer(layer_name)
    grad_model = Model(inputs=model.inputs, outputs=[conv_layer.output, model.outputs[0]])
    
    # Tính gradient
    x = tf.convert_to_tensor(img_array, dtype=tf.float32)
    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(x, training=False)
        tape.watch(conv_out)
        loss = preds[:, class_index]
    
    grads = tape.gradient(loss, conv_out)
    if grads is None:
        raise ValueError(f"Không thể tính gradient cho layer '{layer_name}'")
    
    # Tính trọng số và CAM
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))
    cam = tf.reduce_sum(conv_out[0] * weights, axis=-1)
    cam = tf.maximum(cam, 0)  # ReLU
    cam = cam / (tf.reduce_max(cam) + 1e-8)  # Normalize
    
    # Resize về kích thước ảnh gốc
    heatmap = cam.numpy()
    heatmap = cv2.resize(heatmap, (img_array.shape[2], img_array.shape[1]))
    
    return heatmap


def create_gradcam_overlay(img_array: np.ndarray, heatmap: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """
    Tạo ảnh overlay Grad-CAM lên ảnh gốc.
        """
    # Convert ảnh về uint8
    img_uint8 = (img_array[0] * 255).astype(np.uint8)
    
    # Tạo heatmap màu
    heatmap_uint8 = (heatmap * 255).astype(np.uint8)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
    
    # Overlay
    overlay = (img_uint8 * (1 - alpha) + heatmap_color * alpha).astype(np.uint8)
    
    return overlay


def predict_with_gradcam(
    model, 
    x: np.ndarray, 
    class_names: List[str], 
    topk: int = 3,
    alpha: float = 0.4
) -> Dict[str, Any]:
    """
    Predict với Grad-CAM visualization.
    """
    import base64
    import io
    from PIL import Image
    
    # Predict bình thường
    result = predict_topk(model, x, class_names, topk=topk)
    
    # Tính Grad-CAM cho predicted class
    pred_idx = class_names.index(result["pred_label"])
    heatmap = compute_gradcam(model, x, pred_idx)
    overlay = create_gradcam_overlay(x, heatmap, alpha=alpha)
    
    # Convert overlay sang base64
    img_pil = Image.fromarray(overlay)
    buffer = io.BytesIO()
    img_pil.save(buffer, format="PNG")
    buffer.seek(0)
    gradcam_base64 = base64.b64encode(buffer.getvalue()).decode("utf-8")
    
    result["gradcam_base64"] = gradcam_base64
    
    return result
# ======================= SCORE-CAM =======================

def compute_scorecam(model, img_array, class_index, layer_name=None, max_maps=32):
    """
    Tính Score-CAM (phù hợp ResNet50).
    """
    if layer_name is None:
        layer_name = get_last_conv_layer_name(model)

    conv_layer = model.get_layer(layer_name)
    activation_model = Model(inputs=model.input, outputs=conv_layer.output)

    activations = activation_model(img_array)[0]  # (H,W,C)
    H, W, C = activations.shape

    scores = []

    for i in range(min(C, max_maps)):
        fmap = activations[:, :, i]
        fmap = np.maximum(fmap, 0)
        fmap = fmap / (np.max(fmap) + 1e-8)

        fmap_resized = cv2.resize(fmap, (img_array.shape[2], img_array.shape[1]))
        masked_img = img_array.copy()
        masked_img[0] *= fmap_resized[..., np.newaxis]

        prob = model.predict(masked_img, verbose=0)[0][class_index]
        scores.append(prob * fmap_resized)

    cam = np.sum(scores, axis=0)
    cam = cam / (np.max(cam) + 1e-8)
    return cam

def predict_with_scorecam(model, x, class_names, topk=3, alpha=0.4):
    import base64, io
    from PIL import Image

    result = predict_topk(model, x, class_names, topk)
    pred_idx = class_names.index(result["pred_label"])

    heatmap = compute_scorecam(model, x, pred_idx)
    overlay = create_gradcam_overlay(x, heatmap, alpha)

    img_pil = Image.fromarray(overlay)
    buf = io.BytesIO()
    img_pil.save(buf, format="PNG")
    buf.seek(0)

    result["scorecam_base64"] = base64.b64encode(buf.read()).decode("utf-8")
    
    regions = scorecam_regions(heatmap, grid_size=8)
    result["regions"] = regions[:10]   # top 10 vùng ảnh hưởng nhất
    
    return result

def scorecam_regions(scorecam_map, grid_size=8):
    """
    Chia Score-CAM heatmap thành các vùng và tính % đóng góp

    Args:
        scorecam_map: np.ndarray (H, W)
        grid_size: số ô mỗi chiều (ví dụ 8x8)

    Returns:
        List các vùng với (row, col, score)
    """
    h, w = scorecam_map.shape

    # Chuẩn hóa
    scorecam_map = np.maximum(scorecam_map, 0)
    scorecam_map /= (scorecam_map.sum() + 1e-8)

    cell_h = h // grid_size
    cell_w = w // grid_size

    regions = []

    for i in range(grid_size):
        for j in range(grid_size):
            y1, y2 = i * cell_h, (i + 1) * cell_h
            x1, x2 = j * cell_w, (j + 1) * cell_w

            region_score = scorecam_map[y1:y2, x1:x2].sum()

            if region_score > 0:
                regions.append({
                    "row": i,
                    "col": j,
                    "score": float(region_score)
                })

    # Sắp xếp giảm dần
    regions.sort(key=lambda x: x["score"], reverse=True)
    
    return regions
