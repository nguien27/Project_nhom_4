import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from pathlib import Path
from sklearn.metrics import (
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    accuracy_score,
    roc_auc_score,
    confusion_matrix          # >>> CM <<<
)
from sklearn.preprocessing import label_binarize
import json
from datetime import datetime

import matplotlib.pyplot as plt 
import seaborn as sns            

from preprocessing import create_data_generators, MODEL_CONFIGS

# CONFUSION MATRI
def ve_confusion_matrix(y_true, y_pred, class_names, model_name, save_dir):
    """Ve va luu Confusion Matrix theo ten model"""
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names
    )
    plt.title(f'Confusion Matrix - {model_name}')
    plt.xlabel('Predicted label')
    plt.ylabel('True label')
    plt.tight_layout()

    save_dir.mkdir(parents=True, exist_ok=True)
    save_path = save_dir / f'{model_name.lower()}_confusion_matrix.png'
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"Da luu Confusion Matrix: {save_path}")
    return str(save_path)


def danh_gia_chi_tiet(model, val_gen, class_names, ten_model="Model", cm_dir=None):
    """Danh gia mo hinh chi tiet voi day du cac chi so"""
    print(f"\nDANH GIA CHI TIET: {ten_model}")
    print("-" * 50)
    
    # Buoc 1: Du doan tren tap validation
    print("\n1. Dang du doan tren tap validation...")
    val_gen.reset()
    y_pred_proba = model.predict(val_gen, verbose=1)
    y_pred = np.argmax(y_pred_proba, axis=1)
    y_true = val_gen.classes
    
    # Buoc 2: Accuracy + Loss
    acc = accuracy_score(y_true, y_pred)
    val_loss, _ = model.evaluate(val_gen, verbose=0)
    print(f"\n2. ACCURACY: {acc:.4f} ({acc*100:.2f}%)")
    print(f"   Val Loss: {val_loss:.4f}")
    
    # Buoc 3: Precision / Recall / F1
    prec_macro = precision_score(y_true, y_pred, average='macro')
    rec_macro = recall_score(y_true, y_pred, average='macro')
    f1_macro = f1_score(y_true, y_pred, average='macro')
    
    prec_weighted = precision_score(y_true, y_pred, average='weighted')
    rec_weighted = recall_score(y_true, y_pred, average='weighted')
    f1_weighted = f1_score(y_true, y_pred, average='weighted')
    
    print(f"\n3. PRECISION / RECALL / F1-SCORE:")
    print(f"   Macro Average:")
    print(f"     - Precision: {prec_macro:.4f}")
    print(f"     - Recall:    {rec_macro:.4f}")
    print(f"     - F1-Score:  {f1_macro:.4f}")
    print(f"   Weighted Average:")
    print(f"     - Precision: {prec_weighted:.4f}")
    print(f"     - Recall:    {rec_weighted:.4f}")
    print(f"     - F1-Score:  {f1_weighted:.4f}")
    
    # Buoc 4: Classification Report
    print(f"\n4. CLASSIFICATION REPORT:")
    print("-" * 50)
    print(classification_report(y_true, y_pred, target_names=class_names, digits=4))
    
    # Buoc 5: ROC-AUC
    n_classes = len(class_names)
    y_true_bin = label_binarize(y_true, classes=range(n_classes))
    
    try:
        roc_auc_macro = roc_auc_score(
            y_true_bin, y_pred_proba, average='macro', multi_class='ovr'
        )
        roc_auc_weighted = roc_auc_score(
            y_true_bin, y_pred_proba, average='weighted', multi_class='ovr'
        )
        print(f"5. ROC-AUC:")
        print(f"   - Macro:    {roc_auc_macro:.4f}")
        print(f"   - Weighted: {roc_auc_weighted:.4f}")
    except Exception as e:
        roc_auc_macro, roc_auc_weighted = None, None
        print(f"5. ROC-AUC: Khong tinh duoc ({e})")

    cm_path = None
    if cm_dir is not None:
        cm_path = ve_confusion_matrix(
            y_true,
            y_pred,
            class_names,
            ten_model,
            cm_dir
        )
    
    return {
        'accuracy': acc,
        'val_loss': val_loss,
        'precision_macro': prec_macro,
        'recall_macro': rec_macro,
        'f1_macro': f1_macro,
        'precision_weighted': prec_weighted,
        'recall_weighted': rec_weighted,
        'f1_weighted': f1_weighted,
        'roc_auc_macro': roc_auc_macro,
        'roc_auc_weighted': roc_auc_weighted,
        'confusion_matrix_path': cm_path
    }


if __name__ == "__main__":
    import sys
    
    current_dir = Path.cwd()
    script_dir = Path(__file__).parent
    
    possible_val_paths = [
        current_dir / 'data' / 'val',
        script_dir.parent / 'data' / 'val',
        current_dir / 'val',
        Path('val'),
    ]
    
    VAL_DIR = None
    for val_path in possible_val_paths:
        if val_path.exists():
            VAL_DIR = str(val_path)
            print(f"Da tim thay thu muc validation: {VAL_DIR}\n")
            break
    
    if VAL_DIR is None:
        print("KHONG TIM THAY THU MUC VALIDATION!")
        sys.exit(1)
      
    possible_model_dirs = [
        current_dir / 'models',
        script_dir.parent / 'models',
        Path('models'),
    ]
    
    MODEL_DIR = None
    for model_dir in possible_model_dirs:
        if model_dir.exists():
            MODEL_DIR = model_dir
            break
    
    if MODEL_DIR is None:
        print("KHONG TIM THAY THU MUC MODELS!")
        sys.exit(1)
    
    model_files = {
        'CNN': ['cnn_model.keras'],
        'MobileNetV2': ['mobilenetv2_model.keras'],
        'ResNet50': ['resnet50_model.keras'],
    }
    
    model_type_map = {
        'CNN': 'cnn',
        'MobileNetV2': 'mobilenetv2',
        'ResNet50': 'resnet50',
    }
    
    found_models = {}
    for name, filenames in model_files.items():
        for fn in filenames:
            model_path = MODEL_DIR / fn
            if model_path.exists():
                found_models[name] = str(model_path)
                break
    
    if not found_models:
        print("KHONG TIM THAY FILE MODEL NAO!")
        sys.exit(1)
    
    print("DANH GIA TAT CA MO HINH")
    print("-" * 50)

    all_results = {}
    class_names = None
    
    CM_DIR = script_dir.parent / 'outputs' / 'plots'  # >>> CM <<<
    
    for model_name, model_path in found_models.items():
        print(f"\nDANG DANH GIA: {model_name}")
        print("-" * 50)
        
        model = load_model(model_path)
        
        model_type = model_type_map.get(model_name, 'cnn')
        _, val_gen = create_data_generators(
            train_dir=VAL_DIR,
            val_dir=VAL_DIR,
            model_type=model_type,
            batch_size=32,
            seed=42
        )
        
        if class_names is None:
            class_names = val_gen.class_names
        
        results = danh_gia_chi_tiet(
            model,
            val_gen,
            class_names,
            model_name,
            cm_dir=CM_DIR       
        )
        all_results[model_name] = results
        
        del model
        tf.keras.backend.clear_session()
    
    # Luu JSON
    results_dir = script_dir.parent / 'outputs' / 'results'
    results_dir.mkdir(parents=True, exist_ok=True)
    json_file = results_dir / 'all_models_results.json'
    
    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump({
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'class_names': class_names,
            'models': all_results
        }, f, indent=2, ensure_ascii=False)
    
    print(f"\nDa luu: {json_file}")
    print("\nHOAN THANH!")
