import matplotlib.pyplot as plt
from pathlib import Path
import random
import json
from datetime import datetime
from tensorflow.keras.preprocessing.image import load_img
from preprocessing import dem_anh_theo_lop


def ve_phan_bo_du_lieu(train_dir, val_dir, save_path=None):
    """Ve bieu do phan bo so luong anh trong tung lop"""
    train_counts = dem_anh_theo_lop(train_dir)  # Dem anh trong tap train
    val_counts = dem_anh_theo_lop(val_dir)  # Dem anh trong tap validation
    
    plt.figure(figsize=(12, 5))  # Tao figure voi kich thuoc 12x5 inch
    
    # Bieu do 1: Tap Train
    plt.subplot(1, 2, 1)  # Chia thanh 1 hang 2 cot, chon o thu 1
    plt.bar(train_counts.keys(), train_counts.values(), color=["green", "orange", "red"])
    plt.title("Phân bố dữ liệu - Tập Train")  # Tieu de bieu do
    plt.ylabel("Số lượng ảnh")
    plt.xlabel("Lớp")
    
    # Bieu do 2: Tap Validation
    plt.subplot(1, 2, 2)  # Chon o thu 2
    plt.bar(val_counts.keys(), val_counts.values(), color=["green", "orange", "red"])
    plt.title("Phân bố dữ liệu - Tập Validation")
    plt.ylabel("Số lượng ảnh")  # Nhan truc Y
    plt.xlabel("Lớp")
    
    plt.tight_layout()  # Tu dong dieu chinh layout
    
    # Tu dong xac dinh duong dan luu
    if save_path is None:
        script_dir = Path(__file__).parent  # Thu muc chua file hien tai
        plots_dir = script_dir.parent / 'outputs' / 'plots'
        plots_dir.mkdir(parents=True, exist_ok=True)  # Tao thu muc neu chua co
        save_path = plots_dir / 'data_distribution.png'
    
    plt.savefig(str(save_path), dpi=300, bbox_inches='tight')  # Luu bieu do
    plt.show()  # Hien thi bieu do
    print(f"Đã lưu biểu đồ: {save_path}")
    
    return {'train': train_counts, 'val': val_counts}  # Tra ve thong ke


def hien_thi_anh_mau(train_dir, so_anh_moi_lop=1, seed=42, save_path=None):
    """Hien thi anh mau tu moi lop de quan sat du lieu"""
    random.seed(seed)  # Dat seed de ket qua co the tai tao
    train_dir = Path(train_dir)  # Chuyen thanh Path object
    lop_list = sorted([d for d in train_dir.iterdir() if d.is_dir()])  # Lay danh sach cac lop
    
    # Kiem tra neu khong co lop nao
    if not lop_list:
        return print("Không tìm thấy thư mục lớp trong", train_dir)
    
    plt.figure(figsize=(5 * len(lop_list), 5 * so_anh_moi_lop))  # Tao figure
    i = 1  # Bien dem vi tri subplot
    
    # Duyet qua tung lop
    for lop in lop_list:
        # Lay danh sach file anh trong lop
        files = [p for p in lop.iterdir() if p.suffix.lower() in ('.jpg', '.jpeg', '.png')]
        
        if not files:
            print(f"Lớp {lop.name}: không có ảnh hợp lệ")
            continue
        
        # Hien thi so_anh_moi_lop anh cho moi lop
        for _ in range(so_anh_moi_lop):
            p = random.choice(files)  # Chon ngau nhien 1 anh
            plt.subplot(so_anh_moi_lop, len(lop_list), i)  # Tao subplot
            i += 1
            plt.imshow(load_img(p))  # Hien thi anh
            plt.title(f"{lop.name}\n{p.name}")  # Tieu de: ten lop va ten file
            plt.axis("off")  # An truc toa do
    
    plt.tight_layout()
    
    if save_path is None:
        script_dir = Path(__file__).parent
        plots_dir = script_dir.parent / 'outputs' / 'plots'
        plots_dir.mkdir(parents=True, exist_ok=True)
        save_path = plots_dir / 'sample_images.png'
    
    plt.savefig(str(save_path), dpi=300, bbox_inches='tight')  # Luu anh ra file
    print(f"Đã lưu ảnh mẫu: {save_path}")
    plt.show()


def luu_eda_json(train_counts, val_counts, save_path=None):
    """Luu ket qua EDA ra file JSON"""
    # Tu dong xac dinh duong dan luu
    if save_path is None:
        script_dir = Path(__file__).parent
        results_dir = script_dir.parent / 'outputs' / 'results'  # Thu muc luu ket qua
        results_dir.mkdir(parents=True, exist_ok=True)
        save_path = results_dir / 'eda_results.json'
    
    # Tao dictionary chua ket qua EDA
    data = {
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),  # Thoi gian thuc hien
        'dataset': {
            'train': {
                'total': sum(train_counts.values()),  # Tong so anh train
                'per_class': train_counts  # So anh theo tung lop
            },
            'val': {
                'total': sum(val_counts.values()),  # Tong so anh validation
                'per_class': val_counts
            },
            'total': sum(train_counts.values()) + sum(val_counts.values())  # Tong tat ca
        },
        'class_names': sorted(train_counts.keys()),  # Danh sach ten lop
        'num_classes': len(train_counts)  # So luong lop
    }
    
    # Ghi du lieu ra file JSON
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)  # Luu voi encoding UTF-8
    
    print(f"Da luu EDA JSON: {save_path}")
    return str(save_path)


if __name__ == "__main__":
    import sys
    from pathlib import Path
    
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
            print(f"Da tim thay du lieu tai: {TRAIN_DIR}\n")
            break
    
    # Thoat neu khong tim thay du lieu
    if TRAIN_DIR is None:
        print("KHONG TIM THAY THU MUC DU LIEU!")
        print(f"\nThu muc hien tai: {current_dir}")
        sys.exit(1)  # Thoat voi ma loi 1
    
    print("PHÂN TÍCH DỮ LIỆU KHÁM PHÁ (EDA)")
    print("-" * 40)
    
    # Buoc 1: Ve bieu do phan bo du lieu
    print("\n1. Vẽ biểu đồ phân bố dữ liệu...")
    counts = ve_phan_bo_du_lieu(TRAIN_DIR, VAL_DIR)
    
    # Buoc 2: Hien thi anh mau
    print("\n2. Hiển thị ảnh mẫu...")
    hien_thi_anh_mau(TRAIN_DIR, so_anh_moi_lop=1)
    
    # Buoc 3: Luu ket qua ra JSON
    print("\n3. Lưu kết quả EDA ra JSON...")
    luu_eda_json(counts['train'], counts['val'])
    
    print("\nHoan thanh EDA!")
