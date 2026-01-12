# Bean Leaf Disease Classification - Nhóm 4

Phân loại bệnh lá đậu sử dụng Deep Learning với 3 mô hình: CNN, MobileNetV2, ResNet50.

## Cài đặt

```bash
# Tạo môi trường ảo
python -m venv venv

# Kích hoạt (Windows)
venv\Scripts\activate

# Cài đặt thư viện
pip install -r requirements.txt
```

## Hướng dẫn chạy

Chạy các bước theo thứ tự:

```bash
# 1. Tiền xử lý dữ liệu
python src/preprocessing.py

# 2. Phân tích dữ liệu
python src/eda.py

# 3. Huấn luyện các model
python src/model_cnn_nguyenhongnguyen.py
python src/model_mobilenetv2_nguyenphuoctoan.py
python src/model_resnet50_nguyenthanhhoang.py

# 4. Đánh giá tất cả models
python src/evaluation.py

# 5. Grad-CAM visualization
python src/feature_engineering.py
```

## Kết quả

Kết quả được lưu trong thư mục `outputs/`:
- `results/`: JSON files với metrics
- `plots/`: Biểu đồ training history
- `gradcam/`: Grad-CAM visualizations
