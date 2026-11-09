# 🚗 Hệ thống Phân đoạn Mặt đường, Vạch kẻ đường (U-Net) & Cảnh báo Chệch làn đường (CamVid & Giao thông Việt Nam)

Đồ án môn học **Thị giác Máy tính (Computer Vision)** xây dựng hệ thống phân đoạn ngữ nghĩa 3 lớp (**Background**, **Road - Mặt đường**, **Lane - Vạch kẻ đường**) bằng kiến trúc mạng học sâu **U-Net** trên bộ dữ liệu **CamVid**, kết hợp thuật toán **Hậu xử lý Hình thái học (Morphological Post-processing)** và **Cảnh báo Chệch làn đường (Lane Departure Warning)** hỗ trợ cả giao thông Việt Nam (làn phải - `Right-Hand Traffic`) và giao thông Anh (làn trái - `Left-Hand Traffic`).

---

## 📂 Cấu trúc Thư mục Dự án

```text
camvid_lane_warning/
├── data/
│   └── CamVid/
│       ├── train/ & train_labels/      # 367 cặp ảnh - nhãn huấn luyện
│       ├── val/   & val_labels/        # 101 cặp ảnh - nhãn kiểm định
│       ├── test/  & test_labels/       # 233 cặp ảnh - nhãn kiểm thử
│       └── class_dict.csv              # Bảng mã màu 32 lớp chuẩn CamVid
├── weights/
│   └── best_unet_camvid.pth            # Trọng số U-Net tốt nhất (Best Mean IoU: 80.92%)
├── src/
│   ├── dataset.py                      # (Tuần 3) Dataset CamVid, gộp 3 lớp & xử lý Void=255
│   ├── unet_parts.py                   # (Tuần 4) Các khối DoubleConv, Down, Up, OutConv
│   ├── unet.py                         # (Tuần 4) Kiến trúc mạng U-Net hoàn chỉnh
│   ├── train_eval.py                   # (Tuần 5) Huấn luyện Weighted CrossEntropy & tính IoU
│   ├── error_analysis.py               # (Tuần 6) Phân tích lỗi Top 5 Best/Worst & Confusion Matrix
│   ├── lane_warning.py                 # (Tuần 7) Hậu xử lý hình thái học & Cảnh báo chệch làn (VN/UK)
│   └── plot_history.py                 # (Tuần 8) Xuất biểu đồ Loss & IoU chất lượng cao (300 DPI)
├── outputs/
│   ├── training_history.json           # Lịch sử huấn luyện qua 20 Epochs
│   ├── week6_analysis/                 # Ảnh so sánh 4 cột (300 DPI) & confusion_summary.txt
│   ├── week7_vn_experiment/            # 15 ảnh HUD, demo_lane_warning.mp4 & warning_summary.json
│   └── week8_final_report/             # Biểu đồ tổng kết training_curves.png
├── app.py                              # (Tuần 8) Ứng dụng Web App Demo bằng Streamlit (3 Tabs)
├── requirements.txt                    # Danh sách thư viện phụ thuộc
└── README.md                           # Tài liệu hướng dẫn sử dụng dự án
```

---

## 📊 Kết quả Thực nghiệm Huấn luyện (20 Epochs - Input `360x480`)

| Chỉ số đánh giá (Validation Set) | Giá trị đạt được | Ghi chú |
| :--- | :---: | :--- |
| **Pixel Accuracy** | **96.75%** | Bỏ qua hoàn toàn các pixel `Void = 255` |
| **Mean IoU (3 Lớp)** | **80.92%** | Đạt đỉnh tại Epoch 20 |
| **Road IoU (Lớp 1 - Mặt đường)** | **89.48%** | Phân đoạn vùng đường khả hành ổn định |
| **Lane IoU (Lớp 2 - Vạch kẻ đường)** | **56.29%** | Sử dụng trọng số lớp `[1.0, 1.5, 5.0]` |

---

## 🚀 Hướng dẫn Cài đặt & Chạy Dự án

### 1. Cài đặt thư viện
```bash
pip install -r requirements.txt
```

### 2. Huấn luyện mô hình U-Net (Tuần 5)
```bash
python src/train_eval.py --epochs 20 --batch_size 4 --lr 1e-4
```

### 3. Phân tích lỗi & Xuất Confusion Matrix (Tuần 6)
```bash
python src/error_analysis.py --split val --top_k 5 --dpi 300
```

### 4. Chạy Hệ thống Cảnh báo Chệch làn đường (Tuần 7)
```bash
# Chạy thực nghiệm mô phỏng góc nhìn Việt Nam (Lật ngang ảnh CamVid + Chế độ làn phải VN)
python src/lane_warning.py --simulate_vn --traffic_mode VN --max_frames 20 --output_dir outputs/week7_vn_experiment

# Chạy trên video hoặc ảnh giao thông Việt Nam thực tế từ bên ngoài
python src/lane_warning.py --input duong_pho_vn.mp4 --traffic_mode VN --max_frames 100
```

### 5. Xuất biểu đồ tổng kết quá trình huấn luyện (Tuần 8)
```bash
python src/plot_history.py
```

### 6. Khởi chạy Giao diện Web App Demo bằng Streamlit (Tuần 8)
```bash
streamlit run app.py
```

