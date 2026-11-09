"""
Module error_analysis.py (Tuần 6):
- Tải trọng số mô hình từ `weights/best_unet_camvid.pth` và đánh giá trên từng ảnh của tập Validation/Test.
- Tính riêng `Mean IoU`, `Road IoU`, `Lane IoU` cho từng ảnh (bỏ qua pixel Void = 255).
- Sắp xếp theo `Lane IoU`, lọc ra Top 5 ảnh dự đoán TỐT NHẤT và Top 5 ảnh dự đoán TỆ NHẤT.
- Trực quan hóa bằng `matplotlib` (4 cột: Original Image | Ground Truth Mask | Predicted Mask | Error Map)
  và lưu ảnh chất lượng cao (300 DPI) vào `outputs/week6_analysis/`.
- Xuất báo cáo thống kê Ma trận nhầm lẫn (Confusion Matrix) và phân tích điểm mạnh/hạn chế
  ra file `outputs/week6_analysis/confusion_summary.txt`.
"""

import argparse
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
from torchvision.transforms import InterpolationMode
import torchvision.transforms.functional as TF

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

try:
    from src.dataset import (
        CAMVID_DEFAULT_CLASSES,
        IMAGENET_MEAN,
        IMAGENET_STD,
        CamVidDataset,
        create_dummy_camvid_data,
    )
    from src.train_eval import compute_metrics
    from src.unet import UNet
except ImportError:
    from dataset import (
        CAMVID_DEFAULT_CLASSES,
        IMAGENET_MEAN,
        IMAGENET_STD,
        CamVidDataset,
        create_dummy_camvid_data,
    )
    from train_eval import compute_metrics
    from unet import UNet


# Bảng tên lớp và mã màu RGB trực quan cho chế độ 3 lớp (Background, Mặt đường, Vạch kẻ đường)
CLASS_NAMES_3: Dict[int, str] = {
    0: "Background (Nền)",
    1: "Road (Mặt đường)",
    2: "Lane (Vạch kẻ đường)",
}

CLASS_COLORS_3: Dict[int, Tuple[int, int, int]] = {
    0: (45, 45, 45),       # Xám tối cho Background (phân biệt với màu Đen của Void)
    1: (128, 64, 128),     # Tím chuẩn CamVid cho Mặt đường (Road)
    2: (255, 215, 0),      # Vàng sáng nổi bật cho Vạch kẻ đường (Lane)
    255: (0, 0, 0),        # Đen tuyệt đối cho pixel Void (255)
}

# Màu chuẩn cho Bản đồ lỗi (Error Map)
ERROR_MAP_COLORS: Dict[str, Tuple[int, int, int]] = {
    "void": (0, 0, 0),               # Đen: Pixel Void (bỏ qua)
    "bg_correct": (35, 35, 35),      # Xám đậm: Background đoán đúng (True Negative)
    "fg_correct": (0, 220, 0),       # Xanh lá: Mặt đường / Vạch đường đoán ĐÚNG (True Positive)
    "wrong": (255, 0, 0),            # Đỏ rực: Pixel đoán SAI (False Positive / False Negative)
}


def build_palette_for_mode(num_classes_mode: str = "3_classes") -> Dict[int, Tuple[int, int, int]]:
    """
    Khởi tạo bảng màu ánh xạ từ chỉ số nhãn sang mã màu RGB (0..255).
    Pixel Void (255) luôn được tô màu đen (0, 0, 0).
    """
    if num_classes_mode == "3_classes":
        return dict(CLASS_COLORS_3)

    palette: Dict[int, Tuple[int, int, int]] = {255: (0, 0, 0)}
    valid_idx = 0
    for class_name, rgb in CAMVID_DEFAULT_CLASSES.items():
        if class_name == "Void" or rgb == (0, 0, 0):
            continue
        palette[valid_idx] = rgb
        valid_idx += 1
    return palette


def colorize_mask(
    mask: np.ndarray,
    num_classes_mode: str = "3_classes",
    void_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Chuyển mảng nhãn 2D (H, W) sang ảnh màu RGB (H, W, 3) kiểu uint8.
    Pixel Void (255) được tô màu đen (0, 0, 0).
    """
    h, w = mask.shape
    color_img = np.zeros((h, w, 3), dtype=np.uint8)
    palette = build_palette_for_mode(num_classes_mode)

    for label_idx, rgb in palette.items():
        color_img[mask == label_idx] = rgb

    if void_mask is not None:
        color_img[void_mask] = (0, 0, 0)

    return color_img


def create_error_map(
    gt_mask: np.ndarray,
    pred_mask: np.ndarray,
    num_classes_mode: str = "3_classes",
    ignore_index: int = 255,
) -> np.ndarray:
    """
    Tạo Bản đồ lỗi (Error Map) kích thước (H, W, 3) kiểu uint8:
      - Pixel Void (gt == 255): Màu Đen (0, 0, 0) — bỏ qua.
      - Pixel Mặt đường / Vạch kẻ đường đoán ĐÚNG: Màu Xanh lá (0, 220, 0).
      - Pixel Background đoán ĐÚNG: Màu Xám tối (35, 35, 35) để làm nền đối chiếu.
      - Pixel đoán SAI (False Positive / False Negative): Màu Đỏ rực (255, 0, 0).
    """
    h, w = gt_mask.shape
    error_map = np.zeros((h, w, 3), dtype=np.uint8)

    valid_region = gt_mask != ignore_index
    correct_region = valid_region & (pred_mask == gt_mask)
    wrong_region = valid_region & (pred_mask != gt_mask)

    if num_classes_mode == "3_classes":
        # Background đoán đúng -> Xám tối
        bg_correct = correct_region & (gt_mask == 0)
        error_map[bg_correct] = ERROR_MAP_COLORS["bg_correct"]

        # Mặt đường (1) hoặc Vạch kẻ đường (2) đoán ĐÚNG -> Xanh lá
        fg_correct = correct_region & np.isin(gt_mask, [1, 2])
        error_map[fg_correct] = ERROR_MAP_COLORS["fg_correct"]
    else:
        error_map[correct_region] = ERROR_MAP_COLORS["fg_correct"]

    # Toàn bộ các pixel hợp lệ nhưng đoán SAI (FP / FN) -> Đỏ rực
    error_map[wrong_region] = ERROR_MAP_COLORS["wrong"]

    # Đảm bảo vùng Void (255) luôn có màu Đen (0, 0, 0)
    error_map[~valid_region] = ERROR_MAP_COLORS["void"]

    return error_map


def denormalize_image(img_tensor: torch.Tensor) -> np.ndarray:
    """
    Khôi phục Tensor ảnh đã chuẩn hóa ImageNet (3, H, W) về mảng float [0, 1] kích thước (H, W, 3)
    theo đúng công thức: img = std * img + mean, sau đó dùng np.clip(img, 0, 1).
    """
    if isinstance(img_tensor, torch.Tensor):
        img = img_tensor.detach().cpu().permute(1, 2, 0).numpy()
    else:
        img = np.array(img_tensor, dtype=np.float64)
        if img.ndim == 3 and img.shape[0] == 3:
            img = np.transpose(img, (1, 2, 0))

    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img = std * img + mean
    img = np.clip(img, 0, 1)
    return img


def update_confusion_matrix(
    conf_matrix: np.ndarray,
    gt_mask: np.ndarray,
    pred_mask: np.ndarray,
    num_classes: int = 3,
    ignore_index: int = 255,
) -> None:
    """
    Cập nhật ma trận nhầm lẫn (Confusion Matrix) kích thước (num_classes, num_classes),
    bỏ qua hoàn toàn các pixel có nhãn thực tế là Void (ignore_index = 255).
    Hàng: Nhãn thực tế (Ground Truth), Cột: Nhãn dự đoán (Prediction).
    """
    valid = (gt_mask != ignore_index) & (gt_mask >= 0) & (gt_mask < num_classes)
    valid &= (pred_mask >= 0) & (pred_mask < num_classes)

    gt_valid = gt_mask[valid].astype(np.int64)
    pred_valid = pred_mask[valid].astype(np.int64)

    combined = gt_valid * num_classes + pred_valid
    counts = np.bincount(combined, minlength=num_classes * num_classes)
    conf_matrix += counts.reshape(num_classes, num_classes)


def load_trained_model(
    weights_path: str,
    device: torch.device,
    default_num_classes: int = 3,
    default_mode: str = "3_classes",
    default_image_size: Tuple[int, int] = (360, 480),
) -> Tuple[UNet, Dict[str, Any]]:
    """
    Tải trọng số mô hình U-Net từ `weights/best_unet_camvid.pth`.
    Trả về mô hình ở chế độ `.eval()` cùng dictionary thông tin cấu hình trong checkpoint.
    """
    meta: Dict[str, Any] = {
        "num_classes": default_num_classes,
        "num_classes_mode": default_mode,
        "image_size": default_image_size,
        "epoch": None,
        "best_mean_iou": None,
        "weights_loaded": False,
    }

    if os.path.isfile(weights_path):
        checkpoint = torch.load(weights_path, map_location=device, weights_only=False)
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            num_classes = int(checkpoint.get("num_classes", default_num_classes))
            mode = str(checkpoint.get("num_classes_mode", default_mode))
            img_sz = checkpoint.get("image_size", list(default_image_size))
            image_size = (int(img_sz[0]), int(img_sz[1]))

            model = UNet(n_channels=3, n_classes=num_classes).to(device)
            model.load_state_dict(checkpoint["model_state_dict"])

            meta.update(
                {
                    "num_classes": num_classes,
                    "num_classes_mode": mode,
                    "image_size": image_size,
                    "epoch": checkpoint.get("epoch"),
                    "best_mean_iou": checkpoint.get("best_mean_iou"),
                    "weights_loaded": True,
                }
            )
        else:
            model = UNet(n_channels=3, n_classes=default_num_classes).to(device)
            model.load_state_dict(checkpoint)
            meta["weights_loaded"] = True
    else:
        print(
            f"[Cảnh báo] Không tìm thấy file trọng số tại '{weights_path}'. "
            "Khởi tạo mô hình U-Net với trọng số mặc định để kiểm thử."
        )
        model = UNet(n_channels=3, n_classes=default_num_classes).to(device)

    model.eval()
    return model, meta


def save_visualization(
    sample_info: Dict[str, Any],
    save_path: str,
    rank_label: str,
    num_classes_mode: str = "3_classes",
    dpi: int = 300,
) -> None:
    """
    Trực quan hóa kết quả phân đoạn của 1 ảnh gồm 4 cột nằm ngang:
      - Cột 1: Ảnh gốc (Original Image - đã Denormalize theo chuẩn ImageNet)
      - Cột 2: Nhãn thực tế (Ground Truth Mask đã tô màu, pixel Void tô màu đen)
      - Cột 3: Nhãn mô hình dự đoán (Predicted Mask đã tô màu)
      - Cột 4: Bản đồ lỗi (Error Map: Xanh lá = Road/Lane đúng, Đỏ rực = Đoán sai FP/FN, Đen = Void)
    Lưu thành ảnh chất lượng cao (300 DPI).
    """
    # Bước Denormalize khôi phục ảnh gốc từ Tensor đã chuẩn hóa ImageNet trước khi hiển thị
    img_tensor = sample_info.get("image_tensor")
    if img_tensor is not None:
        if isinstance(img_tensor, torch.Tensor):
            img = img_tensor.detach().cpu().permute(1, 2, 0).numpy()
        else:
            img = np.array(img_tensor, dtype=np.float64)
            if img.ndim == 3 and img.shape[0] == 3:
                img = np.transpose(img, (1, 2, 0))
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        img = std * img + mean
        img = np.clip(img, 0, 1)
    else:
        img = sample_info["orig_img"]

    gt_mask: np.ndarray = sample_info["gt_mask"]
    pred_mask: np.ndarray = sample_info["pred_mask"]

    void_mask = gt_mask == CamVidDataset.VOID_LABEL
    gt_color = colorize_mask(gt_mask, num_classes_mode=num_classes_mode, void_mask=void_mask)
    pred_color = colorize_mask(pred_mask, num_classes_mode=num_classes_mode, void_mask=None)
    error_map = create_error_map(
        gt_mask=gt_mask,
        pred_mask=pred_mask,
        num_classes_mode=num_classes_mode,
        ignore_index=CamVidDataset.VOID_LABEL,
    )

    fig, axes = plt.subplots(1, 4, figsize=(20, 5.2))
    fig.suptitle(
        f"[{rank_label}] Ảnh: {sample_info['image_name']}  |  "
        f"Lane IoU: {sample_info['lane_iou'] * 100:.2f}%  |  "
        f"Road IoU: {sample_info['road_iou'] * 100:.2f}%  |  "
        f"Mean IoU: {sample_info['mean_iou'] * 100:.2f}%  |  "
        f"Pixel Acc: {sample_info['pixel_accuracy'] * 100:.2f}%",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    titles = [
        "1. Ảnh gốc (Original Image)",
        "2. Nhãn thực tế (Ground Truth Mask)",
        "3. Nhãn dự đoán (Predicted Mask)",
        "4. Bản đồ lỗi (Error Map)",
    ]
    panels = [img, gt_color, pred_color, error_map]

    for ax, panel, title in zip(axes, panels, titles):
        ax.imshow(panel)
        ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
        ax.axis("off")

    # Thêm chú giải màu (Legend) phía dưới ảnh để báo cáo rõ ràng, trực quan
    legend_patches = [
        mpatches.Patch(color=np.array(CLASS_COLORS_3[1]) / 255.0, label="Mặt đường (Road)"),
        mpatches.Patch(color=np.array(CLASS_COLORS_3[2]) / 255.0, label="Vạch kẻ đường (Lane)"),
        mpatches.Patch(color=np.array(CLASS_COLORS_3[0]) / 255.0, label="Nền (Background)"),
        mpatches.Patch(color=np.array(CLASS_COLORS_3[255]) / 255.0, label="Void (255 - Bỏ qua)"),
        mpatches.Patch(
            color=np.array(ERROR_MAP_COLORS["fg_correct"]) / 255.0,
            label="Error Map: Mặt đường/Vạch đường ĐÚNG",
        ),
        mpatches.Patch(
            color=np.array(ERROR_MAP_COLORS["wrong"]) / 255.0,
            label="Error Map: Đoán SAI (FP / FN)",
        ),
    ]
    fig.legend(
        handles=legend_patches,
        loc="lower center",
        ncol=6,
        fontsize=9.5,
        frameon=True,
        bbox_to_anchor=(0.5, 0.01),
    )

    plt.tight_layout(rect=[0.0, 0.08, 1.0, 0.93])
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


# Giữ bí danh tương thích ngược
visualize_single_result = save_visualization


def save_summary_grid(
    samples: List[Dict[str, Any]],
    save_path: str,
    group_title: str,
    num_classes_mode: str = "3_classes",
    dpi: int = 300,
) -> None:
    """
    Lưu thêm một ảnh tổng hợp (N hàng x 4 cột) cho nhóm Top Best hoặc Top Worst
    để người dùng dễ dàng chèn trực tiếp 1 hình tổng hợp vào báo cáo nếu muốn.
    """
    if len(samples) == 0:
        return

    num_rows = len(samples)
    fig, axes = plt.subplots(num_rows, 4, figsize=(18, 4.0 * num_rows), squeeze=False)
    fig.suptitle(group_title, fontsize=15, fontweight="bold", y=0.995)

    col_titles = [
        "1. Ảnh gốc (Original Image)",
        "2. Nhãn thực tế (Ground Truth Mask)",
        "3. Nhãn dự đoán (Predicted Mask)",
        "4. Bản đồ lỗi (Error Map)",
    ]

    for row_idx, item in enumerate(samples):
        img_tensor = item.get("image_tensor")
        if img_tensor is not None:
            if isinstance(img_tensor, torch.Tensor):
                img = img_tensor.detach().cpu().permute(1, 2, 0).numpy()
            else:
                img = np.array(img_tensor, dtype=np.float64)
                if img.ndim == 3 and img.shape[0] == 3:
                    img = np.transpose(img, (1, 2, 0))
            mean = np.array([0.485, 0.456, 0.406])
            std = np.array([0.229, 0.224, 0.225])
            img = std * img + mean
            img = np.clip(img, 0, 1)
        else:
            img = item["orig_img"]

        gt_mask = item["gt_mask"]
        pred_mask = item["pred_mask"]

        void_mask = gt_mask == CamVidDataset.VOID_LABEL
        gt_color = colorize_mask(gt_mask, num_classes_mode=num_classes_mode, void_mask=void_mask)
        pred_color = colorize_mask(pred_mask, num_classes_mode=num_classes_mode, void_mask=None)
        error_map = create_error_map(
            gt_mask=gt_mask,
            pred_mask=pred_mask,
            num_classes_mode=num_classes_mode,
            ignore_index=CamVidDataset.VOID_LABEL,
        )

        panels = [img, gt_color, pred_color, error_map]
        for col_idx, panel in enumerate(panels):
            ax = axes[row_idx, col_idx]
            ax.imshow(panel)
            if row_idx == 0:
                ax.set_title(col_titles[col_idx], fontsize=11, fontweight="bold", pad=8)
            if col_idx == 0:
                ax.set_ylabel(
                    f"#{row_idx + 1}: {item['image_name']}\n"
                    f"Lane IoU: {item['lane_iou'] * 100:.2f}%\n"
                    f"Mean IoU: {item['mean_iou'] * 100:.2f}%",
                    fontsize=10,
                    fontweight="bold",
                )
            ax.set_xticks([])
            ax.set_yticks([])

    plt.tight_layout(rect=[0.0, 0.01, 1.0, 0.98])
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def write_confusion_summary(
    summary_path: str,
    conf_matrix: np.ndarray,
    all_results: List[Dict[str, Any]],
    top_best: List[Dict[str, Any]],
    top_worst: List[Dict[str, Any]],
    meta: Dict[str, Any],
    split: str,
    total_void_pixels: int,
) -> None:
    """
    Xuất báo cáo thống kê Ma trận nhầm lẫn (Confusion Matrix), tỷ lệ nhầm lẫn giữa các lớp,
    danh sách Top 5 ảnh tốt nhất / tệ nhất và nhận xét điểm mạnh / hạn chế ra file văn bản.
    """
    num_classes = conf_matrix.shape[0]
    total_valid_pixels = int(conf_matrix.sum())

    # Tính tỷ lệ phần trăm chuẩn hóa theo hàng (Row-normalized: theo nhãn thực tế Ground Truth)
    row_sums = conf_matrix.sum(axis=1, keepdims=True)
    row_norm_pct = np.divide(
        conf_matrix * 100.0,
        row_sums,
        out=np.zeros_like(conf_matrix, dtype=np.float64),
        where=row_sums > 0,
    )

    # Tính Precision, Recall, F1, IoU tổng thể cho từng lớp từ Confusion Matrix
    tp = np.diag(conf_matrix).astype(np.float64)
    fp = conf_matrix.sum(axis=0).astype(np.float64) - tp
    fn = conf_matrix.sum(axis=1).astype(np.float64) - tp
    union = tp + fp + fn

    precision = np.divide(tp * 100.0, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    recall = np.divide(tp * 100.0, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
    f1_score = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(tp),
        where=(precision + recall) > 0,
    )
    cls_iou = np.divide(tp * 100.0, union, out=np.zeros_like(tp), where=union > 0)

    overall_acc = (tp.sum() / total_valid_pixels * 100.0) if total_valid_pixels > 0 else 0.0
    valid_cls_mask = union > 0
    overall_miou = float(cls_iou[valid_cls_mask].mean()) if np.any(valid_cls_mask) else 0.0

    avg_img_mean_iou = float(np.mean([r["mean_iou"] for r in all_results])) * 100.0 if all_results else 0.0
    avg_img_road_iou = float(np.mean([r["road_iou"] for r in all_results])) * 100.0 if all_results else 0.0
    avg_img_lane_iou = float(np.mean([r["lane_iou"] for r in all_results])) * 100.0 if all_results else 0.0
    avg_img_acc = float(np.mean([r["pixel_accuracy"] for r in all_results])) * 100.0 if all_results else 0.0

    class_labels = [
        CLASS_NAMES_3.get(i, f"Class {i}") if num_classes == 3 else f"Class {i}"
        for i in range(num_classes)
    ]

    lines: List[str] = []
    sep = "=" * 88
    sub_sep = "-" * 88

    lines.append(sep)
    lines.append("BÁO CÁO PHÂN TÍCH LỖI VÀ MA TRẬN NHẦM LẪN (TUẦN 6 - ERROR ANALYSIS)")
    lines.append(sep)
    lines.append(f"- Tập dữ liệu đánh giá        : {split} ({len(all_results)} ảnh)")
    lines.append(f"- Chế độ phân đoạn            : {meta['num_classes_mode']} ({num_classes} lớp)")
    lines.append(f"- Kích thước ảnh đánh giá     : {meta['image_size'][0]} x {meta['image_size'][1]} (H x W)")
    lines.append(f"- Đã tải trọng số đã huấn luyện: {'Có' if meta['weights_loaded'] else 'Không (trọng số khởi tạo)'}")
    if meta.get("epoch") is not None:
        lines.append(f"- Epoch của Checkpoint tốt nhất: {meta['epoch']}")
    lines.append(f"- Tổng số pixel hợp lệ        : {total_valid_pixels:,} pixels")
    lines.append(f"- Tổng số pixel Void (đã bỏ)  : {total_void_pixels:,} pixels (ignore_index = 255)")
    lines.append("")

    lines.append(sub_sep)
    lines.append("1. TỔNG HỢP ĐỘ ĐO ĐÁNH GIÁ (BỎ QUA PIXEL VOID = 255)")
    lines.append(sub_sep)
    lines.append(f"- Pixel Accuracy (Toàn tập)   : {overall_acc:.2f}% (Trung bình theo ảnh: {avg_img_acc:.2f}%)")
    lines.append(f"- Mean IoU (Toàn tập)         : {overall_miou:.2f}% (Trung bình theo ảnh: {avg_img_mean_iou:.2f}%)")
    if num_classes == 3:
        lines.append(f"- Road IoU (Mặt đường)        : {cls_iou[1]:.2f}% (Trung bình theo ảnh: {avg_img_road_iou:.2f}%)")
        lines.append(f"- Lane IoU (Vạch kẻ đường)    : {cls_iou[2]:.2f}% (Trung bình theo ảnh: {avg_img_lane_iou:.2f}%)")
    lines.append("")

    lines.append(sub_sep)
    lines.append("2. BẢNG ĐỘ ĐO CHI TIẾT CHO TỪNG LỚP (PRECISION / RECALL / F1-SCORE / IoU)")
    lines.append(sub_sep)
    header_cls = f"{'Lớp (Class)':<26} | {'GT Pixels':>12} | {'Precision':>10} | {'Recall':>10} | {'F1-Score':>10} | {'IoU':>10}"
    lines.append(header_cls)
    lines.append("-" * len(header_cls))
    for i in range(num_classes):
        gt_cnt = int(row_sums[i, 0])
        lines.append(
            f"{class_labels[i]:<26} | {gt_cnt:>12,} | "
            f"{precision[i]:>9.2f}% | {recall[i]:>9.2f}% | "
            f"{f1_score[i]:>9.2f}% | {cls_iou[i]:>9.2f}%"
        )
    lines.append("")

    lines.append(sub_sep)
    lines.append("3. MA TRẬN NHẦM LẪN TUYỆT ĐỐI (CONFUSION MATRIX - ĐƠN VỊ: SỐ PIXEL)")
    lines.append("   (Hàng: Nhãn thực tế Ground Truth | Cột: Nhãn dự đoán Prediction)")
    lines.append(sub_sep)
    col_headers = " | ".join([f"Pred: Lớp {j:<4}" for j in range(num_classes)])
    lines.append(f"{'Nhãn thực tế (GT)':<26} | {col_headers}")
    lines.append("-" * (29 + 17 * num_classes))
    for i in range(num_classes):
        row_str = " | ".join([f"{conf_matrix[i, j]:>14,}" for j in range(num_classes)])
        lines.append(f"{class_labels[i]:<26} | {row_str}")
    lines.append("")

    lines.append(sub_sep)
    lines.append("4. TỶ LỆ NHẦM LẪN GIỮA CÁC LỚP (CHUẨN HÓA THEO HÀNG - % TRÊN TỔNG PIXEL THỰC TẾ MỖI LỚP)")
    lines.append(sub_sep)
    col_pct_headers = " | ".join([f"Pred: Lớp {j:<4}" for j in range(num_classes)])
    lines.append(f"{'Nhãn thực tế (GT)':<26} | {col_pct_headers}")
    lines.append("-" * (29 + 17 * num_classes))
    for i in range(num_classes):
        row_str = " | ".join([f"{row_norm_pct[i, j]:>13.2f}%" for j in range(num_classes)])
        lines.append(f"{class_labels[i]:<26} | {row_str}")
    lines.append("")

    if num_classes == 3:
        lines.append(sub_sep)
        lines.append("5. PHÂN TÍCH CHI TIẾT TỶ LỆ NHẦM LẪN TRỌNG TÂM CHO BÁO CÁO")
        lines.append(sub_sep)
        lines.append(
            f"- Lớp Vạch kẻ đường (Lane - Lớp 2):\n"
            f"  + Tỷ lệ đoán ĐÚNG vạch kẻ đường (True Positive Rate / Recall) : {row_norm_pct[2, 2]:.2f}% ({conf_matrix[2, 2]:,} pixels)\n"
            f"  + Bị nhầm thành Mặt đường (Lane -> Road, False Negative)      : {row_norm_pct[2, 1]:.2f}% ({conf_matrix[2, 1]:,} pixels)\n"
            f"  + Bị nhầm thành Background (Lane -> Background, False Negative): {row_norm_pct[2, 0]:.2f}% ({conf_matrix[2, 0]:,} pixels)"
        )
        lines.append(
            f"- Lớp Mặt đường (Road - Lớp 1):\n"
            f"  + Tỷ lệ đoán ĐÚNG mặt đường (True Positive Rate / Recall)     : {row_norm_pct[1, 1]:.2f}% ({conf_matrix[1, 1]:,} pixels)\n"
            f"  + Bị nhầm thành Vạch kẻ đường (Road -> Lane, False Positive)  : {row_norm_pct[1, 2]:.2f}% ({conf_matrix[1, 2]:,} pixels)\n"
            f"  + Bị nhầm thành Background (Road -> Background, False Negative): {row_norm_pct[1, 0]:.2f}% ({conf_matrix[1, 0]:,} pixels)"
        )
        lines.append(
            f"- Lớp Nền (Background - Lớp 0):\n"
            f"  + Tỷ lệ đoán ĐÚNG nền (True Negative)                         : {row_norm_pct[0, 0]:.2f}% ({conf_matrix[0, 0]:,} pixels)\n"
            f"  + Bị nhầm thành Mặt đường (Background -> Road)                : {row_norm_pct[0, 1]:.2f}% ({conf_matrix[0, 1]:,} pixels)\n"
            f"  + Bị nhầm thành Vạch kẻ đường (Background -> Lane)            : {row_norm_pct[0, 2]:.2f}% ({conf_matrix[0, 2]:,} pixels)"
        )
        lines.append("")

    lines.append(sub_sep)
    lines.append("6. TOP 5 ẢNH DỰ ĐOÁN TỐT NHẤT (ĐIỂM MẠNH CỦA MÔ HÌNH - SẮP XẾP THEO LANE IoU GIẢM DẦN)")
    lines.append(sub_sep)
    for rank, item in enumerate(top_best, start=1):
        lines.append(
            f"  #{rank}. {item['image_name']:<25} | "
            f"Lane IoU: {item['lane_iou'] * 100:6.2f}% | "
            f"Road IoU: {item['road_iou'] * 100:6.2f}% | "
            f"Mean IoU: {item['mean_iou'] * 100:6.2f}% | "
            f"Pixel Acc: {item['pixel_accuracy'] * 100:6.2f}% | "
            f"File: {os.path.basename(item.get('saved_figure', ''))}"
        )
    lines.append("")

    lines.append(sub_sep)
    lines.append("7. TOP 5 ẢNH DỰ ĐOÁN TỆ NHẤT (HẠN CHẾ CỦA MÔ HÌNH - SẮP XẾP THEO LANE IoU TĂNG DẦN)")
    lines.append(sub_sep)
    for rank, item in enumerate(top_worst, start=1):
        lines.append(
            f"  #{rank}. {item['image_name']:<25} | "
            f"Lane IoU: {item['lane_iou'] * 100:6.2f}% | "
            f"Road IoU: {item['road_iou'] * 100:6.2f}% | "
            f"Mean IoU: {item['mean_iou'] * 100:6.2f}% | "
            f"Pixel Acc: {item['pixel_accuracy'] * 100:6.2f}% | "
            f"File: {os.path.basename(item.get('saved_figure', ''))}"
        )
    lines.append("")

    lines.append(sub_sep)
    lines.append("8. NHẬN XÉT ĐIỂM MẠNH VÀ HẠN CHẾ (GỢI Ý ĐƯA VÀO BÁO CÁO TUẦN 6)")
    lines.append(sub_sep)
    lines.append("[Điểm mạnh]:")
    lines.append("  1. Kiến trúc U-Net kết hợp các kết nối tắt (Skip Connections) giúp bảo toàn tốt ranh giới")
    lines.append("     hình học của mặt đường lớn và các vạch kẻ đường rõ nét ở vùng gần camera.")
    lines.append("  2. Hàm mất mát CrossEntropyLoss có trọng số lớp [1.0, 1.5, 5.0] và cơ chế bỏ qua nhãn Void (255)")
    lines.append("     giúp mô hình khắc phục đáng kể hiện tượng mất cân bằng dữ liệu đối với lớp Vạch kẻ đường.")
    lines.append("[Hạn chế & Nguyên nhân dự đoán sai]:")
    lines.append("  1. Nhầm lẫn giữa Vạch kẻ đường (Lane) và Mặt đường (Road): Xảy ra chủ yếu ở vùng xa tiêu cự")
    lines.append("     (vạch kẻ đường thu nhỏ chỉ còn vài pixel), vạch sơn bị mờ/đứt đoạn hoặc bị bóng râm che khuất.")
    lines.append("  2. Báo động giả (False Positive) trên vạch kẻ đường: Một số chi tiết có độ tương phản cao trên")
    lines.append("     mặt đường hoặc vỉa hè (vệt nắng phản chiếu, mép bó vỉa, ký hiệu chữ trên đường) dễ bị nhầm là vạch kẻ.")
    lines.append("  3. Nhầm lẫn biên Mặt đường và Background: Xảy ra tại vùng ranh giới vỉa hè (Sidewalk) có màu")
    lines.append("     nhựa đường tương đồng hoặc dưới gầm các phương tiện đang di chuyển.")
    lines.append(sep)

    os.makedirs(os.path.dirname(os.path.abspath(summary_path)), exist_ok=True)
    with open(summary_path, mode="w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


@torch.no_grad()
def run_error_analysis(
    data_dir: str = "data/CamVid",
    split: str = "val",
    weights_path: str = "weights/best_unet_camvid.pth",
    output_dir: str = "outputs/week6_analysis",
    top_k: int = 5,
    dpi: int = 300,
) -> Dict[str, Any]:
    """
    Thực thi toàn bộ quy trình phân tích lỗi Tuần 6:
      1. Tải trọng số từ `weights/best_unet_camvid.pth` và đánh giá trên từng ảnh của tập Val/Test.
      2. Tính riêng `Mean IoU` và `Lane IoU` cho mỗi ảnh (bỏ qua pixel Void = 255).
      3. Sắp xếp theo `Lane IoU`, lọc ra Top 5 ảnh TỐT NHẤT và Top 5 ảnh TỆ NHẤT.
      4. Xuất ảnh trực quan hóa 4 cột (300 DPI) vào `outputs/week6_analysis/`.
      5. Xuất báo cáo thống kê Ma trận nhầm lẫn vào `outputs/week6_analysis/confusion_summary.txt`.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Tải mô hình và cấu hình từ checkpoint
    model, meta = load_trained_model(weights_path=weights_path, device=device)
    num_classes: int = meta["num_classes"]
    num_classes_mode: str = meta["num_classes_mode"]
    image_size: Tuple[int, int] = meta["image_size"]

    # Đảm bảo thư mục split có dữ liệu (tạo dummy data nếu thư mục trống để kiểm thử)
    create_dummy_camvid_data(root_dir=data_dir, split=split)

    dataset = CamVidDataset(
        root_dir=data_dir,
        split=split,
        image_size=image_size,
        num_classes_mode=num_classes_mode,
        augment=False,
    )

    os.makedirs(output_dir, exist_ok=True)

    print("=" * 80)
    print(f"BẮT ĐẦU PHÂN TÍCH LỖI TUẦN 6 (ERROR ANALYSIS) | Thiết bị: {device}")
    print(f"- Trọng số mô hình : {weights_path} (Loaded: {meta['weights_loaded']})")
    print(f"- Tập dữ liệu      : {split} ({len(dataset)} ảnh) | Kích thước: {image_size}")
    print(f"- Thư mục đầu ra   : {output_dir}")
    print("=" * 80)

    all_results: List[Dict[str, Any]] = []
    conf_matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    total_void_pixels = 0

    # 2. Chạy đánh giá trên từng ảnh
    for idx in range(len(dataset)):
        img_path, mask_path = dataset.samples[idx]
        image_name = os.path.basename(img_path)

        image_tensor, gt_mask_tensor = dataset[idx]
        input_batch = image_tensor.unsqueeze(0).to(device)

        logits = model(input_batch)
        pred_mask_tensor = torch.argmax(logits, dim=1).squeeze(0).cpu()

        # Tính riêng Mean IoU và Lane IoU cho từng ảnh (bỏ qua pixel Void = 255)
        img_metrics = compute_metrics(
            preds=pred_mask_tensor.unsqueeze(0),
            targets=gt_mask_tensor.unsqueeze(0),
            num_classes=num_classes,
            ignore_index=CamVidDataset.VOID_LABEL,
        )

        gt_np = gt_mask_tensor.numpy()
        pred_np = pred_mask_tensor.numpy()
        orig_np = denormalize_image(image_tensor)

        total_void_pixels += int((gt_np == CamVidDataset.VOID_LABEL).sum())
        update_confusion_matrix(
            conf_matrix=conf_matrix,
            gt_mask=gt_np,
            pred_mask=pred_np,
            num_classes=num_classes,
            ignore_index=CamVidDataset.VOID_LABEL,
        )

        all_results.append(
            {
                "index": idx,
                "image_name": image_name,
                "image_path": img_path,
                "mask_path": mask_path,
                "pixel_accuracy": float(img_metrics["pixel_accuracy"]),
                "mean_iou": float(img_metrics["mean_iou"]),
                "road_iou": float(img_metrics["road_iou"]),
                "lane_iou": float(img_metrics["lane_iou"]),
                "image_tensor": image_tensor,
                "orig_img": orig_np,
                "gt_mask": gt_np,
                "pred_mask": pred_np,
            }
        )

    # 3. Sắp xếp danh sách các ảnh theo điểm Lane IoU (ưu tiên Mean IoU nếu Lane IoU bằng nhau)
    sorted_best = sorted(
        all_results,
        key=lambda x: (x["lane_iou"], x["mean_iou"]),
        reverse=True,
    )
    sorted_worst = sorted(
        all_results,
        key=lambda x: (x["lane_iou"], x["mean_iou"]),
        reverse=False,
    )

    k = min(top_k, len(all_results))
    top_best = [dict(x) for x in sorted_best[:k]]
    top_worst = [dict(x) for x in sorted_worst[:k]]

    # 4. Lưu ảnh trực quan hóa 4 cột chất lượng cao (300 DPI) cho Top 5 Tốt nhất và Top 5 Tệ nhất
    saved_best_paths: List[str] = []
    for rank, item in enumerate(top_best, start=1):
        stem = os.path.splitext(item["image_name"])[0]
        fig_path = os.path.join(output_dir, f"top_best_rank{rank}_{stem}.png")
        save_visualization(
            sample_info=item,
            save_path=fig_path,
            rank_label=f"TOP {rank} BEST",
            num_classes_mode=num_classes_mode,
            dpi=dpi,
        )
        item["saved_figure"] = fig_path
        saved_best_paths.append(fig_path)

    saved_worst_paths: List[str] = []
    for rank, item in enumerate(top_worst, start=1):
        stem = os.path.splitext(item["image_name"])[0]
        fig_path = os.path.join(output_dir, f"top_worst_rank{rank}_{stem}.png")
        save_visualization(
            sample_info=item,
            save_path=fig_path,
            rank_label=f"TOP {rank} WORST",
            num_classes_mode=num_classes_mode,
            dpi=dpi,
        )
        item["saved_figure"] = fig_path
        saved_worst_paths.append(fig_path)

    # Lưu thêm bảng ảnh tổng hợp Top Best và Top Worst để tiện đưa vào báo cáo
    best_grid_path = os.path.join(output_dir, "top5_best_overview.png")
    worst_grid_path = os.path.join(output_dir, "top5_worst_overview.png")
    save_summary_grid(
        samples=top_best,
        save_path=best_grid_path,
        group_title=f"TOP {k} ẢNH DỰ ĐOÁN TỐT NHẤT (THEO LANE IoU) - TẬP {split.upper()}",
        num_classes_mode=num_classes_mode,
        dpi=dpi,
    )
    save_summary_grid(
        samples=top_worst,
        save_path=worst_grid_path,
        group_title=f"TOP {k} ẢNH DỰ ĐOÁN TỆ NHẤT (THEO LANE IoU) - TẬP {split.upper()}",
        num_classes_mode=num_classes_mode,
        dpi=dpi,
    )

    # 5. Xuất file thống kê Ma trận nhầm lẫn outputs/week6_analysis/confusion_summary.txt
    summary_txt_path = os.path.join(output_dir, "confusion_summary.txt")
    write_confusion_summary(
        summary_path=summary_txt_path,
        conf_matrix=conf_matrix,
        all_results=all_results,
        top_best=top_best,
        top_worst=top_worst,
        meta=meta,
        split=split,
        total_void_pixels=total_void_pixels,
    )

    print(f"\n[Hoàn tất] Đã đánh giá {len(all_results)} ảnh trên tập '{split}':")
    print(f"  - Đã lưu {len(saved_best_paths)} ảnh Top Best (300 DPI) + '{os.path.basename(best_grid_path)}'")
    print(f"  - Đã lưu {len(saved_worst_paths)} ảnh Top Worst (300 DPI) + '{os.path.basename(worst_grid_path)}'")
    print(f"  - Đã xuất thống kê Confusion Matrix tại: '{summary_txt_path}'")
    print("=" * 80)

    return {
        "all_results": all_results,
        "top_best": top_best,
        "top_worst": top_worst,
        "confusion_matrix": conf_matrix,
        "summary_path": summary_txt_path,
        "saved_best_paths": saved_best_paths,
        "saved_worst_paths": saved_worst_paths,
    }


def parse_args() -> argparse.Namespace:
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    default_data_dir = os.path.join(base_dir, "data", "CamVid")
    default_weights_path = os.path.join(base_dir, "weights", "best_unet_camvid.pth")
    default_output_dir = os.path.join(base_dir, "outputs", "week6_analysis")

    parser = argparse.ArgumentParser(
        description="Tuần 6: Phân tích lỗi mô hình U-Net CamVid, xuất ảnh so sánh 4 cột (300 DPI) và Confusion Matrix."
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default=default_data_dir,
        help="Đường dẫn tới thư mục dữ liệu CamVid (mặc định: data/CamVid)",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="val",
        choices=["val", "test", "train"],
        help="Tập dữ liệu cần đánh giá: 'val' hoặc 'test' (mặc định: 'val')",
    )
    parser.add_argument(
        "--weights_path",
        type=str,
        default=default_weights_path,
        help="Đường dẫn file trọng số mô hình (mặc định: weights/best_unet_camvid.pth)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=default_output_dir,
        help="Thư mục lưu kết quả phân tích Tuần 6 (mặc định: outputs/week6_analysis)",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=5,
        help="Số lượng ảnh Tốt nhất và Tệ nhất cần lọc ra (mặc định: 5)",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Độ phân giải ảnh minh họa xuất ra (mặc định: 300 DPI)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_error_analysis(
        data_dir=args.data_dir,
        split=args.split,
        weights_path=args.weights_path,
        output_dir=args.output_dir,
        top_k=args.top_k,
        dpi=args.dpi,
    )
