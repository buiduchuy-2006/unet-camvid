"""
Module plot_history.py (Tuần 8):
- Đọc lịch sử huấn luyện từ `outputs/training_history.json`.
- Vẽ và lưu biểu đồ chất lượng cao (300 DPI) tại `outputs/week8_final_report/training_curves.png`
  gồm 2 đồ thị cạnh nhau:
    + Đồ thị 1: Train Loss vs Val Loss qua 20 Epochs.
    + Đồ thị 2: Mean IoU, Road IoU và Lane IoU (%) qua 20 Epochs
      (đánh dấu mốc Best Mean IoU 80.92% ở Epoch 20).
"""

import argparse
import json
import os
import sys
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def plot_training_history(
    history_path: str = "outputs/training_history.json",
    output_path: str = "outputs/week8_final_report/training_curves.png",
    dpi: int = 300,
) -> str:
    """
    Đọc file JSON lịch sử huấn luyện và xuất biểu đồ 2 cột chất lượng cao (300 DPI).
    """
    if not os.path.isfile(history_path):
        raise FileNotFoundError(f"Không tìm thấy file lịch sử huấn luyện tại: '{history_path}'")

    with open(history_path, mode="r", encoding="utf-8") as f:
        history: Dict[str, List[float]] = json.load(f)

    train_loss = history.get("train_loss", [])
    val_loss = history.get("val_loss", [])
    val_mean_iou = [v * 100.0 for v in history.get("val_mean_iou", [])]
    val_road_iou = [v * 100.0 for v in history.get("val_road_iou", [])]
    val_lane_iou = [v * 100.0 for v in history.get("val_lane_iou", [])]

    num_epochs = len(train_loss)
    epochs = list(range(1, num_epochs + 1))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.2))
    fig.suptitle(
        "BIỂU ĐỒ QUÁ TRÌNH HUẤN LUYỆN MÔ HÌNH U-NET PHÂN ĐOẠN MẶT ĐƯỜNG & VẠCH KẺ ĐƯỜNG (CAMVID)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    # --- Đồ thị 1: Train Loss vs Val Loss ---
    ax1.plot(
        epochs,
        train_loss,
        marker="o",
        linewidth=2.2,
        markersize=5,
        color="#1f77b4",
        label="Train Loss",
    )
    ax1.plot(
        epochs,
        val_loss,
        marker="s",
        linewidth=2.2,
        markersize=5,
        color="#d62728",
        label="Validation Loss",
    )
    if val_loss:
        min_loss_idx = int(np.argmin(val_loss))
        min_loss_ep = epochs[min_loss_idx]
        min_loss_val = val_loss[min_loss_idx]
        ax1.scatter(
            [min_loss_ep],
            [min_loss_val],
            color="#d62728",
            s=90,
            zorder=5,
            edgecolors="black",
        )
        ax1.annotate(
            f"Min Val Loss: {min_loss_val:.4f}\n(Epoch {min_loss_ep})",
            xy=(min_loss_ep, min_loss_val),
            xytext=(max(1, min_loss_ep - 5.5), min_loss_val + 0.06),
            arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.3),
            fontsize=9.5,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#fff5f5", edgecolor="#d62728"),
        )

    ax1.set_title("1. Biến thiên Hàm mất mát (Train Loss vs Val Loss)", fontsize=12, fontweight="bold", pad=10)
    ax1.set_xlabel("Epoch", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Cross-Entropy Loss (Weighted)", fontsize=11, fontweight="bold")
    ax1.set_xticks(epochs)
    ax1.grid(True, linestyle="--", alpha=0.45)
    ax1.legend(loc="upper right", fontsize=10.5, frameon=True)

    # --- Đồ thị 2: Mean IoU, Road IoU và Lane IoU (%) ---
    ax2.plot(
        epochs,
        val_road_iou,
        marker="^",
        linewidth=2.2,
        markersize=5,
        color="#2ca02c",
        label="Road IoU (Mặt đường)",
    )
    ax2.plot(
        epochs,
        val_mean_iou,
        marker="o",
        linewidth=2.5,
        markersize=5.5,
        color="#1f77b4",
        label="Mean IoU (Trung bình 3 lớp)",
    )
    ax2.plot(
        epochs,
        val_lane_iou,
        marker="d",
        linewidth=2.2,
        markersize=5,
        color="#ff7f0e",
        label="Lane IoU (Vạch kẻ đường)",
    )

    if val_mean_iou:
        best_idx = int(np.argmax(val_mean_iou))
        best_ep = epochs[best_idx]
        best_miou = val_mean_iou[best_idx]
        ax2.scatter(
            [best_ep],
            [best_miou],
            color="#d62728",
            marker="*",
            s=220,
            zorder=6,
            edgecolors="black",
            label=f"Best Mean IoU: {best_miou:.2f}% (Epoch {best_ep})",
        )
        ax2.annotate(
            f"Best Mean IoU: {best_miou:.2f}%\n(Epoch {best_ep})",
            xy=(best_ep, best_miou),
            xytext=(max(1, best_ep - 6.5), max(15.0, best_miou - 16.0)),
            arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.5),
            fontsize=10,
            fontweight="bold",
            color="#b30000",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#fff8dc", edgecolor="#d62728", lw=1.2),
        )

    ax2.set_title("2. Độ đo IoU trên tập Validation qua 20 Epochs (%)", fontsize=12, fontweight="bold", pad=10)
    ax2.set_xlabel("Epoch", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Intersection over Union - IoU (%)", fontsize=11, fontweight="bold")
    ax2.set_xticks(epochs)
    ax2.set_ylim(10, 100)
    ax2.grid(True, linestyle="--", alpha=0.45)
    ax2.legend(loc="lower right", fontsize=10, frameon=True)

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    print("=" * 80)
    print(f"[Hoàn tất] Đã xuất biểu đồ quá trình huấn luyện (300 DPI) tại:")
    print(f"  -> {output_path}")
    if val_mean_iou:
        print(
            f"  -> Best Val Mean IoU : {max(val_mean_iou):.2f}% "
            f"(Epoch {epochs[int(np.argmax(val_mean_iou))]})"
        )
        print(f"  -> Road IoU (Ep 20)  : {val_road_iou[-1]:.2f}%")
        print(f"  -> Lane IoU (Ep 20)  : {val_lane_iou[-1]:.2f}%")
    print("=" * 80)
    return output_path


def parse_args() -> argparse.Namespace:
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    default_history = os.path.join(base_dir, "outputs", "training_history.json")
    default_output = os.path.join(base_dir, "outputs", "week8_final_report", "training_curves.png")

    parser = argparse.ArgumentParser(
        description="Tuần 8: Vẽ biểu đồ quá trình huấn luyện U-Net từ training_history.json"
    )
    parser.add_argument(
        "--history_path",
        type=str,
        default=default_history,
        help="Đường dẫn tới file outputs/training_history.json",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default=default_output,
        help="Đường dẫn lưu ảnh biểu đồ outputs/week8_final_report/training_curves.png",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Độ phân giải ảnh biểu đồ (mặc định: 300 DPI)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    plot_training_history(
        history_path=args.history_path,
        output_path=args.output_path,
        dpi=args.dpi,
    )

