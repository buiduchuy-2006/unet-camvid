import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader
try:
    from tqdm import tqdm
except ImportError:
    class tqdm:  # type: ignore[no-redef]
        """Fallback thanh tiến trình nhẹ khi môi trường chưa cài đặt thư viện tqdm."""

        def __init__(self, iterable, desc: str = "", leave: bool = True) -> None:
            self.iterable = iterable
            self.desc = desc
            self.leave = leave

        def __iter__(self):
            for item in self.iterable:
                yield item

        def set_postfix(self, **kwargs: Any) -> None:
            pass

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

try:
    from src.dataset import CamVidDataset, create_dummy_camvid_data
    from src.unet import UNet
except ImportError:
    from dataset import CamVidDataset, create_dummy_camvid_data
    from unet import UNet


def compute_metrics(
    preds: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int = 3,
    ignore_index: int = 255,
) -> Dict[str, Any]:
    """
    Tính các chỉ số đánh giá phân đoạn ảnh (bắt buộc bỏ qua pixel Void == ignore_index):
      - Pixel Accuracy trên các pixel hợp lệ.
      - IoU cho từng lớp (lưu riêng Road IoU - lớp 1 và Lane IoU - lớp 2).
      - Mean IoU (trung bình cộng IoU của các lớp xuất hiện trong dữ liệu).

    Args:
        preds: Tensor dự đoán kích thước (B, C, H, W) (logits) hoặc (B, H, W) (nhãn lớp).
        targets: Tensor nhãn thật kích thước (B, H, W).
        num_classes: Số lượng lớp phân đoạn (mặc định 3: Background, Road, Lane).
        ignore_index: Giá trị nhãn cần bỏ qua (mặc định Void = 255).

    Returns:
        Dictionary chứa pixel_accuracy, mean_iou, class_iou, road_iou, lane_iou.
    """
    if preds.dim() == 4:
        preds = torch.argmax(preds, dim=1)

    preds = preds.detach().view(-1)
    targets = targets.detach().view(-1)

    # Tạo mặt nạ lọc bỏ hoàn toàn các pixel Void (255)
    valid_mask = targets != ignore_index
    valid_preds = preds[valid_mask]
    valid_targets = targets[valid_mask]

    if valid_targets.numel() == 0:
        return {
            "pixel_accuracy": 0.0,
            "mean_iou": 0.0,
            "road_iou": 0.0,
            "lane_iou": 0.0,
            "class_iou": {cls_idx: 0.0 for cls_idx in range(num_classes)},
        }

    # 1. Tính Pixel Accuracy trên các pixel hợp lệ
    correct_pixels = (valid_preds == valid_targets).sum().item()
    total_valid_pixels = valid_targets.numel()
    pixel_accuracy = float(correct_pixels / total_valid_pixels)

    # 2. Tính IoU cho từng lớp và Mean IoU trên các lớp xuất hiện
    class_iou: Dict[int, float] = {}
    valid_ious: List[float] = []

    for cls_idx in range(num_classes):
        pred_is_cls = valid_preds == cls_idx
        target_is_cls = valid_targets == cls_idx

        intersection = (pred_is_cls & target_is_cls).sum().item()
        union = (pred_is_cls | target_is_cls).sum().item()

        if union > 0:
            iou_val = float(intersection / union)
            class_iou[cls_idx] = iou_val
            valid_ious.append(iou_val)
        else:
            class_iou[cls_idx] = float("nan")

    mean_iou = float(np.mean(valid_ious)) if len(valid_ious) > 0 else 0.0

    # Lưu riêng IoU của lớp Mặt đường (lớp 1) và Vạch kẻ đường (lớp 2)
    road_iou = class_iou.get(1, 0.0)
    if np.isnan(road_iou):
        road_iou = 0.0

    lane_iou = class_iou.get(2, 0.0)
    if np.isnan(lane_iou):
        lane_iou = 0.0

    return {
        "pixel_accuracy": pixel_accuracy,
        "mean_iou": mean_iou,
        "road_iou": float(road_iou),
        "lane_iou": float(lane_iou),
        "class_iou": {
            k: (0.0 if np.isnan(v) else float(v)) for k, v in class_iou.items()
        },
    }


def get_criterion(
    num_classes: int = 3,
    device: Optional[torch.device] = None,
    ignore_index: int = 255,
) -> nn.CrossEntropyLoss:
    """
    Khởi tạo hàm mất mát CrossEntropyLoss có trọng số lớp (class_weights) và ignore_index=255.
    Ưu tiên trọng số cao hơn cho lớp Vạch kẻ đường (lớp 2) do diện tích nhỏ hơn nhiều so với mặt đường.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if num_classes == 3:
        # Lớp 0: Background (1.0), Lớp 1: Mặt đường (1.5), Lớp 2: Vạch kẻ đường (5.0)
        class_weights = torch.tensor([1.0, 1.5, 5.0], dtype=torch.float32, device=device)
    else:
        class_weights = torch.ones(num_classes, dtype=torch.float32, device=device)

    return nn.CrossEntropyLoss(weight=class_weights, ignore_index=ignore_index)


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    num_classes: int = 3,
) -> Dict[str, Any]:
    """
    Huấn luyện mô hình trong 1 epoch và tính các độ đo trên tập Train.
    """
    model.train()
    running_loss = 0.0
    num_batches = 0

    all_preds: List[torch.Tensor] = []
    all_targets: List[torch.Tensor] = []

    pbar = tqdm(dataloader, desc="Train", leave=False)
    for images, masks in pbar:
        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, masks)
        loss.backward()
        optimizer.step()

        loss_val = float(loss.item())
        running_loss += loss_val
        num_batches += 1

        preds = torch.argmax(logits.detach(), dim=1).cpu()
        all_preds.append(preds)
        all_targets.append(masks.detach().cpu())

        pbar.set_postfix(loss=f"{loss_val:.4f}")

    avg_loss = running_loss / max(num_batches, 1)
    cat_preds = torch.cat(all_preds, dim=0)
    cat_targets = torch.cat(all_targets, dim=0)
    metrics = compute_metrics(
        cat_preds, cat_targets, num_classes=num_classes, ignore_index=255
    )
    metrics["loss"] = avg_loss
    return metrics


@torch.no_grad()
def validate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    num_classes: int = 3,
) -> Dict[str, Any]:
    """
    Đánh giá mô hình trên tập Validation và tính Val Loss, Pixel Accuracy, Mean IoU, Road IoU, Lane IoU.
    """
    model.eval()
    running_loss = 0.0
    num_batches = 0

    all_preds: List[torch.Tensor] = []
    all_targets: List[torch.Tensor] = []

    pbar = tqdm(dataloader, desc="Valid", leave=False)
    for images, masks in pbar:
        images = images.to(device)
        masks = masks.to(device)

        logits = model(images)
        loss = criterion(logits, masks)

        loss_val = float(loss.item())
        running_loss += loss_val
        num_batches += 1

        preds = torch.argmax(logits, dim=1).cpu()
        all_preds.append(preds)
        all_targets.append(masks.cpu())

        pbar.set_postfix(val_loss=f"{loss_val:.4f}")

    avg_loss = running_loss / max(num_batches, 1)
    cat_preds = torch.cat(all_preds, dim=0)
    cat_targets = torch.cat(all_targets, dim=0)
    metrics = compute_metrics(
        cat_preds, cat_targets, num_classes=num_classes, ignore_index=255
    )
    metrics["loss"] = avg_loss
    return metrics


def parse_args() -> argparse.Namespace:
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    default_data_dir = os.path.join(base_dir, "data", "CamVid")
    default_weights_path = os.path.join(base_dir, "weights", "best_unet_camvid.pth")
    default_history_path = os.path.join(base_dir, "outputs", "training_history.json")

    parser = argparse.ArgumentParser(
        description="Huấn luyện và đánh giá mô hình U-Net phân đoạn mặt đường & vạch kẻ đường trên CamVid"
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default=default_data_dir,
        help="Đường dẫn tới thư mục dữ liệu CamVid (mặc định: data/CamVid)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=20,
        help="Số lượng epoch huấn luyện (mặc định: 20)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help="Kích thước batch (mặc định: 4)",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
        help="Tốc độ học - Learning Rate (mặc định: 1e-4)",
    )
    parser.add_argument(
        "--img_height",
        type=int,
        default=360,
        help="Chiều cao ảnh sau khi resize (mặc định: 360)",
    )
    parser.add_argument(
        "--img_width",
        type=int,
        default=480,
        help="Chiều rộng ảnh sau khi resize (mặc định: 480)",
    )
    parser.add_argument(
        "--num_classes_mode",
        type=str,
        default="3_classes",
        choices=["3_classes", "32_classes"],
        help="Chế độ số lớp phân đoạn: '3_classes' hoặc '32_classes'",
    )
    parser.add_argument(
        "--weights_path",
        type=str,
        default=default_weights_path,
        help="Đường dẫn lưu trọng số mô hình tốt nhất (weights/best_unet_camvid.pth)",
    )
    parser.add_argument(
        "--history_path",
        type=str,
        default=default_history_path,
        help="Đường dẫn lưu lịch sử huấn luyện (outputs/training_history.json)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    image_size: Tuple[int, int] = (args.img_height, args.img_width)
    num_classes = 3 if args.num_classes_mode == "3_classes" else 31

    # Đảm bảo có dữ liệu trong train và val (nếu chưa có ảnh thật sẽ tạo dummy data để kiểm thử)
    create_dummy_camvid_data(root_dir=args.data_dir, split="train")
    create_dummy_camvid_data(root_dir=args.data_dir, split="val")

    train_dataset = CamVidDataset(
        root_dir=args.data_dir,
        split="train",
        image_size=image_size,
        num_classes_mode=args.num_classes_mode,
        augment=True,
    )
    val_dataset = CamVidDataset(
        root_dir=args.data_dir,
        split="val",
        image_size=image_size,
        num_classes_mode=args.num_classes_mode,
        augment=False,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    model = UNet(n_channels=3, n_classes=num_classes).to(device)
    criterion = get_criterion(num_classes=num_classes, device=device, ignore_index=255)
    optimizer = Adam(model.parameters(), lr=args.lr)

    os.makedirs(os.path.dirname(os.path.abspath(args.weights_path)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.history_path)), exist_ok=True)

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_pixel_accuracy": [],
        "val_pixel_accuracy": [],
        "train_mean_iou": [],
        "val_mean_iou": [],
        "val_road_iou": [],
        "val_lane_iou": [],
    }

    best_mean_iou = -1.0

    print("=" * 80)
    print(f"BẮT ĐẦU HUẤN LUYỆN U-NET CAMVID | Thiết bị: {device}")
    print(
        f"Epochs: {args.epochs} | Batch size: {args.batch_size} | LR: {args.lr} | "
        f"Image size: {image_size} | Mode: {args.num_classes_mode} ({num_classes} lớp)"
    )
    print(f"Số mẫu Train: {len(train_dataset)} | Số mẫu Val: {len(val_dataset)}")
    print("=" * 80)

    for epoch in range(1, args.epochs + 1):
        train_metrics = train_one_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            num_classes=num_classes,
        )
        val_metrics = validate(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device,
            num_classes=num_classes,
        )

        history["train_loss"].append(train_metrics["loss"])
        history["val_loss"].append(val_metrics["loss"])
        history["train_pixel_accuracy"].append(train_metrics["pixel_accuracy"])
        history["val_pixel_accuracy"].append(val_metrics["pixel_accuracy"])
        history["train_mean_iou"].append(train_metrics["mean_iou"])
        history["val_mean_iou"].append(val_metrics["mean_iou"])
        history["val_road_iou"].append(val_metrics["road_iou"])
        history["val_lane_iou"].append(val_metrics["lane_iou"])

        print(
            f"[Epoch {epoch:02d}/{args.epochs:02d}] "
            f"Train Loss: {train_metrics['loss']:.4f} | "
            f"Val Loss: {val_metrics['loss']:.4f} | "
            f"Pixel Acc: {val_metrics['pixel_accuracy'] * 100:.2f}% | "
            f"Mean IoU: {val_metrics['mean_iou'] * 100:.2f}% | "
            f"Road IoU: {val_metrics['road_iou'] * 100:.2f}% | "
            f"Lane IoU: {val_metrics['lane_iou'] * 100:.2f}%"
        )

        # Lưu model có Mean IoU cao nhất
        if val_metrics["mean_iou"] > best_mean_iou:
            best_mean_iou = val_metrics["mean_iou"]
            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_mean_iou": best_mean_iou,
                "val_pixel_accuracy": val_metrics["pixel_accuracy"],
                "val_road_iou": val_metrics["road_iou"],
                "val_lane_iou": val_metrics["lane_iou"],
                "num_classes": num_classes,
                "num_classes_mode": args.num_classes_mode,
                "image_size": list(image_size),
            }
            torch.save(checkpoint, args.weights_path)
            print(
                f"  -> [*] Đã lưu model tốt nhất mới (Mean IoU: {best_mean_iou * 100:.2f}%) "
                f"tại '{args.weights_path}'"
            )

        # Cập nhật lịch sử huấn luyện ra file JSON sau mỗi epoch
        with open(args.history_path, mode="w", encoding="utf-8") as f:
            json.dump(history, f, indent=4, ensure_ascii=False)

    print("=" * 80)
    print(f"HOÀN TẤT HUẤN LUYỆN! Best Val Mean IoU: {best_mean_iou * 100:.2f}%")
    print(f"- Trọng số tốt nhất : {args.weights_path}")
    print(f"- Lịch sử huấn luyện: {args.history_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
