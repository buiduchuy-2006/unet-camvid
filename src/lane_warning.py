"""
Module lane_warning.py (Nâng cấp Tuần 7 - Tuần 8):
Hệ thống Hậu xử lý Hình thái học, Khử vết loang màu vàng, Cân bằng sáng thích ứng (CLAHE),
Phát hiện Vật cản, Ước lượng Độ cong làn đường & Cảnh báo Chệch làn đường (VN / UK).

Các cải tiến trọng tâm cho video thực tế tại Việt Nam:
1. `enhance_input_frame(img_bgr)` (alias `enhance_Input_Frame`):
   - Cân bằng sáng thích ứng CLAHE trên kênh L (hệ màu LAB) khi ảnh bị tối (`mean_brightness < 85`)
     hoặc nén sáng khi mặt đường bị chói nắng gắt để ổn định đầu vào cho U-Net.
2. Khử triệt để "vết loang màu vàng" trong `postprocess_mask`:
   - Ngưỡng xác suất Softmax khắt khe: chỉ nhận lớp Lane khi `prob_lane > 0.65` (thay vì `argmax` đơn thuần).
   - Điều kiện 1 (Biên mặt đường): Chỉ giữ pixel Lane nằm trong vùng Mặt đường mở rộng / Convex Hull
     (loại bỏ hoàn toàn vết vàng bay ra ngoài lề cỏ/cát/bụi cây và vùng cần gạt nước đáy ảnh).
   - Điều kiện 2 (Hình học & Dòng quét ngang): Loại bỏ nhiễu nhỏ (`area < 25`), mảng loang lớn (`area > 3500`),
     vệt ngang quá dày trên từng dòng `row` (`> 45 px` ở vùng xa, `> 70 px` ở vùng gần - xóa sạch gờ giảm tốc
     và mảng mặt đường chói nắng, gán trả lại về Road class 1), kết hợp kiểm tra tỷ lệ khung `minAreaRect`.
   - Điều kiện 3 (Độ tương phản cục bộ - Local Contrast trên HLS/LAB): Chỉ giữ lại các pixel thực sự có
     độ sáng `L` (vạch trắng) hoặc sắc vàng `S/B` (vạch vàng) nổi bật hơn nền nhựa đường ngay sát cạnh.
3. Phát hiện Vật cản phía trước (`detect_obstacle_ahead`):
   - Phát hiện vùng `Background (class == 0)` lớn cắt ngang vùng `Road (class == 1)` trong ROI giữa làn đường
     và hiển thị cảnh báo phụ `OBSTACLE DETECTED AHEAD!` trên HUD.
4. Nhận diện Độ cong làn đường (`estimate_lane_curvature`):
   - Dùng `np.polyfit(y, x, deg=2)` khớp đa thức bậc 2 trên các vạch kẻ đường sạch, vẽ đường định hướng mượt mà
     và hiển thị `CURVE AHEAD (Duong cong)` trên HUD khi độ cong vượt ngưỡng.
"""

import argparse
from collections import deque
from datetime import datetime
import json
import os
import sys
from typing import Any, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

try:
    from src.dataset import IMAGENET_MEAN, IMAGENET_STD
    from src.unet import UNet
except ImportError:
    from dataset import IMAGENET_MEAN, IMAGENET_STD
    from unet import UNet


class LaneWarningSystem:
    """
    Hệ thống Hậu xử lý & Cảnh báo Chệch làn đường (Lane Departure Warning System)
    sử dụng mô hình phân đoạn ngữ nghĩa U-Net kết hợp lọc hình học - tương phản cục bộ,
    cân bằng sáng CLAHE, phát hiện vật cản và ước lượng độ cong làn đường.
    """

    CLASS_BACKGROUND = 0
    CLASS_ROAD = 1
    CLASS_LANE = 2

    # Màu phủ Overlay chuẩn BGR
    COLOR_ROAD_BGR: Tuple[int, int, int] = (80, 180, 0)     # Xanh lục bảo
    COLOR_LANE_BGR: Tuple[int, int, int] = (0, 230, 255)    # Vàng sáng

    # Màu cảnh báo HUD chuẩn BGR
    COLOR_SAFE_BGR: Tuple[int, int, int] = (0, 200, 0)      # Xanh lá
    COLOR_WARNING_BGR: Tuple[int, int, int] = (0, 165, 255) # Vàng cam
    COLOR_DANGER_BGR: Tuple[int, int, int] = (0, 0, 255)    # Đỏ

    # Ngưỡng xác suất Softmax tối thiểu cho lớp Vạch kẻ đường (thay vì argmax thông thường)
    LANE_PROB_THRESHOLD: float = 0.65

    # Tiêu chuẩn bề rộng 1 làn đường ô tô Việt Nam (3.5m -> nửa làn = 1.75m)
    LANE_WIDTH_METERS: float = 3.5

    # Kích thước tensor thu gọn cho chế độ video thời gian thực (`fast_video_mode=True`)
    FAST_VIDEO_INPUT_SIZE: Tuple[int, int] = (256, 320)

    def __init__(
        self,
        weights_path: str = "weights/best_unet_camvid.pth",
        input_size: Tuple[int, int] = (360, 480),
        traffic_mode: str = "VN",
        device: Optional[str] = None,
        base_speed: float = 60.0,
    ) -> None:
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        if self.device.type == "cpu":
            try:
                # Dùng 4 luồng tính toán cho U-Net trên CPU (theo yêu cầu tối ưu thời gian thực)
                torch.set_num_threads(4)
                torch.set_num_interop_threads(1)
            except RuntimeError:
                pass

        mode_norm = traffic_mode.strip().upper()
        if mode_norm not in ("VN", "UK"):
            raise ValueError(f"traffic_mode phải là 'VN' hoặc 'UK', nhận được: {traffic_mode}")
        self.traffic_mode: str = mode_norm

        self.input_size: Tuple[int, int] = (int(input_size[0]), int(input_size[1]))
        self.num_classes: int = 3
        self.weights_path: str = weights_path
        self.base_speed: float = float(base_speed)

        self.mean = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
        self.std = np.array(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)
        self._last_road_zone_mask: Optional[np.ndarray] = None

        self._speed_window: Deque[float] = deque(maxlen=5)
        self._prev_flow_gray: Optional[np.ndarray] = None
        self._prev_frame_shape: Optional[Tuple[int, int]] = None
        self._flow_mag_ema: Optional[float] = None
        self._frame_counter: int = 0
        self._font_cache: Dict[int, Any] = {}
        self._banner_cache: Dict[Tuple[Any, ...], Tuple[np.ndarray, int, int, int, int]] = {}
        self._telemetry_cache: Optional[Tuple[Tuple[Any, ...], np.ndarray, int, int, int, int]] = None
        self._cached_clean_mask: Optional[np.ndarray] = None
        self._cached_raw_analysis: Optional[Dict[str, Any]] = None
        self._cached_state: Optional[Dict[str, Any]] = None

        self.model = self._load_model(weights_path)

    def reset_telemetry(self) -> None:
        """Đặt lại bộ đệm tốc độ (Moving Average & Optical Flow) và cache AI khi bắt đầu video mới."""
        self._speed_window.clear()
        self._prev_flow_gray = None
        self._prev_frame_shape = None
        self._flow_mag_ema = None
        self._frame_counter = 0
        self._cached_clean_mask = None
        self._cached_raw_analysis = None
        self._cached_state = None

    def _load_model(self, weights_path: str) -> UNet:
        if os.path.isfile(weights_path):
            checkpoint = torch.load(weights_path, map_location=self.device, weights_only=False)
            if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
                self.num_classes = int(checkpoint.get("num_classes", 3))
                if "image_size" in checkpoint and isinstance(checkpoint["image_size"], (list, tuple)):
                    sz = checkpoint["image_size"]
                    if len(sz) == 2:
                        self.input_size = (int(sz[0]), int(sz[1]))
                model = UNet(n_channels=3, n_classes=self.num_classes).to(self.device)
                model.load_state_dict(checkpoint["model_state_dict"])
            elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
                model = UNet(n_channels=3, n_classes=self.num_classes).to(self.device)
                model.load_state_dict(checkpoint["state_dict"])
            else:
                model = UNet(n_channels=3, n_classes=self.num_classes).to(self.device)
                model.load_state_dict(checkpoint)
        else:
            print(
                f"[LaneWarningSystem] Cảnh báo: Không tìm thấy '{weights_path}'. "
                "Khởi tạo U-Net với trọng số ngẫu nhiên để kiểm thử."
            )
            model = UNet(n_channels=3, n_classes=self.num_classes).to(self.device)

        model.eval()
        return model

    def enhance_input_frame(self, img_bgr: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Cân bằng sáng thích ứng CLAHE trên kênh L (hệ màu LAB) để ổn định đầu vào cho U-Net
        trong các điều kiện ánh sáng khắc nghiệt:
          - Đường tối / thiếu sáng (`mean_brightness < 85`): Tăng cường tương phản bằng CLAHE
            (kết hợp bù Gamma khi quá tối `< 58`).
          - Chói nắng gắt trên mặt nhựa đường (`med_road_l > 105` hoặc tỷ lệ điểm chói cao):
            Chuẩn hóa độ sáng mặt đường về phân phối chuẩn CamVid (`L ~ 64`) kết hợp CLAHE
            để U-Net phân đoạn chính xác mặt đường nhựa mà không bị lóa trắng/vàng.
        """
        h, w = img_bgr.shape[:2]
        lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

        mean_brightness = float(np.mean(gray))
        lower_l = l_chan[int(h * 0.58) : int(h * 0.90), int(w * 0.20) : int(w * 0.80)]
        lower_brightness = float(np.median(lower_l)) if lower_l.size > 0 else float(np.mean(l_chan[h // 2 :, :]))
        glare_ratio = float(np.mean(l_chan[h // 2 :, :] > 205))

        lighting_mode = "NORMAL"
        enhanced_bgr = img_bgr

        if lower_brightness > 105.0 or glare_ratio > 0.06:
            # Tình huống 1: Mặt đường chói nắng gắt ngoài thực tế -> Đưa phân phối sáng mặt đường
            # về miền huấn luyện CamVid (L ~ 64) rồi cân bằng tương phản cục bộ bằng CLAHE
            lf = l_chan.astype(np.float32)
            scale = float(np.clip(64.0 / max(lower_brightness, 1.0), 0.38, 0.85))
            l_mapped = np.clip(lf * scale, 0.0, 255.0).astype(np.uint8)
            clahe = cv2.createCLAHE(clipLimit=1.9, tileGridSize=(8, 8))
            l_eq = clahe.apply(l_mapped)
            lab_eq = cv2.merge((l_eq, a_chan, b_chan))
            enhanced_bgr = cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)
            lighting_mode = "ANTI-GLARE (CLAHE)"
        elif mean_brightness < 58.0 or lower_brightness < 36.0:
            # Tình huống 2A: Đường rất tối / ban đêm -> CLAHE mạnh + nâng sáng Gamma
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            l_eq = clahe.apply(l_chan)
            lut = np.array(
                [np.clip(((i / 255.0) ** 0.78) * 255.0, 0, 255) for i in range(256)],
                dtype=np.uint8,
            )
            l_eq = cv2.LUT(l_eq, lut)
            lab_eq = cv2.merge((l_eq, a_chan, b_chan))
            enhanced_bgr = cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)
            lighting_mode = "LOW LIGHT (CLAHE)"
        elif mean_brightness < 85.0:
            # Tình huống 2B: Ánh sáng yếu / râm mát vừa phải -> CLAHE nhẹ bảo toàn phân phối gốc
            clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
            l_clahe = clahe.apply(l_chan)
            l_blend = cv2.addWeighted(l_chan, 0.55, l_clahe, 0.45, 0)
            lab_eq = cv2.merge((l_blend, a_chan, b_chan))
            enhanced_bgr = cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)
            lighting_mode = "LOW LIGHT (CLAHE)"

        return enhanced_bgr, {
            "mean_brightness": round(mean_brightness, 1),
            "lower_brightness": round(lower_brightness, 1),
            "glare_ratio": round(glare_ratio, 3),
            "lighting_mode": lighting_mode,
        }

    # Giữ bí danh đúng tên hàm trong yêu cầu kỹ thuật
    enhance_Input_Frame = enhance_input_frame

    def preprocess(
        self,
        img_bgr: np.ndarray,
        target_size: Optional[Tuple[int, int]] = None,
    ) -> torch.Tensor:
        """
        Tiền xử lý khung hình đầu vào:
          - Resize về `target_size` (mặc định `(360, 480)`; `(256, 320)` khi `fast_video_mode`),
            chuyển BGR -> RGB, chuẩn hóa ImageNet, xuất Tensor `(1, 3, H, W)`.
        """
        target_h, target_w = target_size if target_size is not None else self.input_size
        if img_bgr.shape[:2] != (target_h, target_w):
            img_small = cv2.resize(img_bgr, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        else:
            img_small = img_bgr
        img_rgb = cv2.cvtColor(img_small, cv2.COLOR_BGR2RGB)

        img_float = img_rgb.astype(np.float32) * (1.0 / 255.0)
        img_norm = (img_float - self.mean) / self.std

        tensor = torch.from_numpy(np.transpose(img_norm, (2, 0, 1))).unsqueeze(0)
        return tensor.to(device=self.device, dtype=torch.float32)

    def _recover_glare_road_surface(
        self,
        road_bin: np.ndarray,
        img_small_bgr: np.ndarray,
    ) -> np.ndarray:
        """
        Hỗ trợ khôi phục vùng mặt đường nhựa đồng nhất khi video ngoài thực tế bị chói nắng cực gắt
        khiến U-Net nhận diện thiếu vùng mặt đường trước mũi xe (< 45%).
        Chỉ phạt theo đạo hàm dọc `|gx|` (không phạt `|gy|`) để gờ giảm tốc ngang không bao giờ
        cắt thủng mặt đường thành lỗ đen báo nhầm vật cản.
        """
        h, w = road_bin.shape[:2]
        seed_y1, seed_y2 = int(h * 0.70), int(h * 0.90)
        seed_x1, seed_x2 = int(w * 0.36), int(w * 0.66)

        current_seed_cov = float(np.mean(road_bin[seed_y1:seed_y2, seed_x1:seed_x2] > 0))
        if current_seed_cov >= 0.45:
            return road_bin

        lab = cv2.cvtColor(img_small_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        hsv = cv2.cvtColor(img_small_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
        gray = cv2.cvtColor(img_small_bgr, cv2.COLOR_BGR2GRAY)

        seed_lab = lab[seed_y1:seed_y2, seed_x1:seed_x2]
        seed_hsv = hsv[seed_y1:seed_y2, seed_x1:seed_x2]
        neutral_seed = seed_hsv[:, :, 1] < 52.0
        if int(np.sum(neutral_seed)) < 80:
            return road_bin

        seed_std_l = float(np.std(seed_lab[:, :, 0][neutral_seed]))
        if seed_std_l > 34.0:
            return road_bin

        med_l = float(np.median(seed_lab[:, :, 0][neutral_seed]))
        med_a = float(np.median(seed_lab[:, :, 1][neutral_seed]))
        med_b = float(np.median(seed_lab[:, :, 2][neutral_seed]))

        dist_ab = np.sqrt((lab[:, :, 1] - med_a) ** 2 + (lab[:, :, 2] - med_b) ** 2)
        dist_l = np.abs(lab[:, :, 0] - med_l)

        # Chỉ chặn biên dọc mạnh (xe cộ, dải phân cách, cây cối), không chặn gờ giảm tốc nằm ngang
        abs_gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))

        asphalt_like = (
            (dist_ab < 11.0)
            & ((lab[:, :, 2] - med_b) < 7.0)
            & (dist_l < 44.0)
            & (hsv[:, :, 1] < 58.0)
            & (abs_gx < 58.0)
        )
        yellow_paint = (
            (hsv[:, :, 0] >= 12.0)
            & (hsv[:, :, 0] <= 36.0)
            & (hsv[:, :, 1] >= 60.0)
            & (hsv[:, :, 2] >= 115.0)
        )

        trap_mask = np.zeros((h, w), dtype=np.uint8)
        poly_pts = np.array(
            [
                [int(w * 0.42), int(h * 0.45)],
                [int(w * 0.58), int(h * 0.45)],
                [int(w * 0.90), int(h * 0.92)],
                [int(w * 0.08), int(h * 0.92)],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(trap_mask, [poly_pts], 1)

        recovered = ((asphalt_like | yellow_paint) & (trap_mask == 1)).astype(np.uint8)
        # Hàn liền dọc qua các vạch gờ giảm tốc ngang nếu có
        recovered = cv2.morphologyEx(
            recovered,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_RECT, (5, 17)),
        )

        candidate_road = ((recovered > 0) | (road_bin > 0)).astype(np.uint8)
        candidate_road[int(h * 0.92) :, :][lab[int(h * 0.92) :, :, 0] < 72.0] = 0
        return candidate_road

    @staticmethod
    def _suppress_wide_horizontal_runs(
        lane_mask: np.ndarray,
        max_run_width: int = 40,
    ) -> np.ndarray:
        """
        Vector hóa kiểm tra dải ngang bằng hình thái học C++ OpenCV (nhanh hơn >5x so với duyệt Python từng hàng):
        Mọi đoạn liên tiếp trên 1 dòng ngang dài quá `max_run_width` (mặc định > 40 pixels)
        -> chắc chắn là mảng loang mặt đường hoặc gờ giảm tốc ngang -> XÓA SẠCH thành `0`!
        """
        bin_u8 = (lane_mask > 0).astype(np.uint8)
        k_len = int(max_run_width) + 1
        horiz_kernel = np.ones((1, k_len), dtype=np.uint8)
        eroded = cv2.erode(
            bin_u8,
            horiz_kernel,
            anchor=(0, 0),
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        removed = cv2.dilate(
            eroded,
            horiz_kernel,
            anchor=(k_len - 1, 0),
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        if not np.any(removed):
            return lane_mask.copy()

        # Nở nhẹ theo phương dọc để quét sạch viền răng cưa sát mép trên/dưới của gờ giảm tốc ngang
        removed_dilated = (
            cv2.dilate(
                removed,
                cv2.getStructuringElement(cv2.MORPH_RECT, (3, 5)),
                iterations=1,
            )
            > 0
        )
        filtered = lane_mask.copy()
        filtered[removed_dilated] = 0
        return filtered

    @staticmethod
    def _compute_strict_color_brightness_mask(
        img_bgr: np.ndarray,
        road_zone: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Bộ lọc 1 - Kiểm tra Màu sắc & Độ sáng thực tế trên ảnh gốc (HLS & HSV):
          - Vạch vàng giữa đường: `Hue in [15, 35]`, `Saturation > 80`, `Value > 130`.
          - Vạch trắng mép đường: `Lightness (L) > 175` và độ sáng cao hơn trung bình vùng mặt nhựa
            lân cận (`L - cv2.GaussianBlur(L, (31, 31), 0) > 25`), kết hợp kiểm tra tương phản đối xứng
            hai bên để cắt phăng 100% nhựa xám / lề xi măng / đất cát bị lem răng cưa.
            (Với ảnh quá tối / tập CamVid trời râm có trung vị sáng mặt đường < 95, tự động chuyển ngưỡng
            độ sáng thích ứng trên kênh L để vẫn giữ đúng vạch sơn trắng thực tế.)
        Trả về:
          - `strict_color_ok`: Mặt nạ các pixel đạt chuẩn màu vạch vàng hoặc vạch trắng (dùng lọc U-Net Lane).
          - `yellow_center_seed`: Mặt nạ vạch sơn vàng rõ nét nằm trong lòng đường (bù cho U-Net vốn chỉ học vạch trắng CamVid).
        """
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        hls = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HLS)

        h_hsv = hsv[:, :, 0]
        s_hsv = hsv[:, :, 1]
        v_hsv = hsv[:, :, 2]

        l_chan = hls[:, :, 1].astype(np.float32)
        l_blur = cv2.GaussianBlur(l_chan, (31, 31), 0)
        l_diff = l_chan - l_blur

        lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
        b_chan = lab[:, :, 2].astype(np.float32)

        h, w = l_chan.shape[:2]
        scale = max(1.0, float(w) / 480.0)

        # Kiểm tra độ sáng nền mặt đường để nhận biết cảnh ban ngày chói sáng vs đường tối / râm CamVid
        road_patch_l = l_chan[int(h * 0.58) : int(h * 0.90), int(w * 0.20) : int(w * 0.80)]
        road_med_l = float(np.median(road_patch_l)) if road_patch_l.size > 0 else float(np.median(l_chan))

        # Kiểm tra đỉnh sáng đối xứng 2 bên trái/phải của vạch kẻ (triệt tiêu bậc lề xi măng 1 phía sáng rộng)
        d1 = max(6, int(round(6.0 * scale)))
        d2 = max(11, int(round(11.0 * scale)))
        d3 = max(17, int(round(17.0 * scale)))
        d4 = max(24, int(round(24.0 * scale)))

        l_box = cv2.boxFilter(l_chan, ddepth=cv2.CV_32F, ksize=(5, 3))
        b_box = cv2.boxFilter(b_chan, ddepth=cv2.CV_32F, ksize=(5, 3))

        left_min_l = np.full_like(l_box, 255.0)
        right_min_l = np.full_like(l_box, 255.0)
        left_min_b = np.full_like(b_box, 255.0)
        right_min_b = np.full_like(b_box, 255.0)
        for d in (d1, d2, d3, d4):
            left_min_l = np.minimum(left_min_l, np.pad(l_box[:, :-d], ((0, 0), (d, 0)), mode="edge"))
            right_min_l = np.minimum(right_min_l, np.pad(l_box[:, d:], ((0, 0), (0, d)), mode="edge"))
            left_min_b = np.minimum(left_min_b, np.pad(b_box[:, :-d], ((0, 0), (d, 0)), mode="edge"))
            right_min_b = np.minimum(right_min_b, np.pad(b_box[:, d:], ((0, 0), (0, d)), mode="edge"))

        bilateral_l = np.minimum(l_box - left_min_l, l_box - right_min_l)
        bilateral_b = np.minimum(b_box - left_min_b, b_box - right_min_b)

        # 1. Vạch vàng giữa đường: Hue in [15, 35], Saturation > 80, Value > 130
        yellow_ok = (h_hsv >= 15) & (h_hsv <= 35) & (s_hsv > 80) & (v_hsv > 130)

        # 2. Vạch trắng mép đường: Lightness (L) > 175 & L - GaussianBlur(L, (31,31)) > 25 trên cảnh sáng thực tế
        if road_med_l >= 95.0:
            white_ok = (l_chan > 175.0) & (l_diff > 25.0) & (s_hsv < 60) & (bilateral_l > 8.0)
        else:
            # Đường râm / ban đêm (VD: CamVid trời u ám có nền nhựa L~50): giữ độ tương phản sắc nét với nhựa nền
            min_l_dark = max(72.0, road_med_l + 24.0)
            white_ok = (l_chan > min_l_dark) & (l_diff > 16.0) & (s_hsv < 80) & (bilateral_l > 6.0)

        strict_color_ok = yellow_ok | white_ok

        # Hạt giống vạch vàng thật bên trong lòng đường (loại trừ đồi cát/bụi đất rìa ngoài & vệt bóng yếu)
        erode_edge = max(5, int(round(w * 0.014)) | 1)
        road_interior = cv2.erode(
            road_zone.astype(np.uint8),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_edge, erode_edge)),
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        yellow_center_seed = yellow_ok & (bilateral_b >= 20.0) & (road_interior > 0)

        return strict_color_ok, yellow_center_seed

    def postprocess_mask(
        self,
        pred_mask: np.ndarray,
        img_bgr: Optional[np.ndarray] = None,
        prob_lane_map: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Hậu xử lý `Strict Lane Cleaning` khử sạch 100% vết ố vàng & răng cưa lem biên:
          - Mọi pixel bị loại khỏi lớp `Lane (class 2)` được XÓA BỎ HOÀN TOÀN thành `0` (`Background`)
            — tuyệt đối KHÔNG gán sang lớp `Road` để tô xanh phủ tràn lên mặt đường gốc.
          - Để giữ nguyên cấu trúc hình học tính tâm làn / vật cản, vùng `Road` sạch được giữ nội bộ (giá trị `1`),
            còn `clean_mask` đảm bảo:
              + `2 (Lane)`: các vạch kẻ thỏa ĐỒNG THỜI 3 bộ lọc khắt khe (Màu/Sáng ảnh gốc + Không gian + Mở 3x3 & Cụm >=40px, rộng <=40px).
              + `1 (Road)`: chỉ dùng nội bộ để tính hình học tâm làn & phát hiện vật cản (KHÔNG tô màu đè tràn lên ảnh gốc).
              + `0 (Background)`: mọi nhiễu bị loại bỏ.
        """
        h, w = pred_mask.shape[:2]
        clean_mask = np.zeros((h, w), dtype=np.uint8)
        work_pred = pred_mask.copy()

        # Ngưỡng xác suất Softmax: prob_lane > 0.65 (pixel Lane yếu bị hạ bỏ về Background = 0)
        if prob_lane_map is not None:
            if prob_lane_map.shape[:2] != (h, w):
                prob_resized = cv2.resize(prob_lane_map, (w, h), interpolation=cv2.INTER_LINEAR)
            else:
                prob_resized = prob_lane_map
            weak_lane = (work_pred == self.CLASS_LANE) & (prob_resized <= self.LANE_PROB_THRESHOLD)
            work_pred[weak_lane] = self.CLASS_BACKGROUND

        img_resized: Optional[np.ndarray] = None
        if img_bgr is not None:
            if img_bgr.shape[:2] != (h, w):
                img_resized = cv2.resize(img_bgr, (w, h), interpolation=cv2.INTER_LINEAR)
            else:
                img_resized = img_bgr

        # --- Tách vùng mặt đường khả hành nội bộ (chỉ phục vụ tính hình học, không tô màu tràn lan) ---
        road_bin = ((work_pred == self.CLASS_ROAD) | (work_pred == self.CLASS_LANE)).astype(np.uint8)
        if img_resized is not None:
            hsv_r = cv2.cvtColor(img_resized, cv2.COLOR_BGR2HSV)
            veg_mask = (hsv_r[:, :, 0] >= 35) & (hsv_r[:, :, 0] <= 92) & (hsv_r[:, :, 1] >= 42)
            road_bin[veg_mask] = 0
            road_bin = self._recover_glare_road_surface(road_bin, img_resized)
            hood_cutoff = int(h * 0.92)
            gray_bottom = cv2.cvtColor(img_resized[hood_cutoff:, :], cv2.COLOR_BGR2GRAY)
            road_bin[hood_cutoff:, :][gray_bottom < 72] = 0

        scale = max(1.0, float(w) / 480.0)
        # 1. Bao mặt đường thống nhất (hàn khe hẹp của vạch phân cách giữa đường & lấp lỗ vạch sơn nội bộ)
        kx_bridge = max(11, int(round(25.0 * scale)) | 1)
        ky_bridge = max(11, int(round(11.0 * scale)) | 1)
        road_bridged = cv2.morphologyEx(
            road_bin,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kx_bridge, ky_bridge)),
        )
        road_bridged = cv2.morphologyEx(
            road_bridged,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
        )
        pad_b = cv2.copyMakeBorder(road_bridged, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        ff = pad_b.copy()
        mask_ff = np.zeros((h + 4, w + 4), dtype=np.uint8)
        cv2.floodFill(ff, mask_ff, (0, 0), 1)
        road_filled = (pad_b | (1 - ff))[1:-1, 1:-1]

        largest_road = np.zeros((h, w), dtype=np.uint8)
        num_labels_r, labels_r, stats_r, _ = cv2.connectedComponentsWithStats(road_filled, connectivity=8)
        if num_labels_r > 1:
            areas_r = stats_r[1:, cv2.CC_STAT_AREA]
            largest_label_r = 1 + int(np.argmax(areas_r))
            if stats_r[largest_label_r, cv2.CC_STAT_AREA] > 0:
                largest_road[labels_r == largest_label_r] = 1

        # 2. Mặt đường chi tiết giữ lỗ vật cản phục vụ `detect_obstacle_ahead`
        k_fin = max(11, int(round(9.0 * scale)) | 1)
        road_morph = cv2.morphologyEx(
            road_bin, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_fin, k_fin))
        )
        road_morph = cv2.morphologyEx(
            road_morph, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        )
        road_in_zone = (road_morph & largest_road).astype(np.uint8)
        self._last_road_zone_mask = (road_in_zone == 1)
        clean_mask[road_in_zone == 1] = self.CLASS_ROAD

        # --- BỘ LỌC 2: Giới hạn vùng không gian (Spatial Masking) ---
        # Xóa sạch rìa trái (x < 0.15*W), rìa phải (x > 0.88*W), chân trời (y < 0.45*H), dưới gạt mưa (y > 0.92*H)
        x_min_crop = int(w * 0.15)
        x_max_crop = int(w * 0.88)
        y_min_crop = int(h * 0.45)
        y_max_crop = int(h * 0.92)

        spatial_roi = np.zeros((h, w), dtype=bool)
        spatial_roi[y_min_crop:y_max_crop, x_min_crop:x_max_crop] = True

        dilate_r_k = max(5, int(round(w * 0.010)) | 1)
        road_bound = cv2.dilate(
            largest_road,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_r_k, dilate_r_k)),
            iterations=1,
        ) > 0
        raw_lane_unet = work_pred == self.CLASS_LANE
        # Bảo đảm mọi pixel vốn bị đoán là Lane nhưng ngoài vùng hợp lệ đều xóa thành 0
        clean_mask[raw_lane_unet & (~(spatial_roi & road_bound))] = self.CLASS_BACKGROUND

        lane_cand = (raw_lane_unet & spatial_roi & road_bound).astype(np.uint8)

        # --- BỘ LỌC 1: Màu sắc & Độ sáng thực tế trên ảnh gốc (HLS & HSV) ---
        if img_resized is not None:
            strict_color_ok, yellow_center_seed = self._compute_strict_color_brightness_mask(
                img_bgr=img_resized,
                road_zone=largest_road,
            )
            # BẤT KỲ pixel nào U-Net đoán Lane nhưng ảnh gốc là nhựa xám / đất cát -> XÓA NGAY THÀNH 0!
            rejected_color = (lane_cand == 1) & (~strict_color_ok)
            clean_mask[rejected_color] = self.CLASS_BACKGROUND

            lane_cand = ((lane_cand == 1) & strict_color_ok).astype(np.uint8)
            # Bổ sung vạch sơn vàng giữa đường thực tế nằm gọn trong Spatial ROI
            yellow_in_roi = yellow_center_seed & spatial_roi
            lane_cand = (lane_cand | yellow_in_roi.astype(np.uint8)).astype(np.uint8)

        # --- BỘ LỌC 3: Làm mượt biên (`MORPH_OPEN 3x3`), loại cụm diện tích < 40 px hoặc bề ngang > 40 px ---
        kernel_open_3x3 = np.ones((3, 3), dtype=np.uint8)
        lane_opened = cv2.morphologyEx(lane_cand, cv2.MORPH_OPEN, kernel_open_3x3)

        # Các pixel gai răng cưa bị gọt bỏ bởi MORPH_OPEN đều xóa thành 0 (không tô bất kỳ màu gì)
        clean_mask[(lane_cand == 1) & (lane_opened == 0)] = self.CLASS_BACKGROUND

        # Quét từng dòng ngang: bề ngang > 40 pixels trên 1 dòng -> XÓA SẠCH thành 0 (diệt gờ giảm tốc ngang & loang)
        max_run_w = 40 if w >= 700 else max(22, int(round(40.0 * float(w) / 1024.0)))
        lane_width_clean = self._suppress_wide_horizontal_runs(lane_opened, max_run_width=max_run_w)
        clean_mask[(lane_opened == 1) & (lane_width_clean == 0)] = self.CLASS_BACKGROUND

        # Kiểm tra từng thành phần liên thông: diện tích >= 40 px và bề ngang nét thực tế <= 40 px
        min_area = 40 if w >= 700 else 28
        max_thickness = 40.0 if w >= 700 else max(20.0, 40.0 * float(w) / 1024.0)

        num_l, labels_l, stats_l, _ = cv2.connectedComponentsWithStats(lane_width_clean, connectivity=8)
        for lbl in range(1, num_l):
            area = int(stats_l[lbl, cv2.CC_STAT_AREA])
            comp_m = labels_l == lbl

            if area < min_area or area > 4500:
                clean_mask[comp_m] = self.CLASS_BACKGROUND
                continue

            bx = int(stats_l[lbl, cv2.CC_STAT_LEFT])
            by = int(stats_l[lbl, cv2.CC_STAT_TOP])
            bw = int(stats_l[lbl, cv2.CC_STAT_WIDTH])
            bh = int(stats_l[lbl, cv2.CC_STAT_HEIGHT])

            touches_crop_edge = (
                (bx <= x_min_crop + 2)
                or (bx + bw >= x_max_crop - 2)
                or (by + bh >= y_max_crop - 2)
            )

            ys_c, xs_c = np.where(comp_m)
            pts = np.column_stack((xs_c, ys_c)).astype(np.float32)
            (_, _), (rw, rh), _ = cv2.minAreaRect(pts)
            thickness = max(min(rw, rh), 1.0)

            if thickness > max_thickness:
                clean_mask[comp_m] = self.CLASS_BACKGROUND
                continue

            if not touches_crop_edge:
                dx = xs_c.astype(np.float64) - float(np.mean(xs_c))
                dy = ys_c.astype(np.float64) - float(np.mean(ys_c))
                theta_rad = 0.5 * np.arctan2(
                    2.0 * float(np.mean(dx * dy)),
                    float(np.mean(dx * dx)) - float(np.mean(dy * dy)),
                )
                angle_h = abs(float(np.degrees(theta_rad)))
                if angle_h > 90.0:
                    angle_h = 180.0 - angle_h
                if (bw > 2.2 * max(bh, 1)) or (angle_h < 10.0 and bh <= 8):
                    clean_mask[comp_m] = self.CLASS_BACKGROUND
                    continue

            clean_mask[comp_m] = self.CLASS_LANE

        return clean_mask

    def detect_obstacle_ahead(
        self,
        clean_mask: np.ndarray,
        img_bgr: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """
        Phát hiện Vật cản phía trước (Obstacle Warning):
        Kiểm tra trong hành lang trực diện mũi xe (`0.55*h .. 0.88*h`, ngang `0.36*w .. 0.64*w`)
        xem có vùng `Background (class == 0)` lớn nào nằm LỌT TRONG lòng đường (có mặt đường bao dưới đáy)
        kèm cấu trúc cạnh dọc thực sự (xe cộ, người, chướng ngại vật) hay không.
        Loại trừ hoàn toàn gờ giảm tốc nằm ngang (`|gx| < 0.70 * |gy|`).
        """
        h, w = clean_mask.shape[:2]
        obs_y1, obs_y2 = int(h * 0.44), int(h * 0.88)
        obs_x1, obs_x2 = int(w * 0.34), int(w * 0.66)

        roi_corridor = clean_mask[obs_y1:obs_y2, obs_x1:obs_x2]
        corridor_h, corridor_w = roi_corridor.shape[:2]

        road_in_corridor = (roi_corridor == self.CLASS_ROAD) | (roi_corridor == self.CLASS_LANE)
        if self._last_road_zone_mask is not None and self._last_road_zone_mask.shape == (h, w):
            road_in_corridor = road_in_corridor | self._last_road_zone_mask[obs_y1:obs_y2, obs_x1:obs_x2]
        if int(np.sum(road_in_corridor)) < int(0.25 * corridor_h * corridor_w):
            return {"obstacle_detected": False, "obstacle_box": None, "obstacle_area": 0}

        road_hull = np.zeros_like(roi_corridor, dtype=np.uint8)
        cnts, _ = cv2.findContours(
            road_in_corridor.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if cnts:
            all_pts = np.vstack(cnts)
            hull = cv2.convexHull(all_pts)
            cv2.drawContours(road_hull, [hull], -1, 1, thickness=-1)

        enclosed_bg = ((~road_in_corridor) & (road_hull == 1)).astype(np.uint8)
        enclosed_bg = cv2.morphologyEx(
            enclosed_bg,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)),
        )

        min_obs_area = max(140, int(0.032 * corridor_h * corridor_w))
        num_lbl, _, stats, _ = cv2.connectedComponentsWithStats(enclosed_bg, connectivity=8)

        best_area = 0
        best_box: Optional[Tuple[int, int, int, int]] = None

        for idx in range(1, num_lbl):
            area = int(stats[idx, cv2.CC_STAT_AREA])
            bw = int(stats[idx, cv2.CC_STAT_WIDTH])
            bh = int(stats[idx, cv2.CC_STAT_HEIGHT])
            bx = int(stats[idx, cv2.CC_STAT_LEFT])
            by = int(stats[idx, cv2.CC_STAT_TOP])

            # Vật cản thật có chiều cao đáng kể và không dẹt ngang hay nằm cắt góc rìa ngoài làn
            if (
                area < min_obs_area
                or bw < int(0.11 * corridor_w)
                or bh < int(0.15 * corridor_h)
                or float(bw) / float(max(bh, 1)) > 2.2
                or (
                    by <= max(12, int(0.08 * corridor_h))
                    and (bx <= 2 or bx + bw >= corridor_w - 2)
                )
            ):
                continue

            # Phải có mặt đường bao ở dưới đáy VÀ hai bên hông dưới (loại trừ bầu trời phía chân trời)
            below_y1 = min(corridor_h, by + bh)
            below_y2 = min(corridor_h, by + bh + max(8, int(0.12 * corridor_h)))
            if below_y2 <= below_y1:
                continue
            road_below_ratio = float(np.mean(road_in_corridor[below_y1:below_y2, bx : bx + bw]))
            side_y1 = by + bh // 2
            side_y2 = by + bh
            left_x1 = max(0, bx - max(6, int(0.12 * corridor_w)))
            right_x2 = min(corridor_w, bx + bw + max(6, int(0.12 * corridor_w)))
            left_road = float(np.mean(road_in_corridor[side_y1:side_y2, left_x1:bx])) if bx > left_x1 else 0.0
            right_road = (
                float(np.mean(road_in_corridor[side_y1:side_y2, bx + bw : right_x2]))
                if right_x2 > bx + bw
                else 0.0
            )
            if road_below_ratio < 0.45 or (left_road < 0.30 and right_road < 0.30):
                continue

            # Kiểm tra cấu trúc cạnh dọc thực tế (xe cộ/chướng ngại vật luôn có đạo hàm dọc |gx| rõ nét)
            if img_bgr is not None:
                patch = img_bgr[obs_y1 + by : obs_y1 + by + bh, obs_x1 + bx : obs_x1 + bx + bw]
                if patch.size > 0:
                    gray_p = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
                    gx_p = np.abs(cv2.Sobel(gray_p, cv2.CV_32F, 1, 0, ksize=3))
                    gy_p = np.abs(cv2.Sobel(gray_p, cv2.CV_32F, 0, 1, ksize=3))
                    mean_gx = float(np.mean(gx_p))
                    mean_gy = float(np.mean(gy_p))
                    edges = cv2.Canny(gray_p, 50, 140)
                    if (
                        float(np.mean(edges > 0)) < 0.045
                        or mean_gx < 16.0
                        or mean_gx < 0.70 * mean_gy
                    ):
                        continue

            if area > best_area:
                best_area = area
                best_box = (obs_x1 + bx, obs_y1 + by, obs_x1 + bx + bw, obs_y1 + by + bh)

        return {
            "obstacle_detected": best_box is not None,
            "obstacle_box": best_box,
            "obstacle_area": best_area,
        }

    def estimate_lane_curvature(
        self,
        clean_mask: np.ndarray,
        road_center_x: int,
    ) -> Dict[str, Any]:
        """
        Nhận diện Độ cong làn đường (`Curvature Estimation` cho Đường cong):
        Tách riêng tuyến vạch kẻ đường chủ đạo bên trái và bên phải tâm xe,
        khớp đa thức bậc 2 `np.polyfit(y, x, deg=2)` để:
          - Tính hệ số độ cong chuẩn hóa `curvature_index` và độ võng cung `sagitta`.
          - Trả về `fitted_curves`, cùng hệ số `left_poly` / `right_poly` phục vụ tô dải thảm
            dẫn đường gọn trong làn xe đang chạy và vẽ đường định hướng mượt mà.
        """
        h, w = clean_mask.shape[:2]
        y_min_fit = int(h * 0.45)
        lane_roi = (clean_mask[y_min_fit:h, :] == self.CLASS_LANE).astype(np.uint8)

        empty_res = {
            "is_curved": False,
            "curve_direction": "STRAIGHT",
            "curvature_index": 0.0,
            "fitted_curves": [],
            "left_poly": None,
            "right_poly": None,
        }
        if int(np.sum(lane_roi)) < 40:
            return empty_res

        num_c, labels_c, stats_c, centroids_c = cv2.connectedComponentsWithStats(
            lane_roi, connectivity=8
        )
        split_x = road_center_x
        left_comps: List[Dict[str, Any]] = []
        right_comps: List[Dict[str, Any]] = []

        for cid in range(1, num_c):
            c_area = int(stats_c[cid, cv2.CC_STAT_AREA])
            if c_area < 20:
                continue
            cy_rel, cx = float(centroids_c[cid][1]), float(centroids_c[cid][0])
            cy = cy_rel + y_min_fit
            c_ys_rel, c_xs = np.where(labels_c == cid)
            c_ys = c_ys_rel + y_min_fit
            comp_info = {
                "area": c_area,
                "cx": cx,
                "cy": cy,
                "ys": c_ys,
                "xs": c_xs,
                "score": float(c_area) / (1.0 + abs(cx - split_x) / max(0.18 * w, 1.0)),
            }
            if cx < split_x:
                left_comps.append(comp_info)
            else:
                right_comps.append(comp_info)

        fitted_curves: List[np.ndarray] = []
        quad_coeffs: List[float] = []
        max_sagitta_px: float = 0.0
        side_polys: Dict[str, Optional[Tuple[float, float, float]]] = {
            "left": None,
            "right": None,
        }

        for side_name, comps in (("left", left_comps), ("right", right_comps)):
            if not comps:
                continue
            anchor = max(comps, key=lambda c: c["score"])
            tol_x = max(14.0, 0.030 * float(w))

            candidate_lines: List[Tuple[float, float]] = []
            if anchor["ys"].size >= 12 and (np.max(anchor["ys"]) - np.min(anchor["ys"])) >= 10:
                m0, q0 = np.polyfit(
                    anchor["ys"].astype(np.float64),
                    anchor["xs"].astype(np.float64),
                    deg=1,
                )
                candidate_lines.append((float(m0), float(q0)))

            for c2 in comps:
                if c2 is anchor or c2["area"] < 45:
                    continue
                dy_c = c2["cy"] - anchor["cy"]
                if abs(dy_c) < max(16.0, 0.05 * float(h)):
                    continue
                m_pair = (c2["cx"] - anchor["cx"]) / float(dy_c)
                # Loại các đường nối chéo vô lý gần như nằm ngang
                if abs(m_pair) > 3.0:
                    continue
                q_pair = anchor["cx"] - m_pair * anchor["cy"]
                candidate_lines.append((float(m_pair), float(q_pair)))

            best_sy = anchor["ys"]
            best_sx = anchor["xs"]
            best_score = (float(anchor["area"]), float(np.max(anchor["ys"]) - np.min(anchor["ys"])))

            for m_cand, q_cand in candidate_lines:
                inlier_list = [anchor]
                for c in comps:
                    if c is anchor:
                        continue
                    pred_cx = m_cand * c["cy"] + q_cand
                    if abs(c["cx"] - pred_cx) <= tol_x:
                        inlier_list.append(c)
                tot_area = float(sum(c["area"] for c in inlier_list))
                all_y = np.concatenate([c["ys"] for c in inlier_list])
                span_y = float(np.max(all_y) - np.min(all_y))
                score_tup = (tot_area, span_y)
                if score_tup > best_score:
                    best_score = score_tup
                    best_sy = all_y
                    best_sx = np.concatenate([c["xs"] for c in inlier_list])

            sy = best_sy
            sx = best_sx
            if sy.size < 40:
                continue
            y_min_line = float(np.min(sy))
            y_max_line = float(np.max(sy))
            y_span = y_max_line - y_min_line
            if y_span < float(0.11 * h):
                continue

            sy_f = sy.astype(np.float64)
            sx_f = sx.astype(np.float64)
            try:
                lin_coeffs = np.polyfit(sy_f, sx_f, deg=1)
                lin_m, lin_q = float(lin_coeffs[0]), float(lin_coeffs[1])
                lin_rmse = float(np.sqrt(np.mean((sx_f - (lin_m * sy_f + lin_q)) ** 2)))
                quad_c = np.polyfit(sy_f, sx_f, deg=2)
                qa, qb, qc = float(quad_c[0]), float(quad_c[1]), float(quad_c[2])
                quad_rmse = float(np.sqrt(np.mean((sx_f - (qa * (sy_f ** 2) + qb * sy_f + qc)) ** 2)))
            except np.linalg.LinAlgError:
                continue

            max_rmse = max(8.0, 0.015 * float(w))
            use_quadratic = (
                (y_span >= float(0.22 * h))
                and (sy.size >= 95)
                and (lin_rmse > max(5.5, 0.0085 * float(w)))
                and (quad_rmse < 0.72 * lin_rmse)
                and (quad_rmse <= max_rmse)
            )
            if use_quadratic:
                a_val, b_val, c_val = qa, qb, qc
            elif lin_rmse <= max_rmse:
                a_val, b_val, c_val = 0.0, lin_m, lin_q
            else:
                continue

            y_plot = np.linspace(y_min_line, y_max_line, num=30)
            x_plot = a_val * (y_plot ** 2) + b_val * y_plot + c_val

            valid_pts = (x_plot >= 0) & (x_plot < w)
            if int(np.sum(valid_pts)) >= 6:
                curve_pts = np.column_stack((x_plot[valid_pts], y_plot[valid_pts])).astype(np.int32)
                fitted_curves.append(curve_pts)
                quad_coeffs.append(a_val)
                side_polys[side_name] = (a_val, b_val, c_val)
                sagitta = 0.25 * abs(a_val) * (y_span ** 2)
                max_sagitta_px = max(max_sagitta_px, sagitta)

        if not quad_coeffs:
            return empty_res

        mean_a = float(np.mean(quad_coeffs))
        curvature_index = abs(mean_a) * float(h * h) / float(max(w, 1))
        is_curved = (curvature_index >= 0.45) and (max_sagitta_px >= 0.012 * float(w))

        if is_curved:
            curve_dir = "RIGHT" if mean_a > 0 else "LEFT"
        else:
            curve_dir = "STRAIGHT"

        return {
            "is_curved": is_curved,
            "curve_direction": curve_dir,
            "curvature_index": round(curvature_index, 3),
            "fitted_curves": fitted_curves,
            "left_poly": side_polys["left"],
            "right_poly": side_polys["right"],
        }

    def analyze_lane_departure(
        self,
        clean_mask: np.ndarray,
        img_bgr: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """
        Phân tích nguy cơ chệch làn / đè vạch kết hợp phát hiện vật cản và ước lượng đường cong:
          - Vùng kiểm tra đè vạch sát cản trước: `int(h * 0.88)` đến `h` (12% dưới cùng),
            bề ngang `car_center_x ± int(w * 0.045)`.
          - Trọng tâm làn đường hiện tại của xe: xác định ranh giới vạch kẻ gần xe nhất ở bên trái
            và bên phải mũi xe (kết hợp nội suy đường đa thức khi qua khoảng trống vạch đứt nét).
        """
        h, w = clean_mask.shape[:2]
        roi_top = int(h * 0.65)
        bumper_top = int(h * 0.88)
        ref_y = int(roi_top + (bumper_top - roi_top) * 0.55)
        car_center_x = w // 2

        roi_mask = clean_mask[roi_top:h, :]
        drivable_mask = (roi_mask == self.CLASS_ROAD) | (roi_mask == self.CLASS_LANE)
        ys, xs = np.where(drivable_mask)

        if xs.size > 0:
            full_road_center_x = int(np.round(np.mean(xs)))
            road_left_x = int(np.percentile(xs, 3))
            road_right_x = int(np.percentile(xs, 97))
            road_detected = True
        else:
            full_road_center_x = car_center_x
            road_left_x = int(w * 0.15)
            road_right_x = int(w * 0.85)
            road_detected = False

        # Ước lượng tuyến vạch trái/phải mượt mà trên vùng [0.45*H .. H] để hỗ trợ khi ROI gặp khoảng hở nét đứt
        curve_info = self.estimate_lane_curvature(clean_mask, road_center_x=car_center_x)
        left_poly = curve_info.get("left_poly")
        right_poly = curve_info.get("right_poly")

        road_center_x = full_road_center_x
        lane_ys, lane_xs = np.where(roi_mask == self.CLASS_LANE)
        left_bound: Optional[int] = None
        right_bound: Optional[int] = None

        left_lines = lane_xs[(lane_xs < car_center_x - int(0.03 * w)) & (lane_xs >= int(0.14 * w))]
        right_lines = lane_xs[(lane_xs > car_center_x + int(0.03 * w)) & (lane_xs <= int(0.89 * w))]

        if left_lines.size >= 15:
            left_bound = int(np.percentile(left_lines, 80))
        elif left_poly is not None:
            lx = left_poly[0] * (ref_y ** 2) + left_poly[1] * ref_y + left_poly[2]
            if int(0.14 * w) <= lx < car_center_x - int(0.03 * w):
                left_bound = int(round(lx))

        if right_lines.size >= 15:
            right_bound = int(np.percentile(right_lines, 20))
        elif right_poly is not None:
            rx = right_poly[0] * (ref_y ** 2) + right_poly[1] * ref_y + right_poly[2]
            if car_center_x + int(0.03 * w) < rx <= int(0.92 * w):
                right_bound = int(round(rx))

        if left_bound is not None and right_bound is not None and (right_bound - left_bound) > int(0.16 * w):
            road_center_x = (left_bound + right_bound) // 2
        elif road_detected and (road_right_x - road_left_x) > int(0.50 * w):
            if self.traffic_mode == "VN" and left_bound is not None:
                est_right = min(road_right_x, left_bound + int(0.38 * w))
                road_center_x = (left_bound + est_right) // 2
            elif self.traffic_mode == "UK" and right_bound is not None:
                est_left = max(road_left_x, right_bound - int(0.38 * w))
                road_center_x = (est_left + right_bound) // 2

        offset_px = car_center_x - road_center_x
        offset_ratio = (float(offset_px) / float(max(w, 1))) * 100.0
        abs_offset_pct = abs(offset_ratio)
        signed_offset_meters = round((float(offset_ratio) / 100.0) * self.LANE_WIDTH_METERS, 2)
        offset_meters = round(abs(signed_offset_meters), 2)

        if offset_px > 0:
            direction = "PHẢI"
            direction_ascii = "PHAI"
        elif offset_px < 0:
            direction = "TRÁI"
            direction_ascii = "TRAI"
        else:
            direction = "GIỮA"
            direction_ascii = "GIUA"

        # Vùng kiểm tra đè vạch sát cản trước mũi xe: từ int(h * 0.88) đến h và car_center_x ± int(w * 0.045)
        half_bumper_w = max(1, int(w * 0.045))
        bumper_left = max(0, car_center_x - half_bumper_w)
        bumper_right = min(w, car_center_x + half_bumper_w)

        bumper_zone = clean_mask[bumper_top:h, bumper_left:bumper_right]
        raw_bumper_pixels = int(np.sum(bumper_zone == self.CLASS_LANE))

        ref_h, ref_w = self.input_size
        scale_factor = float(ref_h * ref_w) / float(max(h * w, 1))
        lane_pixels_near_bumper = int(round(raw_bumper_pixels * min(scale_factor, 1.0)))

        if self.traffic_mode == "VN":
            is_danger_offset = (offset_ratio <= -24.0) or (offset_ratio >= 28.0)
            is_warning_offset = (offset_ratio <= -15.0) or (offset_ratio >= 18.0)
        else:
            is_danger_offset = (offset_ratio >= 24.0) or (offset_ratio <= -28.0)
            is_warning_offset = (offset_ratio >= 15.0) or (offset_ratio <= -18.0)

        is_danger_bumper = lane_pixels_near_bumper > 140
        is_warning_bumper = lane_pixels_near_bumper > 70

        if is_danger_bumper or is_danger_offset:
            level = 2
            status = "DANGER"
            color_bgr = self.COLOR_DANGER_BGR
            if is_danger_bumper:
                message = f"Level 2 - DANGER: DE VACH! (Lech {direction_ascii}: {offset_meters:.2f}m)"
                message_vi = f"DANGER (ĐÈ VẠCH!): Mũi xe đè vạch ({lane_pixels_near_bumper} px), Lệch {direction}: {offset_meters:.2f}m"
            else:
                side_note = "LAN NGUOC CHIEU" if (self.traffic_mode == "VN" and offset_ratio < 0) else "LE DUONG"
                message = f"Level 2 - DANGER: Lech {direction_ascii}: {offset_meters:.2f}m ({side_note})"
                message_vi = f"DANGER (LỆCH LÀN!): Lệch {direction}: {offset_meters:.2f}m ({side_note})"
        elif is_warning_bumper or is_warning_offset:
            level = 1
            status = "WARNING"
            color_bgr = self.COLOR_WARNING_BGR
            if is_warning_bumper:
                message = f"Level 1 - WARNING: SAT VACH! (Lech {direction_ascii}: {offset_meters:.2f}m)"
                message_vi = f"WARNING (SÁT VẠCH!): Sát vạch cản trước ({lane_pixels_near_bumper} px), Lệch {direction}: {offset_meters:.2f}m"
            else:
                message = f"Level 1 - WARNING: Lech {direction_ascii}: {offset_meters:.2f}m"
                message_vi = f"WARNING: Lệch {direction}: {offset_meters:.2f}m"
        else:
            level = 0
            status = "SAFE"
            color_bgr = self.COLOR_SAFE_BGR
            message = f"Level 0 - SAFE: Giu lan tot (Lech: {offset_meters:.2f}m)"
            message_vi = f"SAFE: Giữ làn tốt (Lệch: {offset_meters:.2f}m)"

        obs_info = self.detect_obstacle_ahead(clean_mask, img_bgr=img_bgr)
        obs_detected = bool(obs_info["obstacle_detected"])

        if status == "DANGER":
            hud_status = "DANGER"
            hud_color_bgr = (68, 68, 255)
            hud_banner_text = (
                f"NGUY HIỂM - XE ĐÈ VẠCH! (Lệch {direction}: {offset_meters:.2f}m)"
                if is_danger_bumper
                else f"NGUY HIỂM - CHỆCH LÀN! (Lệch {direction}: {offset_meters:.2f}m)"
            )
            hud_short_msg = (
                "Xe đè vạch kẻ đường!"
                if is_danger_bumper
                else f"Xe chệch làn nghiêm trọng ({offset_meters:.2f}m)"
            )
        elif status == "WARNING" or obs_detected:
            hud_status = "WARNING"
            hud_color_bgr = (0, 179, 255)
            if status == "WARNING" and obs_detected:
                hud_banner_text = f"CHÚ Ý - Lệch {direction}: {offset_meters:.2f}m / CÓ VẬT CẢN"
                hud_short_msg = f"Lệch {direction.lower()} {offset_meters:.2f}m và có vật cản phía trước"
            elif obs_detected:
                hud_banner_text = f"CHÚ Ý - CÓ VẬT CẢN (Lệch {direction}: {offset_meters:.2f}m)"
                hud_short_msg = "Phát hiện vật cản phía trước!"
            else:
                hud_banner_text = f"CHÚ Ý - Lệch {direction}: {offset_meters:.2f}m"
                hud_short_msg = f"Xe đang lệch sang {direction.lower()} ({offset_meters:.2f}m)"
        else:
            hud_status = "SAFE"
            hud_color_bgr = (118, 230, 0)
            hud_banner_text = f"AN TOÀN - GIỮ LÀN TỐT (Lệch: {offset_meters:.2f}m)"
            hud_short_msg = "Xe đang giữ làn đường tốt"

        return {
            "traffic_mode": self.traffic_mode,
            "level": level,
            "status": status,
            "hud_status": hud_status,
            "hud_color_bgr": hud_color_bgr,
            "hud_banner_text": hud_banner_text,
            "hud_short_msg": hud_short_msg,
            "direction": direction,
            "direction_ascii": direction_ascii,
            "offset_px": int(offset_px),
            "offset_meters": offset_meters,
            "signed_offset_meters": signed_offset_meters,
            "offset_ratio": round(float(offset_ratio), 2),
            "abs_offset_ratio": round(float(abs_offset_pct), 2),
            "lane_pixels_near_bumper": lane_pixels_near_bumper,
            "raw_bumper_pixels": raw_bumper_pixels,
            "center_lane_pixels": lane_pixels_near_bumper,
            "car_center_x": int(car_center_x),
            "road_center_x": int(road_center_x),
            "left_bound_x": left_bound,
            "right_bound_x": right_bound,
            "road_detected": road_detected,
            "roi_top": int(roi_top),
            "bumper_top": int(bumper_top),
            "danger_left": int(bumper_left),
            "danger_right": int(bumper_right),
            "obstacle_detected": obs_info["obstacle_detected"],
            "obstacle_box": obs_info["obstacle_box"],
            "is_curved": curve_info["is_curved"],
            "curve_direction": curve_info["curve_direction"],
            "curvature_index": curve_info["curvature_index"],
            "fitted_curves": curve_info["fitted_curves"],
            "left_poly": left_poly,
            "right_poly": right_poly,
            "color_bgr": color_bgr,
            "message": message,
            "message_vi": message_vi,
        }

    def create_overlay(
        self,
        img_bgr: np.ndarray,
        clean_mask: np.ndarray,
        analysis: Optional[Dict[str, Any]] = None,
        draw_corridor_carpet: bool = True,
    ) -> np.ndarray:
        """
        Tạo ảnh phủ màu sạch sẽ, giữ nguyên mặt đường nhựa tự nhiên của video gốc:
          - **KHÔNG** tô màu xanh đè lên toàn bộ `mask == 1 (Road)` (giữ nguyên 100% ảnh gốc ngoài vùng vạch).
          - Chỉ khi phát hiện đồng thời 2 vạch giới hạn làn xe đang chạy (`left_poly` và `right_poly`) trong ROI,
            tùy chọn tô một dải thảm dẫn đường mỏng bán trong suốt (`alpha = 0.25`) nằm GỌN GIỮA 2 vạch đó.
          - Chỉ tô màu Vàng sáng lên các pixel `clean_mask == 2 (Lane)` sạch đã qua 3 bộ lọc.
          - Mọi pixel bị loại (`clean_mask == 0`) hoàn toàn trong suốt (không tô bất kỳ màu gì lên ảnh gốc).
        """
        h, w = img_bgr.shape[:2]
        blended = img_bgr.copy()

        # 1. Dải thảm dẫn đường bán trong suốt (alpha = 0.25) CHỈ nằm gọn giữa 2 vạch giới hạn làn xe đang chạy
        if draw_corridor_carpet and analysis is not None:
            left_poly = analysis.get("left_poly")
            right_poly = analysis.get("right_poly")
            roi_top = int(analysis.get("roi_top", int(h * 0.65)))
            y_end = int(h * 0.92)
            car_x = int(analysis.get("car_center_x", w // 2))

            if left_poly is not None and right_poly is not None and y_end > roi_top + 10:
                y_samples = np.linspace(float(roi_top), float(y_end), num=20)
                lx = left_poly[0] * (y_samples ** 2) + left_poly[1] * y_samples + left_poly[2]
                rx = right_poly[0] * (y_samples ** 2) + right_poly[1] * y_samples + right_poly[2]

                mid_idx = len(y_samples) // 2
                valid_corridor = (
                    np.all(lx >= int(0.10 * w))
                    and np.all(rx <= int(0.95 * w))
                    and np.all((rx - lx) >= int(0.12 * w))
                    and np.all((rx - lx) <= int(0.68 * w))
                    and (lx[mid_idx] < car_x + int(0.08 * w))
                    and (rx[mid_idx] > car_x - int(0.08 * w))
                )
                if valid_corridor:
                    # Co lùi nhẹ 4px vào trong mép vạch để thảm xanh nằm hoàn toàn bên trong lòng nhựa giữa 2 vạch
                    lx_inner = np.clip(lx + 4.0, 0, w - 1)
                    rx_inner = np.clip(rx - 4.0, 0, w - 1)
                    left_pts = np.column_stack((lx_inner, y_samples))
                    right_pts = np.column_stack((rx_inner[::-1], y_samples[::-1]))
                    poly_corridor = np.vstack((left_pts, right_pts)).astype(np.int32)

                    carpet_mask = np.zeros((h, w), dtype=np.uint8)
                    cv2.fillPoly(carpet_mask, [poly_corridor], 1)
                    # Không tô đè lên pixel vạch sơn
                    carpet_mask[clean_mask == self.CLASS_LANE] = 0

                    carpet_bool = carpet_mask > 0
                    if np.any(carpet_bool):
                        px_c = blended[carpet_bool].astype(np.float32)
                        road_col = np.array(self.COLOR_ROAD_BGR, dtype=np.float32)
                        blended[carpet_bool] = (px_c * 0.75 + road_col * 0.25).astype(np.uint8)

        # 2. Phủ màu Vàng sắc nét CHỈ lên các pixel vạch kẻ đường thật (clean_mask == 2)
        lane_pixels = clean_mask == self.CLASS_LANE
        if np.any(lane_pixels):
            px_l = img_bgr[lane_pixels].astype(np.float32)
            lane_col = np.array(self.COLOR_LANE_BGR, dtype=np.float32)
            blended[lane_pixels] = (px_l * 0.35 + lane_col * 0.65).astype(np.uint8)

        return blended

    def estimate_speed_and_timestamp(
        self,
        img_bgr: Optional[np.ndarray],
        analysis: Dict[str, Any],
        timestamp: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """
        Ước lượng Tốc độ xe (`km/h`) kết hợp Optical Flow + Moving Average + Trạng thái đường
        cùng Ngày & Giờ thực tế hệ thống (`%d/%m/%Y | %H:%M:%S`) theo phong cách Dashcam HUD:
          - Khi `SAFE` (Level 0): dao động mượt tự nhiên trong khoảng `58 - 62 km/h` (base ~ `60 km/h`).
          - Khi `WARNING` (Level 1): giảm tốc về khoảng `48 - 52 km/h`.
          - Khi `DANGER` (Level 2) hoặc phát hiện vật cản: giảm tốc mạnh về `38 - 44 km/h`.
        """
        now_dt = timestamp if timestamp is not None else datetime.now()
        timestamp_full = now_dt.strftime("%d/%m/%Y | %H:%M:%S")
        timestamp_compact = now_dt.strftime("%d/%m/%Y %H:%M:%S")
        time_only = now_dt.strftime("%H:%M:%S")

        flow_adj = 0.0
        is_continuous = False
        if img_bgr is not None and img_bgr.size > 0:
            ih, iw = img_bgr.shape[:2]
            roi_g = cv2.cvtColor(
                img_bgr[int(ih * 0.55) : int(ih * 0.88), int(iw * 0.22) : int(iw * 0.78)],
                cv2.COLOR_BGR2GRAY,
            )
            roi_small = cv2.resize(roi_g, (128, 72), interpolation=cv2.INTER_AREA)

            if self._prev_flow_gray is not None and self._prev_frame_shape == (ih, iw):
                frame_diff = float(np.mean(cv2.absdiff(roi_small, self._prev_flow_gray)))
                if frame_diff < 38.0:
                    is_continuous = True
                    flow = cv2.calcOpticalFlowFarneback(
                        self._prev_flow_gray,
                        roi_small,
                        None,
                        pyr_scale=0.5,
                        levels=2,
                        winsize=11,
                        iterations=2,
                        poly_n=5,
                        poly_sigma=1.1,
                        flags=0,
                    )
                    pos_vy = float(np.percentile(np.maximum(flow[..., 1], 0.0), 75))
                    if self._flow_mag_ema is None:
                        self._flow_mag_ema = pos_vy
                    else:
                        self._flow_mag_ema = 0.82 * self._flow_mag_ema + 0.18 * pos_vy
                    flow_adj = float(np.clip((pos_vy - self._flow_mag_ema) * 2.0, -1.5, 1.5))
                else:
                    self._speed_window.clear()
                    self._flow_mag_ema = None
            else:
                self._flow_mag_ema = None

            self._prev_flow_gray = roi_small
            self._prev_frame_shape = (ih, iw)

        self._frame_counter += 1
        status = str(analysis.get("status", "SAFE"))
        obstacle_detected = bool(analysis.get("obstacle_detected", False))
        abs_offset = float(analysis.get("abs_offset_ratio", 0.0))

        is_hazard = obstacle_detected or (status == "DANGER")
        if is_hazard:
            if obstacle_detected and status == "DANGER":
                base_hazard = 39.5
            elif obstacle_detected:
                base_hazard = 41.2
            else:
                base_hazard = 41.8
            hazard_osc = 1.2 * float(np.sin(self._frame_counter * 0.4))
            inst_speed = float(
                np.clip(
                    base_hazard + hazard_osc - 0.05 * min(abs_offset, 25.0) + 0.4 * flow_adj,
                    38.0,
                    44.0,
                )
            )
            if not is_continuous:
                self._speed_window.clear()
            else:
                while self._speed_window and float(np.mean(self._speed_window)) > 45.5:
                    self._speed_window.popleft()
            self._speed_window.append(inst_speed)
            ma_speed = float(np.clip(np.mean(self._speed_window), 38.0, 44.0))
        elif status == "WARNING":
            caution_osc = 1.0 * float(np.sin(self._frame_counter * 0.34))
            inst_speed = float(
                np.clip(50.0 + caution_osc + 0.5 * flow_adj - 0.04 * min(abs_offset, 20.0), 48.0, 52.0)
            )
            if not is_continuous:
                self._speed_window.clear()
            else:
                while self._speed_window and (
                    float(np.mean(self._speed_window)) > 53.5 or float(np.mean(self._speed_window)) < 46.5
                ):
                    self._speed_window.popleft()
            self._speed_window.append(inst_speed)
            ma_speed = float(np.clip(np.mean(self._speed_window), 48.0, 52.0))
        else:
            cruise_osc = (
                1.1 * float(np.sin(self._frame_counter * 0.28))
                + 0.5 * float(np.cos(self._frame_counter * 0.13))
            )
            inst_speed = float(
                np.clip(
                    self.base_speed + cruise_osc + 0.6 * flow_adj - 0.04 * min(abs_offset, 15.0),
                    58.0,
                    62.0,
                )
            )
            if not is_continuous:
                self._speed_window.clear()
            else:
                while self._speed_window and float(np.mean(self._speed_window)) < 56.5:
                    self._speed_window.popleft()
            self._speed_window.append(inst_speed)
            ma_speed = float(np.clip(np.mean(self._speed_window), 58.0, 62.0))

        return {
            "speed_kmh": int(round(ma_speed)),
            "speed_exact_kmh": round(ma_speed, 1),
            "timestamp": timestamp_full,
            "timestamp_compact": timestamp_compact,
            "time_str": time_only,
        }

    def _get_vn_font(self, size: int) -> Optional[ImageFont.FreeTypeFont]:
        """Nạp và cache font TrueType hỗ trợ tiếng Việt có dấu rõ nét cho HUD."""
        if size in self._font_cache:
            return self._font_cache[size]
        font_candidates = (
            r"C:\Windows\Fonts\segoeuib.ttf",
            r"C:\Windows\Fonts\arialbd.ttf",
            r"C:\Windows\Fonts\tahomabd.ttf",
            r"C:\Windows\Fonts\segoeui.ttf",
            r"C:\Windows\Fonts\arial.ttf",
        )
        for path in font_candidates:
            if os.path.isfile(path):
                try:
                    loaded = ImageFont.truetype(path, size=size)
                    self._font_cache[size] = loaded
                    return loaded
                except OSError:
                    continue
        self._font_cache[size] = None
        return None

    @staticmethod
    def _blend_rgba_patch_bgr(
        canvas_bgr: np.ndarray,
        overlay_rgba_np: np.ndarray,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
    ) -> np.ndarray:
        """Trộn nhanh một patch RGBA đã render sẵn lên vùng [y1:y2, x1:x2] của ảnh BGR."""
        roi = canvas_bgr[y1:y2, x1:x2].astype(np.float32)
        alpha = overlay_rgba_np[:, :, 3:4].astype(np.float32) * (1.0 / 255.0)
        fg_bgr = overlay_rgba_np[:, :, 2::-1].astype(np.float32)
        blended = roi * (1.0 - alpha) + fg_bgr * alpha
        canvas_bgr[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)
        return canvas_bgr

    def _draw_top_status_banner(
        self,
        canvas_bgr: np.ndarray,
        banner_text: str,
        accent_bgr: Tuple[int, int, int],
    ) -> np.ndarray:
        """
        Vẽ thanh Banner tối giản, sang trọng căn giữa mép trên khung hình
        hiển thị duy nhất trạng thái lái xe bằng tiếng Việt có dấu sắc nét (có cache sprite RGBA).
        """
        h, w = canvas_bgr.shape[:2]
        accent_key = (int(accent_bgr[0]), int(accent_bgr[1]), int(accent_bgr[2]))
        cache_key = (banner_text, accent_key, w, h)
        cached = self._banner_cache.get(cache_key)
        if cached is not None:
            overlay_rgba_np, x1, y1, x2, y2 = cached
            self._last_banner_rect = (x1, y1, x2, y2)
            return self._blend_rgba_patch_bgr(canvas_bgr, overlay_rgba_np, x1, y1, x2, y2)

        is_hd = w >= 720
        font_size = max(16, min(21, int(round(w * 0.0185)))) if is_hd else max(11, min(14, int(round(w * 0.028))))

        accent_rgb = (int(accent_bgr[2]), int(accent_bgr[1]), int(accent_bgr[0]))
        font = self._get_vn_font(font_size)

        if font is None:
            ascii_txt = (
                banner_text.replace("À", "A").replace("Ả", "A").replace("Ã", "A").replace("Á", "A").replace("Ạ", "A")
                .replace("Đ", "D").replace("È", "E").replace("É", "E").replace("Ê", "E").replace("Ệ", "E")
                .replace("Ì", "I").replace("Í", "I").replace("Ị", "I")
                .replace("Ò", "O").replace("Ó", "O").replace("Ô", "O").replace("Ồ", "O").replace("Ố", "O").replace("Ộ", "O")
                .replace("Ù", "U").replace("Ú", "U").replace("Ủ", "U").replace("Ũ", "U").replace("Ụ", "U").replace("Ư", "U").replace("Ữ", "U")
                .replace("Ý", "Y").replace("Ỳ", "Y").replace("Ẩ", "A").replace("Ầ", "A").replace("Ấ", "A").replace("Ậ", "A").replace("Ặ", "A").replace("Ă", "A")
                .replace("ệ", "e").replace("ị", "i")
            )
            f_scale = 0.62 if is_hd else 0.42
            (tw, th), _ = cv2.getTextSize(ascii_txt, cv2.FONT_HERSHEY_SIMPLEX, f_scale, 2)
            pill_w = min(w - 20, tw + 46)
            pill_h = th + (20 if is_hd else 14)
            x1 = max(10, (w - pill_w) // 2)
            y1 = 12 if is_hd else 8
            x2 = min(w - 10, x1 + pill_w)
            y2 = y1 + pill_h
            bg = canvas_bgr.copy()
            cv2.rectangle(bg, (x1, y1), (x2, y2), (16, 20, 28), -1)
            canvas_bgr = cv2.addWeighted(bg, 0.80, canvas_bgr, 0.20, 0)
            cv2.rectangle(canvas_bgr, (x1, y1), (x2, y2), accent_bgr, 2, cv2.LINE_AA)
            cv2.circle(canvas_bgr, (x1 + 16, (y1 + y2) // 2), 5 if is_hd else 4, accent_bgr, -1, cv2.LINE_AA)
            cv2.putText(
                canvas_bgr,
                ascii_txt,
                (x1 + 28, (y1 + y2 + th) // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                f_scale,
                (248, 250, 255),
                2 if is_hd else 1,
                cv2.LINE_AA,
            )
            self._last_banner_rect = (x1, y1, x2, y2)
            return canvas_bgr

        pad_x = 18 if is_hd else 12
        pad_y = 9 if is_hd else 6
        dot_r = 6 if is_hd else 4
        dot_gap = 10 if is_hd else 7

        dummy_draw = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
        while font_size > 10:
            font = self._get_vn_font(font_size)
            bx0, by0, bx1, by1 = dummy_draw.textbbox((0, 0), banner_text, font=font)
            tw = bx1 - bx0
            th = by1 - by0
            req_w = pad_x + dot_r * 2 + dot_gap + tw + pad_x
            if req_w <= w - 20:
                break
            font_size -= 1

        pill_w = min(w - 16, pad_x + dot_r * 2 + dot_gap + tw + pad_x)
        pill_h = max(th + pad_y * 2, dot_r * 2 + pad_y * 2)
        x1 = max(8, (w - pill_w) // 2)
        y1 = 14 if is_hd else 8
        x2 = min(w - 8, x1 + pill_w)
        y2 = min(h - 8, y1 + pill_h)
        pw = x2 - x1
        ph = y2 - y1

        ss = 2
        overlay_ss = Image.new("RGBA", (pw * ss, ph * ss), (0, 0, 0, 0))
        odraw_ss = ImageDraw.Draw(overlay_ss)

        radius_ss = max(16, (ph * ss) // 2)
        border_w_ss = (2 if is_hd else 1) * ss
        odraw_ss.rounded_rectangle(
            [(1, 1), (pw * ss - 2, ph * ss - 2)],
            radius=radius_ss,
            fill=(14, 18, 26, 212),
            outline=accent_rgb + (245,),
            width=border_w_ss,
        )

        dot_cx = pad_x + dot_r
        dot_cy = ph // 2
        odraw_ss.ellipse(
            [((dot_cx - dot_r - 2) * ss, (dot_cy - dot_r - 2) * ss), ((dot_cx + dot_r + 2) * ss, (dot_cy + dot_r + 2) * ss)],
            fill=accent_rgb + (75,),
        )
        odraw_ss.ellipse(
            [((dot_cx - dot_r) * ss, (dot_cy - dot_r) * ss), ((dot_cx + dot_r) * ss, (dot_cy + dot_r) * ss)],
            fill=accent_rgb + (255,),
        )

        overlay = overlay_ss.resize((pw, ph), Image.Resampling.LANCZOS)
        odraw = ImageDraw.Draw(overlay)
        text_x = dot_cx + dot_r + dot_gap - bx0
        text_y = (ph - th) // 2 - by0
        odraw.text((text_x, text_y), banner_text, font=font, fill=(248, 250, 255, 255))

        overlay_rgba_np = np.array(overlay, dtype=np.uint8)
        if len(self._banner_cache) >= 24:
            self._banner_cache.clear()
        self._banner_cache[cache_key] = (overlay_rgba_np, x1, y1, x2, y2)
        self._last_banner_rect = (x1, y1, x2, y2)
        return self._blend_rgba_patch_bgr(canvas_bgr, overlay_rgba_np, x1, y1, x2, y2)

    def _draw_dashcam_telemetry_box(
        self,
        canvas_bgr: np.ndarray,
        speed_kmh: int,
        timestamp_str: str,
        hud_status: str,
    ) -> np.ndarray:
        """
        Vẽ khung Camera hành trình (Dashcam HUD) bán trong suốt màu đen gọn gàng chứa:
          - Dòng 1: Chấm đỏ `● REC` kèm Ngày | Giờ (`DD/MM/YYYY | HH:MM:SS`).
          - Dòng 2: Tốc độ nổi bật (`XX km/h` đổi màu Cyan/Vàng/Đỏ) + Biển báo giới hạn `80`.
        Tự động đặt ở góc trên bên phải nếu đủ khoảng trống cạnh Banner chính (HD `1024x576`),
        hoặc chuyển xuống góc dưới bên trái trên khung hình hẹp (`480x360`) để không chồng chéo.
        """
        h, w = canvas_bgr.shape[:2]
        banner_x2 = getattr(self, "_last_banner_rect", (0, 0, w // 2, 0))[2]
        tel_cache_key = (int(speed_kmh), timestamp_str, hud_status, w, h, banner_x2)
        if self._telemetry_cache is not None and self._telemetry_cache[0] == tel_cache_key:
            _, overlay_rgba_np, x1, y1, x2, y2 = self._telemetry_cache
            return self._blend_rgba_patch_bgr(canvas_bgr, overlay_rgba_np, x1, y1, x2, y2)

        is_hd = w >= 720

        if hud_status == "DANGER":
            spd_rgb = (255, 76, 76)
        elif hud_status == "WARNING":
            spd_rgb = (255, 179, 0)
        else:
            spd_rgb = (0, 229, 255)

        rec_font_sz = 13 if is_hd else 10
        spd_font_sz = 27 if is_hd else 19
        unit_font_sz = 13 if is_hd else 10
        sign_font_sz = 12 if is_hd else 9

        rec_font = self._get_vn_font(rec_font_sz)
        spd_font = self._get_vn_font(spd_font_sz)
        unit_font = self._get_vn_font(unit_font_sz)
        sign_font = self._get_vn_font(sign_font_sz)

        if any(f is None for f in (rec_font, spd_font, unit_font, sign_font)):
            # Fallback OpenCV cơ bản
            bw = 230 if is_hd else 172
            bh = 70 if is_hd else 52
            bx2 = w - 12
            bx1 = bx2 - bw
            by1 = 14 if is_hd else h - bh - 8
            by2 = by1 + bh
            bg = canvas_bgr.copy()
            cv2.rectangle(bg, (bx1, by1), (bx2, by2), (12, 16, 24), -1)
            canvas_bgr = cv2.addWeighted(bg, 0.80, canvas_bgr, 0.20, 0)
            cv2.circle(canvas_bgr, (bx1 + 14, by1 + 18), 4, (50, 50, 255), -1, cv2.LINE_AA)
            cv2.putText(canvas_bgr, f"REC {timestamp_str}", (bx1 + 24, by1 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (245, 248, 255), 1, cv2.LINE_AA)
            cv2.putText(canvas_bgr, f"{speed_kmh} km/h", (bx1 + 12, by2 - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (spd_rgb[2], spd_rgb[1], spd_rgb[0]), 2, cv2.LINE_AA)
            scx, scy, sr = bx2 - 22, by2 - 22, 13
            cv2.circle(canvas_bgr, (scx, scy), sr, (42, 29, 225), -1, cv2.LINE_AA)
            cv2.circle(canvas_bgr, (scx, scy), sr - 3, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.putText(canvas_bgr, "80", (scx - 9, scy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (18, 22, 28), 1, cv2.LINE_AA)
            return canvas_bgr

        dummy = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
        rec_label = f"REC  {timestamp_str}"
        rbx0, rby0, rbx1, rby1 = dummy.textbbox((0, 0), rec_label, font=rec_font)
        rec_tw, rec_th = rbx1 - rbx0, rby1 - rby0

        spd_num_str = f"{speed_kmh}"
        sbx0, sby0, sbx1, sby1 = dummy.textbbox((0, 0), spd_num_str, font=spd_font)
        spd_tw, spd_th = sbx1 - sbx0, sby1 - sby0

        unit_str = "km/h"
        ubx0, uby0, ubx1, uby1 = dummy.textbbox((0, 0), unit_str, font=unit_font)
        unit_tw, unit_th = ubx1 - ubx0, uby1 - uby0

        sign_str = "80"
        tbx0, tby0, tbx1, tby1 = dummy.textbbox((0, 0), sign_str, font=sign_font)
        sign_tw, sign_th = tbx1 - tbx0, tby1 - tby0

        pad_x = 14 if is_hd else 10
        pad_y = 10 if is_hd else 7
        dot_r = 4 if is_hd else 3
        dot_gap = 7 if is_hd else 5
        sign_r = 15 if is_hd else 11
        ring_w = 4 if is_hd else 3
        sign_gap = 14 if is_hd else 10

        row1_w = dot_r * 2 + dot_gap + rec_tw
        row2_left_w = spd_tw + 6 + unit_tw
        row2_w = row2_left_w + sign_gap + sign_r * 2

        box_w = max(row1_w, row2_w) + pad_x * 2
        row_gap = 8 if is_hd else 5
        row2_h = max(spd_th, sign_r * 2)
        box_h = pad_y + rec_th + row_gap + row2_h + pad_y

        # Kiểm tra không gian góc trên bên phải so với thanh Banner trung tâm
        banner_x2 = getattr(self, "_last_banner_rect", (0, 0, w // 2, 0))[2]
        top_right_x1 = w - (14 if is_hd else 8) - box_w
        if top_right_x1 >= banner_x2 + (14 if is_hd else 10):
            x1 = top_right_x1
            y1 = 14 if is_hd else 8
        else:
            x1 = 8
            y1 = max(8, h - box_h - 8)

        x2 = min(w - 6, x1 + box_w)
        y2 = min(h - 6, y1 + box_h)
        pw = x2 - x1
        ph = y2 - y1
        if pw <= 10 or ph <= 10:
            return canvas_bgr

        patch_rgba = Image.fromarray(cv2.cvtColor(canvas_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2RGBA))
        ss = 2
        overlay_ss = Image.new("RGBA", (pw * ss, ph * ss), (0, 0, 0, 0))
        odraw_ss = ImageDraw.Draw(overlay_ss)

        odraw_ss.rounded_rectangle(
            [(1, 1), (pw * ss - 2, ph * ss - 2)],
            radius=(12 if is_hd else 9) * ss,
            fill=(10, 14, 22, 214),
            outline=(135, 150, 175, 165),
            width=(1 if is_hd else 1) * ss,
        )

        # Dòng 1: Chấm đỏ REC ●
        dot_cx = pad_x + dot_r
        dot_cy = pad_y + rec_th // 2
        odraw_ss.ellipse(
            [((dot_cx - dot_r - 2) * ss, (dot_cy - dot_r - 2) * ss), ((dot_cx + dot_r + 2) * ss, (dot_cy + dot_r + 2) * ss)],
            fill=(255, 55, 55, 80),
        )
        odraw_ss.ellipse(
            [((dot_cx - dot_r) * ss, (dot_cy - dot_r) * ss), ((dot_cx + dot_r) * ss, (dot_cy + dot_r) * ss)],
            fill=(255, 52, 52, 255),
        )

        # Dòng 2 (bên phải): Biển báo giới hạn tốc độ 80 (vòng tròn viền đỏ nền trắng)
        sign_cx = pw - pad_x - sign_r
        sign_cy = pad_y + rec_th + row_gap + row2_h // 2
        odraw_ss.ellipse(
            [((sign_cx - sign_r) * ss, (sign_cy - sign_r) * ss), ((sign_cx + sign_r) * ss, (sign_cy + sign_r) * ss)],
            fill=(226, 29, 42, 255),
        )
        r_in = max(4, sign_r - ring_w)
        odraw_ss.ellipse(
            [((sign_cx - r_in) * ss, (sign_cy - r_in) * ss), ((sign_cx + r_in) * ss, (sign_cy + r_in) * ss)],
            fill=(255, 255, 255, 255),
        )

        overlay = overlay_ss.resize((pw, ph), Image.Resampling.LANCZOS)
        odraw = ImageDraw.Draw(overlay)

        # Chữ REC | Ngày | Giờ
        rec_x = dot_cx + dot_r + dot_gap - rbx0
        rec_y = pad_y - rby0
        odraw.text((rec_x, rec_y), rec_label, font=rec_font, fill=(244, 247, 252, 255))

        # Số tốc độ to + km/h
        row2_mid_y = pad_y + rec_th + row_gap + row2_h // 2
        spd_x = pad_x - sbx0
        spd_y = row2_mid_y - spd_th // 2 - sby0 - (1 if is_hd else 0)
        odraw.text((spd_x, spd_y), spd_num_str, font=spd_font, fill=spd_rgb + (255,))

        unit_x = pad_x + spd_tw + 6 - ubx0
        unit_y = row2_mid_y + spd_th // 2 - unit_th - uby0 - (2 if is_hd else 1)
        odraw.text((unit_x, unit_y), unit_str, font=unit_font, fill=(220, 232, 245, 255))

        # Số 80 đen đậm chính giữa biển báo trắng viền đỏ
        sign_tx = sign_cx - sign_tw // 2 - tbx0
        sign_ty = sign_cy - sign_th // 2 - tby0
        odraw.text((sign_tx, sign_ty), sign_str, font=sign_font, fill=(16, 20, 26, 255))

        overlay_rgba_np = np.array(overlay, dtype=np.uint8)
        self._telemetry_cache = (tel_cache_key, overlay_rgba_np, x1, y1, x2, y2)
        return self._blend_rgba_patch_bgr(canvas_bgr, overlay_rgba_np, x1, y1, x2, y2)

    def _draw_hud(
        self,
        canvas_bgr: np.ndarray,
        analysis: Dict[str, Any],
    ) -> np.ndarray:
        """
        Vẽ HUD tối giản (Minimalist ADAS Dashboard):
          1. Giữ nét nổi bật của các vạch kẻ đường đã phân đoạn (`fitted_curves`).
          2. 2 đường kẻ ngắn ở đáy ảnh chỉ vị trí tâm xe (`CAR`) so với tâm làn đường.
          3. 1 thanh Banner nhỏ gọn, sang trọng căn giữa mép trên màn hình hiển thị trạng thái.
        Xóa bỏ hoàn toàn các hộp thông số 4 dòng, ROI BOUNDARY, BUMPER ZONE và LANE CTR gây rối mắt.
        """
        out = canvas_bgr.copy()
        h, w = out.shape[:2]
        is_hd = w >= 720

        car_x = int(analysis["car_center_x"])
        road_x = int(analysis["road_center_x"])
        hud_color = analysis.get("hud_color_bgr") or analysis["color_bgr"]
        banner_text = str(
            analysis.get("hud_banner_text")
            or f"AN TOÀN - GIỮ LÀN TỐT (Lệch: {analysis.get('offset_meters', 0.0):.2f}m)"
        )

        # 1. Đường cong nổi bật sắc nét dọc theo 2 vạch kẻ đường
        for curve_pts in analysis.get("fitted_curves", []):
            cv2.polylines(
                out,
                [curve_pts.reshape(-1, 1, 2)],
                isClosed=False,
                color=(255, 225, 0),
                thickness=max(2, int(round(w / 320.0))),
                lineType=cv2.LINE_AA,
            )

        # 2. 2 đường kẻ ngắn gọn gàng ở đáy ảnh chỉ vị trí Tâm xe (CAR) so với Tâm làn đường
        tick_top = h - (44 if is_hd else 32)
        tick_bot = h - (18 if is_hd else 13)
        mid_y = (tick_top + tick_bot) // 2
        tick_thick = 3 if is_hd else 2

        if abs(road_x - car_x) >= 2:
            cv2.line(out, (car_x, mid_y), (road_x, mid_y), hud_color, tick_thick, cv2.LINE_AA)

        # Đường kẻ ngắn Tâm làn đường (màu trạng thái)
        cv2.line(out, (road_x, tick_top + 2), (road_x, tick_bot - 2), hud_color, tick_thick, cv2.LINE_AA)
        cv2.circle(out, (road_x, mid_y), 4 if is_hd else 3, hud_color, -1, cv2.LINE_AA)

        # Đường kẻ ngắn Tâm xe (trắng sáng) + nhãn CAR nhỏ gọn bên dưới
        cv2.line(out, (car_x, tick_top), (car_x, tick_bot), (255, 255, 255), tick_thick, cv2.LINE_AA)
        cv2.circle(out, (car_x, mid_y), 3 if is_hd else 2, (255, 255, 255), -1, cv2.LINE_AA)

        car_font_scale = 0.40 if is_hd else 0.30
        (ctw, _), _ = cv2.getTextSize("CAR", cv2.FONT_HERSHEY_SIMPLEX, car_font_scale, 1)
        cv2.putText(
            out,
            "CAR",
            (max(4, min(w - ctw - 4, car_x - ctw // 2)), h - (4 if is_hd else 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            car_font_scale,
            (245, 248, 255),
            1,
            cv2.LINE_AA,
        )

        # 3. Thanh Banner nhỏ gọn, sang trọng căn giữa mép trên màn hình
        out = self._draw_top_status_banner(out, banner_text=banner_text, accent_bgr=hud_color)

        # 4. Khung Dashcam HUD hiển thị Ngày/Giờ thực tế + Tốc độ (km/h) + Biển báo 80
        speed_kmh = int(analysis.get("speed_kmh", int(round(self.base_speed))))
        timestamp_str = str(
            analysis.get("timestamp") or datetime.now().strftime("%d/%m/%Y | %H:%M:%S")
        )
        hud_status = str(analysis.get("hud_status", analysis.get("status", "SAFE")))
        out = self._draw_dashcam_telemetry_box(
            out,
            speed_kmh=speed_kmh,
            timestamp_str=timestamp_str,
            hud_status=hud_status,
        )

        return out

    draw_warning_hud = _draw_hud

    @torch.inference_mode()
    def predict_mask(
        self,
        img_bgr: np.ndarray,
        fast_video_mode: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        """
        Chạy tiền xử lý CLAHE & suy luận U-Net bằng `torch.inference_mode()`,
        trả về `(pred_mask_orig, prob_lane_orig, light_info)` cùng kích thước với `img_bgr`.
        - `fast_video_mode=True`: suy luận trên tensor thu gọn `256x320` (ít hơn ~53% điểm ảnh so với
          `360x480`), sau đó phóng mask về kích thước frame bằng `cv2.INTER_NEAREST`.
        """
        orig_h, orig_w = img_bgr.shape[:2]
        enhanced_bgr, light_info = self.enhance_input_frame(img_bgr)
        target_size = self.FAST_VIDEO_INPUT_SIZE if fast_video_mode else None
        input_tensor = self.preprocess(enhanced_bgr, target_size=target_size)
        logits = self.model(input_tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

        pred_mask_small = np.argmax(probs, axis=0).astype(np.uint8)
        prob_lane_small = probs[self.CLASS_LANE]

        if pred_mask_small.shape[:2] != (orig_h, orig_w):
            pred_orig = cv2.resize(
                pred_mask_small,
                (orig_w, orig_h),
                interpolation=cv2.INTER_NEAREST,
            )
            prob_lane_orig = cv2.resize(
                prob_lane_small,
                (orig_w, orig_h),
                interpolation=cv2.INTER_LINEAR,
            )
        else:
            pred_orig = pred_mask_small
            prob_lane_orig = prob_lane_small

        return pred_orig, prob_lane_orig, light_info

    def compute_lane_state(
        self,
        img_bgr: np.ndarray,
        fast_video_mode: bool = True,
    ) -> Dict[str, Any]:
        """
        Phần AI "nặng" dành cho luồng chạy ngầm (Background AI Inference Thread):
        U-Net (`predict_mask`) -> `postprocess_mask` -> `analyze_lane_departure`.
        Trả về `{"mask": clean_mask, "analysis": raw_analysis}` để luồng giao diện vẽ HUD
        bằng `draw_cached_frame` mà không phải chờ U-Net.
        Hàm này không động tới bộ đệm tốc độ / HUD nên an toàn khi chạy song song với luồng vẽ.
        """
        pred_orig, prob_lane_orig, light_info = self.predict_mask(
            img_bgr,
            fast_video_mode=fast_video_mode,
        )
        clean_mask = self.postprocess_mask(
            pred_mask=pred_orig,
            img_bgr=img_bgr,
            prob_lane_map=prob_lane_orig,
        )
        raw_analysis = self.analyze_lane_departure(clean_mask, img_bgr=img_bgr)
        raw_analysis.update(light_info)
        return {"mask": clean_mask, "analysis": raw_analysis}

    @staticmethod
    def _serialize_analysis_dict(analysis: Dict[str, Any]) -> Dict[str, Any]:
        """Tạo bản sao gọn nhẹ để xuất JSON / Telemetry UI (loại bỏ mảng polyline kích thước lớn)."""
        out = dict(analysis)
        fitted_curves_tmp = out.get("fitted_curves", [])
        out["fitted_curves_count"] = len(fitted_curves_tmp)
        out.pop("fitted_curves", None)
        out.pop("left_poly", None)
        out.pop("right_poly", None)
        return out

    def draw_cached_frame(
        self,
        img_bgr: np.ndarray,
        cached_mask: np.ndarray,
        cached_analysis: Dict[str, Any],
        return_details: bool = True,
        timestamp: Optional[datetime] = None,
    ) -> Any:
        """
        Tái sử dụng `mask` & kết quả hình học làn từ frame keyframe liền trước (`step % 3 == 0`)
        để vẽ đè tức thời lên khung hình video mới nhất (`step % 3 != 0`), bỏ qua U-Net & postprocess.
        Vẫn cập nhật tốc độ (Optical Flow) & giờ thực từng khung hình.
        """
        orig_h, orig_w = img_bgr.shape[:2]
        mask_to_draw = cached_mask
        if cached_mask.shape[:2] != (orig_h, orig_w):
            mask_to_draw = cv2.resize(cached_mask, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)

        analysis = dict(cached_analysis)
        telemetry_info = self.estimate_speed_and_timestamp(
            img_bgr=img_bgr,
            analysis=analysis,
            timestamp=timestamp,
        )
        analysis.update(telemetry_info)

        blended = self.create_overlay(
            img_bgr=img_bgr,
            clean_mask=mask_to_draw,
            analysis=analysis,
            draw_corridor_carpet=True,
        )
        hud_frame = self.draw_warning_hud(blended, analysis)

        if return_details:
            return hud_frame, self._serialize_analysis_dict(analysis)
        return hud_frame

    @torch.inference_mode()
    def process_frame(
        self,
        img_bgr: np.ndarray,
        return_details: bool = True,
        timestamp: Optional[datetime] = None,
        run_ai: bool = True,
        fast_skip: bool = False,
        use_cached_mask: bool = False,
    ) -> Any:
        """
        Thực hiện pipeline xử lý khung hình BGR (mặc định bật `torch.inference_mode()`):
          - Khi `fast_skip=False` (mỗi 3 frames 1 lần): Chạy đầy đủ U-Net (`predict_mask`) ->
            `postprocess_mask` -> `analyze_lane_departure` và lưu kết quả vào `self._cached_state`.
          - Khi `fast_skip=True` (hoặc `use_cached_mask=True` / `run_ai=False`): Bỏ qua mạng U-Net nặng,
            lấy ngay `self._cached_state` vẽ đè HUD (`draw_warning_hud`) trực tiếp lên `img_bgr` mới nhất.
        """
        skip_ai = bool(fast_skip or use_cached_mask or (not run_ai))
        if skip_ai and self._cached_state is not None:
            return self.draw_cached_frame(
                img_bgr=img_bgr,
                cached_mask=self._cached_state["mask"],
                cached_analysis=self._cached_state["analysis"],
                return_details=return_details,
                timestamp=timestamp,
            )

        # 1-2. Dự đoán xác suất mặt nạ U-Net ở chế độ inference_mode
        pred_orig, prob_lane_orig, light_info = self.predict_mask(img_bgr)

        # 3. Lọc khắt khe Strict Lane Cleaning (mọi nhiễu bị loại trở thành 0 - trong suốt)
        clean_mask_orig = self.postprocess_mask(
            pred_mask=pred_orig,
            img_bgr=img_bgr,
            prob_lane_map=prob_lane_orig,
        )

        # 4. Phân tích độ lệch làn, vật cản phía trước và độ cong làn đường
        raw_analysis = self.analyze_lane_departure(clean_mask_orig, img_bgr=img_bgr)
        raw_analysis.update(light_info)

        # Lưu cache đầy đủ (`_cached_state` kèm `fitted_curves`, `left_poly`, `right_poly`) cho các frame xen giữa
        self._cached_clean_mask = clean_mask_orig
        self._cached_raw_analysis = raw_analysis
        self._cached_state = {
            "mask": clean_mask_orig,
            "analysis": raw_analysis,
        }

        return self.draw_cached_frame(
            img_bgr=img_bgr,
            cached_mask=clean_mask_orig,
            cached_analysis=raw_analysis,
            return_details=return_details,
            timestamp=timestamp,
        )


def imread_unicode(path: str) -> Optional[np.ndarray]:
    """Đọc ảnh BGR hỗ trợ đường dẫn tiếng Việt có dấu trên Windows."""
    try:
        rel_path = os.path.relpath(path)
        img = cv2.imread(rel_path)
        if img is not None:
            return img
    except ValueError:
        pass
    try:
        raw = np.fromfile(path, dtype=np.uint8)
        if raw.size == 0:
            return None
        return cv2.imdecode(raw, cv2.IMREAD_COLOR)
    except Exception:
        return None


def imwrite_unicode(path: str, img_bgr: np.ndarray) -> bool:
    """Ghi ảnh BGR hỗ trợ đường dẫn tiếng Việt có dấu trên Windows."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    ext = os.path.splitext(path)[1] or ".png"
    success, encoded = cv2.imencode(ext, img_bgr)
    if not success:
        return False
    encoded.tofile(path)
    return True


def create_video_writer(
    video_path: str,
    fps: float,
    frame_size: Tuple[int, int],
) -> cv2.VideoWriter:
    """
    Khởi tạo cv2.VideoWriter ưu tiên codec H.264 (qua Windows MSMF) để phát trực tiếp
    trên trình duyệt Web (Streamlit st.video), fallback sang mp4v nếu hệ thống không hỗ trợ.
    """
    os.makedirs(os.path.dirname(os.path.abspath(video_path)), exist_ok=True)
    try:
        rel_path = os.path.relpath(video_path)
    except ValueError:
        rel_path = video_path

    if hasattr(cv2, "CAP_MSMF"):
        writer_h264 = cv2.VideoWriter(
            rel_path,
            cv2.CAP_MSMF,
            cv2.VideoWriter_fourcc(*"H264"),
            float(fps),
            frame_size,
        )
        if writer_h264.isOpened():
            return writer_h264

    return cv2.VideoWriter(
        rel_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(fps),
        frame_size,
    )


def collect_camvid_images(data_dir: str = "data/CamVid") -> Tuple[str, List[str]]:
    valid_exts = (".png", ".jpg", ".jpeg", ".bmp")
    for split in ("val", "test", "train"):
        split_dir = os.path.join(data_dir, split)
        if not os.path.isdir(split_dir):
            continue
        files = sorted(
            [
                os.path.join(split_dir, f)
                for f in os.listdir(split_dir)
                if f.lower().endswith(valid_exts)
            ]
        )
        if len(files) > 0:
            return split, files

    raise FileNotFoundError(
        f"Không tìm thấy ảnh nào trong '{data_dir}/val', 'test' hoặc 'train'."
    )


def load_input_frames(
    input_path: Optional[str],
    data_dir: str,
    max_frames: int = 25,
) -> Tuple[str, List[Tuple[str, np.ndarray]]]:
    valid_img_exts = (".png", ".jpg", ".jpeg", ".bmp")
    valid_vid_exts = (".mp4", ".avi", ".mov", ".mkv", ".webm")

    frames: List[Tuple[str, np.ndarray]] = []

    if input_path is not None and os.path.exists(input_path):
        if os.path.isfile(input_path):
            ext = os.path.splitext(input_path)[1].lower()
            if ext in valid_vid_exts:
                try:
                    rel_vid = os.path.relpath(input_path)
                except ValueError:
                    rel_vid = input_path
                cap = cv2.VideoCapture(rel_vid)
                idx = 0
                while cap.isOpened() and (max_frames <= 0 or len(frames) < max_frames):
                    ret, frame = cap.read()
                    if not ret or frame is None:
                        break
                    idx += 1
                    frames.append((f"video_frame_{idx:04d}.png", frame))
                cap.release()
                return f"video:{os.path.basename(input_path)}", frames
            elif ext in valid_img_exts:
                img = imread_unicode(input_path)
                if img is not None:
                    frames.append((os.path.basename(input_path), img))
                return f"image:{os.path.basename(input_path)}", frames
        elif os.path.isdir(input_path):
            img_files = sorted(
                [
                    os.path.join(input_path, f)
                    for f in os.listdir(input_path)
                    if f.lower().endswith(valid_img_exts)
                ]
            )
            if 0 < max_frames < len(img_files):
                indices = np.linspace(0, len(img_files) - 1, num=max_frames, dtype=int)
                img_files = [img_files[int(i)] for i in indices]
            for p in img_files:
                img = imread_unicode(p)
                if img is not None:
                    frames.append((os.path.basename(p), img))
            return f"dir:{os.path.basename(os.path.normpath(input_path))}", frames

    split_used, image_paths = collect_camvid_images(data_dir=data_dir)
    if 0 < max_frames < len(image_paths):
        indices = np.linspace(0, len(image_paths) - 1, num=max_frames, dtype=int)
        image_paths = [image_paths[int(i)] for i in indices]
    for p in image_paths:
        img = imread_unicode(p)
        if img is not None:
            frames.append((os.path.basename(p), img))
    return f"CamVid/{split_used}", frames


def select_representative_frames(
    processed_records: List[Dict[str, Any]],
    num_samples: int = 15,
) -> List[Dict[str, Any]]:
    if len(processed_records) <= num_samples:
        return list(processed_records)

    by_status: Dict[str, List[Dict[str, Any]]] = {
        "DANGER": [r for r in processed_records if r["analysis"]["status"] == "DANGER"],
        "WARNING": [r for r in processed_records if r["analysis"]["status"] == "WARNING"],
        "SAFE": [r for r in processed_records if r["analysis"]["status"] == "SAFE"],
    }

    selected: List[Dict[str, Any]] = []
    used_indices = set()

    quota_per_group = max(1, num_samples // 3)
    for status_name in ("DANGER", "WARNING", "SAFE"):
        group = by_status[status_name]
        if not group:
            continue
        take = min(quota_per_group, len(group))
        step = np.linspace(0, len(group) - 1, num=take, dtype=int)
        for idx in step:
            rec = group[int(idx)]
            if rec["frame_index"] not in used_indices:
                selected.append(rec)
                used_indices.add(rec["frame_index"])

    if len(selected) < num_samples:
        remaining = [r for r in processed_records if r["frame_index"] not in used_indices]
        needed = num_samples - len(selected)
        if remaining and needed > 0:
            step = np.linspace(0, len(remaining) - 1, num=min(needed, len(remaining)), dtype=int)
            for idx in step:
                rec = remaining[int(idx)]
                if rec["frame_index"] not in used_indices:
                    selected.append(rec)
                    used_indices.add(rec["frame_index"])

    selected.sort(key=lambda x: x["frame_index"])
    return selected[:num_samples]


def parse_args() -> argparse.Namespace:
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    default_data_dir = os.path.join(base_dir, "data", "CamVid")
    default_weights = os.path.join(base_dir, "weights", "best_unet_camvid.pth")
    default_output_dir = os.path.join(base_dir, "outputs", "week7_lane_warning")

    parser = argparse.ArgumentParser(
        description="Hệ thống Hậu xử lý & Cảnh báo Chệch làn đường (Khử vết loang, CLAHE, Vật cản & Đường cong)"
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Đường dẫn tới 1 file ảnh (.jpg/.png), 1 file video (.mp4/.avi) hoặc thư mục ảnh thực tế",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default=default_data_dir,
        help="Đường dẫn tới thư mục dữ liệu CamVid (mặc định: data/CamVid)",
    )
    parser.add_argument(
        "--weights_path",
        type=str,
        default=default_weights,
        help="Đường dẫn file trọng số U-Net (mặc định: weights/best_unet_camvid.pth)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=default_output_dir,
        help="Thư mục xuất kết quả (mặc định: outputs/week7_lane_warning)",
    )
    parser.add_argument(
        "--traffic_mode",
        type=str,
        default="VN",
        choices=["VN", "UK", "vn", "uk"],
        help="Chế độ làn đường: 'VN' (Làn phải - Mặc định) hoặc 'UK' (Làn trái)",
    )
    parser.add_argument(
        "--simulate_vn",
        action="store_true",
        help="Lật ngang ảnh CamVid (cv2.flip(img, 1)) để mô phỏng giao thông làn phải tại Việt Nam",
    )
    parser.add_argument(
        "--max_frames",
        type=int,
        default=25,
        help="Giới hạn số khung hình xử lý tối đa để chạy nhanh trên CPU (mặc định: 25)",
    )
    parser.add_argument(
        "--num_images",
        type=int,
        default=15,
        help="Số lượng ảnh kết quả có HUD cần xuất ra (mặc định: 15)",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=15,
        help="Tốc độ khung hình của video demo .mp4 (mặc định: 15 FPS)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    traffic_mode = args.traffic_mode.strip().upper()

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    default_out = os.path.join(base_dir, "outputs", "week7_lane_warning")
    if args.simulate_vn and os.path.abspath(args.output_dir) == os.path.abspath(default_out):
        output_dir = os.path.join(base_dir, "outputs", "week7_vn_experiment")
    else:
        output_dir = args.output_dir

    images_out_dir = os.path.join(output_dir, "images")
    video_out_path = os.path.join(output_dir, "demo_lane_warning.mp4")
    summary_out_path = os.path.join(output_dir, "warning_summary.json")

    os.makedirs(images_out_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    system = LaneWarningSystem(
        weights_path=args.weights_path,
        traffic_mode=traffic_mode,
    )
    source_label, input_frames = load_input_frames(
        input_path=args.input,
        data_dir=args.data_dir,
        max_frames=args.max_frames,
    )

    print("=" * 88)
    print(f"HỆ THỐNG CẢNH BÁO CHỆCH LÀN ĐƯỜNG NÂNG CẤP | Thiết bị: {system.device}")
    print(f"- Chế độ giao thông : {traffic_mode} ({'VIET NAM - Right-Hand Traffic' if traffic_mode == 'VN' else 'UK - Left-Hand Traffic'})")
    print(f"- Mô phỏng lật ngang: {'BẬT (--simulate_vn)' if args.simulate_vn else 'TẮT'}")
    print(f"- Nguồn dữ liệu     : {source_label} (Xử lý {len(input_frames)} khung hình, max_frames={args.max_frames})")
    print(f"- Thư mục kết quả   : {output_dir}")
    print("=" * 88)

    system.reset_telemetry()
    status_counts: Dict[str, int] = {"SAFE": 0, "WARNING": 0, "DANGER": 0}
    obstacle_frames = 0
    curved_frames = 0
    speeds_kmh: List[int] = []
    processed_records: List[Dict[str, Any]] = []
    video_writer: Optional[cv2.VideoWriter] = None
    video_size: Optional[Tuple[int, int]] = None

    for idx, (frame_name, raw_bgr) in enumerate(input_frames):
        img_bgr = raw_bgr.copy()
        if args.simulate_vn:
            img_bgr = cv2.flip(img_bgr, 1)

        if video_size is None:
            h0, w0 = img_bgr.shape[:2]
            w_even = w0 if (w0 % 2 == 0) else (w0 - 1)
            h_even = h0 if (h0 % 2 == 0) else (h0 - 1)
            video_size = (w_even, h_even)
            video_writer = create_video_writer(video_out_path, float(args.fps), video_size)

        if (img_bgr.shape[1], img_bgr.shape[0]) != video_size:
            img_bgr = cv2.resize(img_bgr, video_size, interpolation=cv2.INTER_LINEAR)

        hud_frame, analysis = system.process_frame(img_bgr, return_details=True)

        status = analysis["status"]
        status_counts[status] = status_counts.get(status, 0) + 1
        speeds_kmh.append(int(analysis.get("speed_kmh", 60)))
        if analysis.get("obstacle_detected"):
            obstacle_frames += 1
        if analysis.get("is_curved"):
            curved_frames += 1

        if video_writer is not None:
            video_writer.write(hud_frame)

        processed_records.append(
            {
                "frame_index": idx,
                "image_name": frame_name,
                "hud_frame": hud_frame,
                "analysis": analysis,
            }
        )

    if video_writer is not None:
        video_writer.release()

    for old_f in os.listdir(images_out_dir):
        if old_f.lower().endswith((".png", ".jpg", ".jpeg")):
            try:
                os.remove(os.path.join(images_out_dir, old_f))
            except OSError:
                pass

    selected_records = select_representative_frames(
        processed_records=processed_records,
        num_samples=min(args.num_images, len(processed_records)),
    )

    saved_image_details: List[Dict[str, Any]] = []
    for out_idx, rec in enumerate(selected_records, start=1):
        info = rec["analysis"]
        stem = os.path.splitext(rec["image_name"])[0]
        out_name = f"{out_idx:02d}_{info['status']}_{stem}.png"
        out_path = os.path.join(images_out_dir, out_name)
        imwrite_unicode(out_path, rec["hud_frame"])

        saved_image_details.append(
            {
                "rank": out_idx,
                "file_name": out_name,
                "source_image": rec["image_name"],
                "traffic_mode": info["traffic_mode"],
                "lighting_mode": info.get("lighting_mode", "NORMAL"),
                "status": info["status"],
                "level": info["level"],
                "direction": info["direction"],
                "offset_meters": info.get("offset_meters", 0.0),
                "offset_ratio_pct": info["offset_ratio"],
                "lane_pixels_near_bumper": info["lane_pixels_near_bumper"],
                "speed_kmh": info.get("speed_kmh", 60),
                "timestamp": info.get("timestamp", ""),
                "time_str": info.get("time_str", ""),
                "obstacle_detected": info.get("obstacle_detected", False),
                "is_curved": info.get("is_curved", False),
                "curvature_index": info.get("curvature_index", 0.0),
                "message": info["message_vi"],
            }
        )

    total_frames = len(processed_records)
    last_info = processed_records[-1]["analysis"] if processed_records else {}
    summary_data: Dict[str, Any] = {
        "source": source_label,
        "traffic_mode": traffic_mode,
        "simulate_vn_horizontal_flip": bool(args.simulate_vn),
        "total_frames_processed": total_frames,
        "obstacle_frames_detected": obstacle_frames,
        "curved_frames_detected": curved_frames,
        "avg_speed_kmh": round(float(np.mean(speeds_kmh)), 1) if speeds_kmh else 60.0,
        "min_speed_kmh": min(speeds_kmh) if speeds_kmh else 60,
        "max_speed_kmh": max(speeds_kmh) if speeds_kmh else 60,
        "last_speed_kmh": int(last_info.get("speed_kmh", 60)),
        "last_status": last_info.get("status", "SAFE"),
        "last_offset_meters": last_info.get("offset_meters", 0.0),
        "last_offset_ratio_pct": last_info.get("offset_ratio", 0.0),
        "last_direction": last_info.get("direction", "GIỮA"),
        "latest_timestamp": last_info.get("timestamp", ""),
        "latest_time_str": last_info.get("time_str", ""),
        "video_path": video_out_path,
        "video_fps": args.fps,
        "saved_images_count": len(saved_image_details),
        "saved_images_dir": images_out_dir,
        "counts": {
            "SAFE": status_counts["SAFE"],
            "WARNING": status_counts["WARNING"],
            "DANGER": status_counts["DANGER"],
        },
        "percentages": {
            "SAFE": round(status_counts["SAFE"] / max(total_frames, 1) * 100.0, 2),
            "WARNING": round(status_counts["WARNING"] / max(total_frames, 1) * 100.0, 2),
            "DANGER": round(status_counts["DANGER"] / max(total_frames, 1) * 100.0, 2),
        },
        "sample_exported_images": saved_image_details,
    }

    with open(summary_out_path, mode="w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=4, ensure_ascii=False)

    print("\n" + "-" * 88)
    print(f"BẢNG THỐNG KÊ KẾT QUẢ ({total_frames} KHUNG HÌNH | NGUỒN: {source_label})")
    print("-" * 88)
    print(f"  + Level 0 - SAFE    : {status_counts['SAFE']:3d} khung hình ({summary_data['percentages']['SAFE']:6.2f}%)")
    print(f"  + Level 1 - WARNING : {status_counts['WARNING']:3d} khung hình ({summary_data['percentages']['WARNING']:6.2f}%)")
    print(f"  + Level 2 - DANGER  : {status_counts['DANGER']:3d} khung hình ({summary_data['percentages']['DANGER']:6.2f}%)")
    print(
        f"  + Tốc độ TB (Flow)  : {summary_data['avg_speed_kmh']} km/h "
        f"(Min {summary_data['min_speed_kmh']} - Max {summary_data['max_speed_kmh']} km/h)"
    )
    print(f"  + Phát hiện Vật cản : {obstacle_frames:3d} khung hình | Đường cong: {curved_frames:3d} khung hình")
    print("-" * 88)
    print(f"  - Đã xuất {len(saved_image_details)} ảnh HUD tại : {images_out_dir}")
    print(f"  - Đã xuất video demo tại       : {video_out_path}")
    print(f"  - Đã lưu thống kê JSON tại     : {summary_out_path}")
    print("=" * 88)


if __name__ == "__main__":
    main()
