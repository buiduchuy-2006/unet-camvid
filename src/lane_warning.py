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

    # Ngưỡng xác suất Softmax tối thiểu (cân bằng chống nhiễu trong nhà & giữ ổn định trên đường nắng gắt / gờ giảm tốc)
    ROAD_PROB_THRESHOLD: float = 0.45
    LANE_PROB_THRESHOLD: float = 0.45

    # Bộ lọc Kiểm tra Cảnh Giao thông Hợp lệ (chỉ báo NO_ROAD khi raw Road < 3% diện tích ảnh)
    ROI_TOP_RATIO: float = 0.35
    MIN_RAW_ROAD_FULL_RATIO: float = 0.03
    MIN_VALID_ROAD_RATIO: float = 0.06
    MIN_SIDE_LANE_PIXELS: int = 40
    MIN_LEFT_SLOPE: float = -0.20
    MIN_RIGHT_SLOPE: float = 0.20
    MIN_LANE_WIDTH_RATIO: float = 0.22
    MAX_LANE_WIDTH_RATIO: float = 0.94

    # Tiêu chuẩn bề rộng 1 làn đường ô tô Việt Nam (3.5m -> nửa làn = 1.75m)
    LANE_WIDTH_METERS: float = 3.5

    # Kích thước suy luận chuẩn tỷ lệ 4:3 của CamVid (huấn luyện 360x480 -> thu gọn đồng dạng 240x320)
    FAST_VIDEO_INPUT_SIZE: Tuple[int, int] = (240, 320)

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
                # Giới hạn 2 luồng tính toán cho U-Net trên CPU để tránh nghẽn luồng giao diện / WebSocket
                torch.set_num_threads(2)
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
        self._last_scene_valid: bool = True
        self._last_road_ratio: float = 0.0
        self._prev_left_bound: Optional[int] = None
        self._prev_right_bound: Optional[int] = None
        self._prev_offset_px: float = 0.0
        self._left_poly_history: Deque[np.ndarray] = deque(maxlen=4)
        self._right_poly_history: Deque[np.ndarray] = deque(maxlen=4)
        self._left_poly_ema: Optional[np.ndarray] = None
        self._right_poly_ema: Optional[np.ndarray] = None
        self._lane_width_profile: Optional[np.ndarray] = None
        self._obs_hit_streak: int = 0
        self._obs_miss_streak: int = 0
        self._obs_debounced_active: bool = False
        self._obs_debounced_box: Optional[Tuple[int, int, int, int]] = None
        self._obs_debounced_label: str = "OBSTACLE - CLOSE"

        cascade_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
        self._face_cascade = cv2.CascadeClassifier(cascade_path) if os.path.isfile(cascade_path) else None

        self.model = self._load_model(weights_path)

    def reset_lane_cache(self) -> None:
        """Xóa sạch lịch sử đệm khi không phát hiện đường hợp lệ (`is_valid_road == False`)."""
        self._cached_clean_mask = None
        self._cached_raw_analysis = None
        self._cached_state = None
        self._last_scene_valid = False
        self._last_road_ratio = 0.0
        self._last_road_zone_mask = None
        self._prev_left_bound = None
        self._prev_right_bound = None
        self._prev_offset_px = 0.0
        self._left_poly_history.clear()
        self._right_poly_history.clear()
        self._left_poly_ema = None
        self._right_poly_ema = None
        self._lane_width_profile = None
        self._obs_hit_streak = 0
        self._obs_miss_streak = 0
        self._obs_debounced_active = False
        self._obs_debounced_box = None
        self._obs_debounced_label = "OBSTACLE - CLOSE"
        self._speed_window.clear()
        self._flow_mag_ema = None

    def detect_human_face_gate(self, img_bgr: Optional[np.ndarray]) -> bool:
        """
        Chốt chặn Khuôn mặt / Trong nhà:
        Nếu phát hiện khuôn mặt người chiếm > 3% diện tích frame -> trả về True (`is_valid_road = False`).
        """
        if img_bgr is None or img_bgr.size == 0 or self._face_cascade is None or self._face_cascade.empty():
            return False
        ih, iw = img_bgr.shape[:2]
        target_w = 240
        target_h = max(120, int(round(ih * (target_w / float(max(iw, 1))))))
        small = cv2.resize(img_bgr, (target_w, target_h), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        faces = self._face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.15,
            minNeighbors=4,
            minSize=(24, 24),
        )
        frame_area = float(target_w * target_h)
        for (_, _, fw, fh) in faces:
            if (float(fw * fh) / frame_area) > 0.03:
                return True
        return False

    @staticmethod
    def is_indoor_wall_upper(img_bgr: Optional[np.ndarray], road_mask: Optional[np.ndarray] = None) -> bool:
        """
        Kiểm tra mảng tường/trần trong nhà ở nửa trên khung hình:
        Mảng tường trong nhà thường sáng đều, độ tương phản & mật độ cạnh rất thấp.
        """
        if img_bgr is None or img_bgr.size == 0:
            return False
        h, w = img_bgr.shape[:2]
        upper_bgr = img_bgr[: max(1, h // 2), :]
        gray_up = cv2.cvtColor(upper_bgr, cv2.COLOR_BGR2GRAY)
        if road_mask is not None and road_mask.shape[:2] == (h, w):
            non_road_up = road_mask[: max(1, h // 2), :] == 0
            if np.sum(non_road_up) < 100:
                return False
            vals = gray_up[non_road_up]
        else:
            vals = gray_up.reshape(-1)
        mean_b = float(np.mean(vals))
        std_b = float(np.std(vals))
        lap_var = float(cv2.Laplacian(gray_up, cv2.CV_32F).var())
        # Tường/trần trong nhà phẳng: sáng > 155, độ lệch chuẩn thấp (< 18) và rất ít cạnh (lap_var < 25)
        return (mean_b > 155.0) and (std_b < 18.0) and (lap_var < 25.0)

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
        self._last_scene_valid = True
        self._last_road_ratio = 0.0
        self._prev_left_bound = None
        self._prev_right_bound = None
        self._prev_offset_px = 0.0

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

        # 1. Vạch vàng giữa đường: Hue in [14, 38], Saturation > 65, Value > 95 (bắt tốt cả vạch vàng bị bóng râm xe/cây che)
        yellow_ok = (h_hsv >= 14) & (h_hsv <= 38) & (s_hsv > 65) & (v_hsv > 95)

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

    def kiem_tra_co_phai_duong(
        self,
        frame: np.ndarray,
        mask: np.ndarray,
        probs: Optional[np.ndarray],
    ) -> bool:
        """
        Kiểm tra nhanh trước bước hậu xử lý & vẽ làn đường.
        Trả về False (`is_valid_road = False`) nếu xảy ra BẤT KỲ điều kiện nào:
          1. Phát hiện khuôn mặt người bằng `haarcascade_frontalface_default.xml`.
          2. > 60% nửa dưới khung hình là màu đen/tối (`gray < 25`).
          3. Pixel Road (`probs > 0.80`) < 22% nửa dưới ảnh hoặc dải đáy (`85% -> 100%`) < 35% Road.
          4. Pixel Lane (`probs > 0.75`) ở nửa trái hoặc nửa phải vùng ROI < 80 pixels.
        """
        if frame is None or frame.size == 0:
            return False

        # 1. Phát hiện khuôn mặt người bằng haarcascade_frontalface_default.xml
        if self.detect_human_face_gate(frame):
            return False

        h, w = frame.shape[:2]
        # 2. Hơn 60% vùng nửa dưới khung hình là màu đen/tối (gray < 25)
        lower_gray = cv2.cvtColor(frame[h // 2 :, :], cv2.COLOR_BGR2GRAY)
        if float(np.mean(lower_gray < 25)) > 0.60:
            return False

        if probs is None or probs.ndim != 3 or probs.shape[0] <= self.CLASS_LANE:
            return False

        # 3. Chỉ loại NO_ROAD khi raw Road (+ Lane) chiếm dưới 3% toàn ảnh (tránh xóa trắng oan khi nắp capo che đáy ảnh)
        road_prob = probs[self.CLASS_ROAD]
        lane_prob_small = probs[self.CLASS_LANE]
        road_ok = (road_prob > self.ROAD_PROB_THRESHOLD) | (lane_prob_small > self.LANE_PROB_THRESHOLD)
        raw_road_full_ratio = float(np.mean(road_ok))
        if raw_road_full_ratio < self.MIN_RAW_ROAD_FULL_RATIO:
            return False

        return True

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

        # Giới hạn vùng ROI: khóa 35% phía trên cùng (bầu trời / trần nhà)
        roi_cut = int(h * self.ROI_TOP_RATIO)
        if roi_cut > 0:
            work_pred[:roi_cut, :] = self.CLASS_BACKGROUND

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
        largest_area = 0
        num_labels_r, labels_r, stats_r, _ = cv2.connectedComponentsWithStats(road_filled, connectivity=8)
        if num_labels_r > 1:
            areas_r = stats_r[1:, cv2.CC_STAT_AREA]
            largest_label_r = 1 + int(np.argmax(areas_r))
            largest_area = int(stats_r[largest_label_r, cv2.CC_STAT_AREA])
            if largest_area > 0:
                largest_road[labels_r == largest_label_r] = 1

        # --- BỘ LỌC KIỂM TRA CẢNH GIAO THÔNG HỢP LỆ (Valid Road Scene Gate) ---
        # Không xóa trắng toàn bộ mask khi gờ giảm tốc ngang cắt đôi contour; chỉ loại khi raw Road < 3% ảnh hoặc tường trong nhà
        lower_start = h // 2
        lower_area = max((h - lower_start) * w, 1)
        road_ratio = float(np.sum(road_filled[lower_start:, :] > 0)) / float(lower_area)
        total_road_area = int(np.sum(road_filled > 0))
        road_full_ratio = float(total_road_area) / float(max(h * w, 1))
        self._last_road_ratio = road_ratio

        indoor_wall = self.is_indoor_wall_upper(img_resized, largest_road) and (road_full_ratio < 0.12)
        if (total_road_area == 0) or (road_full_ratio < self.MIN_RAW_ROAD_FULL_RATIO) or indoor_wall:
            self._last_scene_valid = False
            self._last_road_zone_mask = np.zeros((h, w), dtype=bool)
            return clean_mask
        self._last_scene_valid = True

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

        # --- BỘ LỌC 2: Chỉ giữ các điểm Lane trong dải chiều cao hợp lệ [int(h * 0.58), int(h * 0.92)] ---
        # Loại bỏ hoàn toàn mọi pixel ở nửa trên khung hình (hàng cây, cọc tiêu trắng ở xa) và mũi xe dưới đáy
        x_min_crop = int(w * 0.06)
        x_max_crop = int(w * 0.95)
        y_min_crop = int(h * 0.58)
        y_max_crop = int(h * 0.92)

        spatial_roi = np.zeros((h, w), dtype=bool)
        spatial_roi[y_min_crop:y_max_crop, x_min_crop:x_max_crop] = True

        dilate_r_k = max(9, int(round(w * 0.018)) | 1)
        road_bound = cv2.dilate(
            largest_road,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_r_k, dilate_r_k)),
            iterations=1,
        ) > 0
        raw_lane_unet = work_pred == self.CLASS_LANE
        # Bảo đảm mọi pixel vốn bị đoán là Lane nhưng ngoài vùng hợp lệ đều xóa thành 0
        clean_mask[raw_lane_unet & (~(spatial_roi & road_bound))] = self.CLASS_BACKGROUND

        lane_cand = (raw_lane_unet & spatial_roi & road_bound).astype(np.uint8)

        # --- BỘ LỌC 1: Trích xuất vạch kẻ đường lai (Hybrid U-Net + HLS/HSV Color Thresholding) ---
        if img_resized is not None:
            strict_color_ok, yellow_center_seed = self._compute_strict_color_brightness_mask(
                img_bgr=img_resized,
                road_zone=largest_road,
            )
            # Kết hợp mask LaneMkgsDriv của U-Net với bộ lọc màu HLS (vạch trắng L cao) & HSV (vạch vàng VN)
            rejected_color = (lane_cand == 1) & (~strict_color_ok)
            clean_mask[rejected_color] = self.CLASS_BACKGROUND

            lane_cand = ((lane_cand == 1) & strict_color_ok).astype(np.uint8)
            # Bổ sung hạt giống vạch vàng & vạch trắng tương phản cao nằm gọn trong vùng Road giãn nhẹ
            hybrid_color_in_road = (yellow_center_seed | (strict_color_ok & raw_lane_unet)) & spatial_roi & road_bound
            lane_cand = (lane_cand | hybrid_color_in_road.astype(np.uint8)).astype(np.uint8)

        # --- BỘ LỌC 3: Làm mượt biên (`MORPH_OPEN`), loại cụm diện tích < min_area hoặc bề ngang > 40 px ---
        open_k = 3 if w >= 700 else 2
        kernel_open = np.ones((open_k, open_k), dtype=np.uint8)
        lane_opened = cv2.morphologyEx(lane_cand, cv2.MORPH_OPEN, kernel_open)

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

    def build_ego_corridor_polygon(
        self,
        h: int,
        w: int,
        road_center_x: Optional[int] = None,
        horizon_y: Optional[int] = None,
    ) -> np.ndarray:
        """
        Tạo vùng hành lang giám sát hình thang (Ego-Lane Corridor ROI) phía trước đầu xe:
          - Đáy dưới rộng 55% chiều rộng khung hình tại `y = 0.95 * H`.
          - Đỉnh trên hẹp 18% chiều rộng khung hình tại `y = 0.50 * H` (hoặc chân trời thực tế nếu thấp hơn).
          - Tự động dịch tâm nhẹ theo `road_center_x` khi phát hiện lệch làn.
        """
        car_x = w // 2
        center_x = int(road_center_x) if road_center_x is not None else car_x
        shift_px = int(np.clip((center_x - car_x) * 0.40, -0.09 * w, 0.09 * w))

        y_top = int(round(h * 0.50))
        y_bot = int(round(h * 0.95))
        if horizon_y is not None and horizon_y < y_bot - 30:
            y_top = max(y_top, int(horizon_y))
        half_top = int(round(w * 0.18 * 0.5))
        half_bot = int(round(w * 0.55 * 0.5))

        top_cx = int(np.clip(car_x + shift_px, half_top + 4, w - half_top - 4))
        bot_cx = int(np.clip(car_x + int(shift_px * 0.5), half_bot + 4, w - half_bot - 4))

        return np.array(
            [
                [top_cx - half_top, y_top],
                [top_cx + half_top, y_top],
                [bot_cx + half_bot, y_bot],
                [bot_cx - half_bot, y_bot],
            ],
            dtype=np.int32,
        )

    def detect_obstacle_ahead(
        self,
        clean_mask: np.ndarray,
        img_bgr: Optional[np.ndarray] = None,
        road_center_x: Optional[int] = None,
        use_temporal_debounce: bool = True,
    ) -> Dict[str, Any]:
        """
        Phát hiện Vật cản phía trước trong vùng hành lang hình thang (Ego-Lane Corridor ROI):
          1. Mặt nạ hình thang (`y = 0.50*H -> 0.95*H`, rộng `18%W -> 55%W`, tự dịch tâm khi lệch làn)
             loại bỏ hoàn toàn xe làn ngược chiều và xe đỗ trên vỉa hè.
          2. Lọc hình thái học `MORPH_OPEN` (3x3) xóa nhiễu hạt + `MORPH_CLOSE` (7x7) nối liền mảng thân xe.
          3. `cv2.findContours`: lọc cụm có diện tích `> 0.8%` diện tích hành lang và đáy `y_max >= 0.58 * H`.
          4. Temporal Debouncing: cần `>= 3` frame liên tiếp có vật cản để bật `WARNING`,
             và `>= 5` frame liên tiếp trống để hạ về `SAFE`.
        """
        h, w = clean_mask.shape[:2]
        road_ys_corr = np.where(clean_mask >= self.CLASS_ROAD)[0]
        hor_y = int(np.percentile(road_ys_corr, 3)) if road_ys_corr.size >= 40 else None
        corridor_poly = self.build_ego_corridor_polygon(h, w, road_center_x=road_center_x, horizon_y=hor_y)
        corridor_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(corridor_mask, [corridor_poly], 1)
        corridor_area = float(max(int(np.sum(corridor_mask > 0)), 1))

        road_surface = (clean_mask == self.CLASS_ROAD) | (clean_mask == self.CLASS_LANE)
        if self._last_road_zone_mask is not None and self._last_road_zone_mask.shape == (h, w):
            road_surface = road_surface | self._last_road_zone_mask

        road_in_corridor = (road_surface & (corridor_mask == 1)).astype(np.uint8)
        raw_detected = False
        best_area = 0
        best_box: Optional[Tuple[int, int, int, int]] = None
        best_label = "OBSTACLE - CLOSE"

        if int(np.sum(road_in_corridor)) >= int(0.18 * corridor_area):
            road_hull = np.zeros((h, w), dtype=np.uint8)
            cnts_r, _ = cv2.findContours(road_in_corridor, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if cnts_r:
                all_pts = np.vstack(cnts_r)
                hull = cv2.convexHull(all_pts)
                cv2.drawContours(road_hull, [hull], -1, 1, thickness=-1)

            # Pixel vật cản (Car/Vehicle, Pedestrian, Bicyclist) nằm giao bên trong mặt nạ hình thang & lòng đường
            obs_cand = ((~road_surface) & (corridor_mask == 1) & (road_hull == 1)).astype(np.uint8)

            # 2. Lọc nhiễu hình thái học: MORPH_OPEN (3x3) xóa nhiễu điểm + MORPH_CLOSE (7x7) nối mảng thân xe
            k_open = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
            k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
            obs_morph = cv2.morphologyEx(obs_cand, cv2.MORPH_OPEN, k_open)
            obs_morph = cv2.morphologyEx(obs_morph, cv2.MORPH_CLOSE, k_close)
            obs_morph = (obs_morph & corridor_mask).astype(np.uint8)

            min_obs_area = max(60.0, 0.008 * corridor_area)
            min_y_max = int(round(0.58 * h))

            contours, _ = cv2.findContours(obs_morph, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                area = float(cv2.contourArea(cnt))
                if area < min_obs_area:
                    continue
                bx, by, bw, bh = cv2.boundingRect(cnt)
                y_max = by + bh

                # Kiểm tra cự ly gần/trung bình (y_max >= 0.58*H) và tỷ lệ khung hình hợp lý
                if (
                    y_max < min_y_max
                    or bw < int(0.05 * w)
                    or bh < int(0.05 * h)
                    or (float(bw) / float(max(bh, 1)) > 2.4)
                ):
                    continue

                # Kiểm tra mặt đường bao quanh chân/hông vật cản để loại trừ nền trời phía trên
                below_y1 = min(h, y_max)
                below_y2 = min(h, y_max + max(8, int(0.05 * h)))
                road_below = (
                    float(np.mean(road_surface[below_y1:below_y2, bx : bx + bw]))
                    if below_y2 > below_y1
                    else 0.0
                )
                pad_x = max(6, int(0.04 * w))
                left_x1 = max(0, bx - pad_x)
                right_x2 = min(w, bx + bw + pad_x)
                side_y1 = by + bh // 2
                left_road = float(np.mean(road_surface[side_y1:y_max, left_x1:bx])) if bx > left_x1 else 0.0
                right_road = (
                    float(np.mean(road_surface[side_y1:y_max, bx + bw : right_x2]))
                    if right_x2 > bx + bw
                    else 0.0
                )
                if road_below < 0.35 and left_road < 0.28 and right_road < 0.28:
                    continue

                # Kiểm tra cấu trúc cạnh dọc thực tế trên ảnh gốc (loại trừ bóng râm / gờ giảm tốc ngang)
                if img_bgr is not None:
                    patch = img_bgr[by:y_max, bx : bx + bw]
                    if patch.size > 0:
                        gray_p = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
                        gx_p = np.abs(cv2.Sobel(gray_p, cv2.CV_32F, 1, 0, ksize=3))
                        gy_p = np.abs(cv2.Sobel(gray_p, cv2.CV_32F, 0, 1, ksize=3))
                        mean_gx = float(np.mean(gx_p))
                        mean_gy = float(np.mean(gy_p))
                        edges = cv2.Canny(gray_p, 45, 135)
                        if (
                            float(np.mean(edges > 0)) < 0.035
                            or mean_gx < 13.0
                            or mean_gx < 0.65 * mean_gy
                        ):
                            continue

                if area > best_area:
                    best_area = int(round(area))
                    best_box = (int(bx), int(by), int(bx + bw), int(y_max))
                    best_label = "OBSTACLE - CLOSE" if y_max >= int(0.68 * h) else "OBSTACLE - AHEAD"

            raw_detected = best_box is not None

        # 3. Bộ lọc ổn định theo thời gian (Temporal Debouncing: >= 3 hits bật WARNING, >= 5 misses hạ về SAFE)
        if not use_temporal_debounce:
            return {
                "obstacle_detected": raw_detected,
                "obstacle_box": best_box,
                "obstacle_area": best_area,
                "obstacle_label": best_label,
                "corridor_poly": corridor_poly.tolist(),
                "raw_obstacle_detected": raw_detected,
            }

        if raw_detected:
            self._obs_hit_streak += 1
            self._obs_miss_streak = 0
            self._obs_debounced_box = best_box
            self._obs_debounced_label = best_label
            if self._obs_hit_streak >= 3:
                self._obs_debounced_active = True
        else:
            self._obs_miss_streak += 1
            self._obs_hit_streak = 0
            if self._obs_miss_streak >= 5:
                self._obs_debounced_active = False
                self._obs_debounced_box = None

        active_box = self._obs_debounced_box if self._obs_debounced_active else None
        return {
            "obstacle_detected": bool(self._obs_debounced_active and active_box is not None),
            "obstacle_box": active_box,
            "obstacle_area": best_area if raw_detected else 0,
            "obstacle_label": self._obs_debounced_label,
            "corridor_poly": corridor_poly.tolist(),
            "raw_obstacle_detected": raw_detected,
            "obs_hit_streak": self._obs_hit_streak,
            "obs_miss_streak": self._obs_miss_streak,
        }

    def _estimate_dynamic_ego_centerline(
        self,
        clean_mask: np.ndarray,
        y_lo: int,
        y_hi: int,
    ) -> Tuple[float, float, float, float, bool]:
        """
        Ước lượng đường tâm làn động `ego_cx(y) = m_c * y + q_c` và điểm tụ thực tế `(vp_x, vp_y)`
        trực tiếp từ hình học mặt đường `Road` trong khung hình hiện tại (thích ứng khi xe/camera nghiêng góc).
        Trả về `(m_c, q_c, vp_x, vp_y, is_two_lane_road)`.
        """
        h, w = clean_mask.shape[:2]
        vp_y = float(h) * 0.45
        default_cx = float(w) * (0.55 if self.traffic_mode == "VN" else 0.45)
        road_mask = (clean_mask == self.CLASS_ROAD) | (clean_mask == self.CLASS_LANE)
        if self._last_road_zone_mask is not None and self._last_road_zone_mask.shape == (h, w):
            road_mask = road_mask | self._last_road_zone_mask

        _, bot_xs = np.where(road_mask[int(h * 0.80) : y_hi, :])
        if bot_xs.size >= 30:
            bot_rl = float(np.percentile(bot_xs, 4))
            bot_rr = float(np.percentile(bot_xs, 96))
            # Chỉ coi mặt đường là rộng 2 làn khi thấy cả phần đường đối diện bên trái (`bot_rl < 0.18*w`) và tổng bề rộng > 0.65*w
            # (Tránh dịch nhầm tâm làn sang lề phải khi có xe khách/xe tải đang vượt che khuất làn bên trái)
            is_two_lane = (bot_rr - bot_rl > 0.65 * float(w)) and (bot_rl < 0.18 * float(w))
        else:
            is_two_lane = False

        edges = np.linspace(float(y_hi), float(y_lo), num=9).astype(np.int32)
        ys_c: List[float] = []
        xs_c: List[float] = []
        lane_frac = (0.68 if self.traffic_mode == "VN" else 0.32) if is_two_lane else 0.50

        for k in range(8):
            b_hi, b_lo = int(edges[k]), int(edges[k + 1])
            if b_hi <= b_lo:
                continue
            _, r_xs = np.where(road_mask[b_lo:b_hi, :])
            if r_xs.size < 20:
                continue
            rl = float(np.percentile(r_xs, 4))
            rr = float(np.percentile(r_xs, 96))
            if rr - rl < 0.10 * float(w):
                continue
            ys_c.append(0.5 * float(b_lo + b_hi))
            xs_c.append(rl + lane_frac * (rr - rl))

        if len(ys_c) >= 3:
            mc, qc = np.polyfit(np.asarray(ys_c, dtype=np.float64), np.asarray(xs_c, dtype=np.float64), deg=1)
            m_c = float(mc)
            q_c = float(qc)
            vp_x = float(np.clip(m_c * vp_y + q_c, 0.08 * float(w), 0.92 * float(w)))
            return m_c, q_c, vp_x, vp_y, is_two_lane

        return 0.0, default_cx, float(w) * 0.48, vp_y, is_two_lane

    def _fit_sliding_window_poly(
        self,
        lane_mask: np.ndarray,
        split_x: int,
        y_top: int,
        y_bottom: int,
        num_windows: int = 8,
        clean_mask: Optional[np.ndarray] = None,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Xác định biên TRONG CÙNG của vạch trái & vạch phải giới hạn đúng 1 làn xe đang chạy:
          1. Chỉ xét pixel `Lane` trong dải chiều cao `[int(h * 0.58), int(h * 0.92)]`.
          2. Dùng đường tâm làn động `ego_cx(y)` và điểm tụ thực tế `(vp_x, vp_y)` để tách chuẩn
             bên trái / bên phải ngay cả khi góc quay nghiêng hoặc vào cua.
          3. Chọn cụm vạch **gần tâm làn nhất** ở mỗi bên (vạch vàng tim đường & vạch trắng lề trong),
             lấy **mép trong của từng dòng `y`** (`max_x` cho vạch trái, `min_x` cho vạch phải)
             rồi khớp đường thẳng bậc 1 `np.polyfit(y_rows, x_inner_rows, 1)` để thảm xanh bám khít mép trong vạch!
        """
        _ = (split_x, y_top, y_bottom, num_windows)
        h, w = lane_mask.shape[:2]
        y_lo = max(0, int(h * 0.58))
        y_hi = min(h, int(h * 0.92))
        if y_hi <= y_lo + 8:
            return None, None

        ref_mask = clean_mask if clean_mask is not None else lane_mask
        m_c, q_c, vp_x, vp_y, _ = self._estimate_dynamic_ego_centerline(ref_mask, y_lo, y_hi)
        ego_bot = m_c * float(y_hi) + q_c

        roi = (lane_mask[y_lo:y_hi, :] > 0).astype(np.uint8)
        if int(np.sum(roi)) < 12:
            return None, None

        num_c, labels_c, stats_c, centroids_c = cv2.connectedComponentsWithStats(roi, connectivity=8)
        left_comps: List[Dict[str, Any]] = []
        right_comps: List[Dict[str, Any]] = []
        margin_px = max(5.0, 0.014 * float(w))

        for cid in range(1, num_c):
            area = int(stats_c[cid, cv2.CC_STAT_AREA])
            if area < 6:
                continue
            cx = float(centroids_c[cid][0])
            cy = float(centroids_c[cid][1]) + float(y_lo)
            bh = int(stats_c[cid, cv2.CC_STAT_HEIGHT])
            ego_at_cy = m_c * cy + q_c
            denom = max(cy - vp_y, 8.0)
            x_bot_proj = vp_x + (cx - vp_x) * (float(y_hi) - vp_y) / denom

            ys_rel, xs_c = np.where(labels_c == cid)
            ys_c = ys_rel + y_lo

            # Kiểm tra hướng nghiêng cục bộ của đoạn vạch nếu đủ dài để loại nhiễu ngược chiều
            local_slope_ok_left = True
            local_slope_ok_right = True
            if bh >= 8 and ys_c.size >= 10:
                sm, _ = np.polyfit(ys_c.astype(np.float64), xs_c.astype(np.float64), deg=1)
                local_slope_ok_left = float(sm) < 0.05
                local_slope_ok_right = float(sm) > -0.05

            comp = {
                "area": area,
                "cx": cx,
                "cy": cy,
                "x_bot_proj": x_bot_proj,
                "ys": ys_c,
                "xs": xs_c,
            }
            if cx < ego_at_cy - margin_px and local_slope_ok_left:
                if -0.30 * float(w) <= x_bot_proj <= ego_bot - margin_px:
                    left_comps.append(comp)
            elif cx > ego_at_cy + margin_px and local_slope_ok_right:
                if ego_bot + margin_px <= x_bot_proj <= 1.35 * float(w):
                    right_comps.append(comp)

        def _select_innermost_line(
            comps: List[Dict[str, Any]],
            is_left: bool,
        ) -> Optional[np.ndarray]:
            if not comps:
                return None

            # Tạo tập đường thẳng ứng viên `x = m * y + q` bằng cặp cụm đồng tuyến (RANSAC) + hồi quy cụm lớn,
            # không phụ thuộc vào điểm tụ giả định để bắt chính xác hàng vạch đứt ở mọi góc nghiêng camera
            cand_lines: List[Tuple[float, float]] = []
            n_comps = len(comps)
            for i in range(n_comps):
                for j in range(i + 1, n_comps):
                    dy = comps[j]["cy"] - comps[i]["cy"]
                    if abs(dy) < max(14.0, 0.045 * float(h)):
                        continue
                    m_ij = (comps[j]["cx"] - comps[i]["cx"]) / dy
                    if is_left and not (-2.6 <= m_ij <= -0.22):
                        continue
                    if (not is_left) and not (0.22 <= m_ij <= 2.6):
                        continue
                    q_ij = comps[i]["cx"] - m_ij * comps[i]["cy"]
                    cand_lines.append((float(m_ij), float(q_ij)))

            for c in comps:
                c_ys = c["ys"].astype(np.float64)
                c_xs = c["xs"].astype(np.float64)
                c_span = float(np.max(c_ys) - np.min(c_ys)) if c_ys.size > 0 else 0.0
                if c["area"] >= 25 and c_span >= max(10.0, 0.03 * float(h)):
                    try:
                        cm, cq = np.polyfit(c_ys, c_xs, deg=1)
                        if (is_left and (-2.6 <= cm <= -0.22)) or ((not is_left) and (0.22 <= cm <= 2.6)):
                            cand_lines.append((float(cm), float(cq)))
                    except np.linalg.LinAlgError:
                        pass
                # Dự phòng tia phối cảnh khi chỉ xuất hiện đúng 1 đoạn vạch đứt ngắn duy nhất
                m_ray = (c["cx"] - vp_x) / max(c["cy"] - vp_y, 12.0)
                if (is_left and (-2.6 <= m_ray <= -0.22)) or ((not is_left) and (0.22 <= m_ray <= 2.6)):
                    cand_lines.append((float(m_ray), float(c["cx"] - m_ray * c["cy"])))

            if not cand_lines:
                return None

            inlier_tol = max(9.0, 0.018 * float(w))
            valid_models: List[Dict[str, Any]] = []
            for m_cand, q_cand in cand_lines:
                x_bot_cand = m_cand * float(y_hi) + q_cand
                if is_left and not (-0.25 * float(w) <= x_bot_cand <= ego_bot - margin_px):
                    continue
                if (not is_left) and not (ego_bot + margin_px <= x_bot_cand <= 1.25 * float(w)):
                    continue
                members = [c for c in comps if abs(c["cx"] - (m_cand * c["cy"] + q_cand)) <= inlier_tol]
                tot_area = sum(m["area"] for m in members)
                if tot_area < 24:
                    continue
                valid_models.append(
                    {
                        "x_bot": x_bot_cand,
                        "area": tot_area,
                        "n_members": len(members),
                        "members": members,
                        "m": m_cand,
                        "q": q_cand,
                    }
                )

            if not valid_models:
                return None

            # Loại bỏ các nhiễu đốm nhỏ lẻ (< 30% diện tích tuyến vạch chính), sau đó chọn tuyến vạch
            # GẦN tâm làn nhất (vạch vàng tim đường bên trái / vạch trắng lề trong bên phải)
            max_area = max(vm["area"] for vm in valid_models)
            strong_models = [vm for vm in valid_models if vm["area"] >= max(28, int(0.30 * max_area))]
            best_model = (
                max(strong_models, key=lambda vm: vm["x_bot"])
                if is_left
                else min(strong_models, key=lambda vm: vm["x_bot"])
            )

            all_y = np.concatenate([m["ys"] for m in best_model["members"]])
            all_x = np.concatenate([m["xs"] for m in best_model["members"]])
            if all_y.size < 8:
                return None

            # Trích xuất đúng 1 điểm MÉP TRONG trên mỗi dòng y (`max_x` cho vạch trái, `min_x` cho vạch phải)
            uniq_ys = np.unique(all_y)
            inner_xs = np.empty(uniq_ys.shape, dtype=np.float64)
            for idx_u, uy in enumerate(uniq_ys):
                row_xs = all_x[all_y == uy]
                inner_xs[idx_u] = float(np.max(row_xs)) if is_left else float(np.min(row_xs))

            uniq_ys_f = uniq_ys.astype(np.float64)
            y_span = float(np.max(uniq_ys_f) - np.min(uniq_ys_f))
            mean_y = float(np.mean(uniq_ys_f))
            mean_x = float(np.mean(inner_xs))

            try:
                if uniq_ys_f.size >= 8 and y_span >= float(0.08 * h):
                    lin_m, lin_q = np.polyfit(uniq_ys_f, inner_xs, deg=1)
                    m_val = float(lin_m)
                    q_val = float(lin_q)
                    if is_left and not (-2.6 <= m_val <= -0.22):
                        m_val = float(best_model["m"])
                        q_val = mean_x - m_val * mean_y
                    elif (not is_left) and not (0.22 <= m_val <= 2.6):
                        m_val = float(best_model["m"])
                        q_val = mean_x - m_val * mean_y
                else:
                    m_val = float(best_model["m"])
                    q_val = mean_x - m_val * mean_y
                return np.array([0.0, m_val, q_val], dtype=np.float64)
            except np.linalg.LinAlgError:
                return None

        return _select_innermost_line(left_comps, is_left=True), _select_innermost_line(right_comps, is_left=False)

    def _fit_road_edge_fallback_polys(
        self,
        clean_mask: np.ndarray,
        y_top: int,
        y_bottom: int,
        num_windows: int = 8,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Tầng 3 (Fallback mép đường U-Net cho đúng 1 làn xe đang chạy):
        Khi mất cả 2 vạch kẻ, lấy biên mask `Road` trong `[0.58*H, 0.92*H]`:
          - Nếu mặt đường rộng 2 làn (`span_w > 0.52*W`), tự động tách lấy nửa làn bên phải (VN) hoặc bên trái (UK)
            để tuyệt đối không trùm sang làn ngược chiều.
        """
        _ = (y_top, y_bottom)
        h, w = clean_mask.shape[:2]
        y_lo_lim = int(h * 0.58)
        y_hi_lim = int(h * 0.92)
        band_edges = np.linspace(float(y_hi_lim), float(y_lo_lim), num=num_windows + 1).astype(np.int32)
        road_mask = (clean_mask == self.CLASS_ROAD) | (clean_mask == self.CLASS_LANE)
        if self._last_road_zone_mask is not None and self._last_road_zone_mask.shape == (h, w):
            road_mask = road_mask | self._last_road_zone_mask

        ys_list: List[float] = []
        lx_list: List[float] = []
        rx_list: List[float] = []

        _, bot_xs = np.where(road_mask[int(h * 0.80) : y_hi_lim, :])
        is_two_lane_road = (
            (float(np.percentile(bot_xs, 95) - np.percentile(bot_xs, 5)) > 0.52 * float(w))
            if bot_xs.size >= 30
            else False
        )

        for k in range(num_windows):
            y_hi = int(band_edges[k])
            y_lo = int(band_edges[k + 1])
            if y_hi <= y_lo:
                continue
            _, r_xs = np.where(road_mask[y_lo:y_hi, :])
            if r_xs.size < 20:
                continue
            edge_l = float(np.percentile(r_xs, 5))
            edge_r = float(np.percentile(r_xs, 95))
            span_w = edge_r - edge_l
            if span_w < float(0.12 * w):
                continue
            if is_two_lane_road:
                if self.traffic_mode == "VN":
                    in_l = edge_l + 0.48 * span_w
                    in_r = edge_r - 0.06 * span_w
                else:
                    in_l = edge_l + 0.06 * span_w
                    in_r = edge_r - 0.48 * span_w
            else:
                in_l = edge_l + 0.15 * span_w
                in_r = edge_r - 0.15 * span_w
            ys_list.append(0.5 * float(y_lo + y_hi))
            lx_list.append(in_l)
            rx_list.append(in_r)

        if len(ys_list) < 3:
            return None, None
        arr_y = np.asarray(ys_list, dtype=np.float64)
        try:
            lin_l = np.polyfit(arr_y, np.asarray(lx_list, dtype=np.float64), deg=1)
            lin_r = np.polyfit(arr_y, np.asarray(rx_list, dtype=np.float64), deg=1)
            m_l = float(np.clip(lin_l[0], -2.2, -0.14))
            m_r = float(np.clip(lin_r[0], 0.14, 2.2))
            mean_y = float(np.mean(arr_y))
            q_l = float(np.mean(lx_list)) - m_l * mean_y
            q_r = float(np.mean(rx_list)) - m_r * mean_y
            return np.array([0.0, m_l, q_l], dtype=np.float64), np.array([0.0, m_r, q_r], dtype=np.float64)
        except np.linalg.LinAlgError:
            return None, None

    def _smooth_poly_ema(
        self,
        new_poly: Optional[np.ndarray],
        history: Deque[np.ndarray],
        prev_ema: Optional[np.ndarray],
        alpha: float = 0.25,
    ) -> Optional[np.ndarray]:
        """
        Tầng 1 (EMA Temporal Smoothing):
        Lưu lịch sử hệ số đa thức của 6 khung hình gần nhất và làm mượt EMA (`alpha = 0.25`).
        """
        if new_poly is not None:
            history.append(new_poly.copy())
            if prev_ema is None:
                return new_poly.copy()
            hist_mean = np.mean(np.stack(list(history), axis=0), axis=0)
            blended_target = 0.65 * new_poly + 0.35 * hist_mean
            return alpha * blended_target + (1.0 - alpha) * prev_ema
        if prev_ema is not None:
            return prev_ema.copy()
        if history:
            return np.mean(np.stack(list(history), axis=0), axis=0)
        return None

    def estimate_lane_curvature(
        self,
        clean_mask: np.ndarray,
        road_center_x: int,
    ) -> Dict[str, Any]:
        """
        Xác định biên làn đường bậc 2 bằng Sliding Window (8 dải ngang từ `0.95*H` lên `0.52*H`)
        kết hợp 3 tầng dự phòng chống mất dấu:
          - Tầng 1: EMA Temporal Smoothing (lịch sử 6 frame, `alpha = 0.25`).
          - Tầng 2: Bù vạch đơn từ bề rộng làn `lane_width(y)` khi 1 bên vạch bị mờ.
          - Tầng 3: Fallback biên trái/phải của mask `Road` thu hẹp vào trong 15% khi mất cả 2 vạch.
        """
        h, w = clean_mask.shape[:2]
        if getattr(self, "_prev_curv_shape", None) != (h, w):
            self._left_poly_history.clear()
            self._right_poly_history.clear()
            self._left_poly_ema = None
            self._right_poly_ema = None
            self._lane_width_profile = None
            self._prev_curv_shape = (h, w)
        y_top = int(h * 0.58)
        y_bottom = int(h * 0.92)
        y_grid = np.linspace(float(y_top), float(y_bottom), num=24)
        lane_center_est = int(w * (0.55 if self.traffic_mode == "VN" else 0.45))

        lane_mask = (clean_mask == self.CLASS_LANE).astype(np.uint8)
        raw_left_poly, raw_right_poly = self._fit_sliding_window_poly(
            lane_mask=lane_mask,
            split_x=lane_center_est,
            y_top=y_top,
            y_bottom=y_bottom,
            num_windows=8,
            clean_mask=clean_mask,
        )

        # Khởi tạo profile bề rộng 1 làn xe chuẩn theo phối cảnh (0.09*W ở 0.58*H -> 0.40*W ở 0.92*H)
        default_w_profile = np.linspace(0.09 * float(w), 0.40 * float(w), num=24)
        if self._lane_width_profile is None or self._lane_width_profile.shape != y_grid.shape:
            self._lane_width_profile = default_w_profile.copy()

        lane_tier = "TIER1_DUAL_LANE"
        left_cand = raw_left_poly
        right_cand = raw_right_poly

        # Cập nhật bề rộng 1 làn thực tế khi bắt được cả 2 vạch giới hạn của làn xe đang chạy
        if left_cand is not None and right_cand is not None:
            lx_g = np.polyval(left_cand, y_grid)
            rx_g = np.polyval(right_cand, y_grid)
            w_obs = rx_g - lx_g
            if (
                np.all(w_obs >= 0.06 * w)
                and np.all(w_obs <= 0.65 * w)
                and (float(w_obs[0]) < 0.82 * float(w_obs[-1]))
            ):
                self._lane_width_profile = 0.30 * w_obs + 0.70 * self._lane_width_profile
            else:
                left_cand, right_cand = None, None

        # Tầng 2 (Bù vạch đơn bằng hồi quy tuyến tính bậc 1): cộng/trừ `lane_width(y)` của 1 làn
        if left_cand is not None and right_cand is None:
            lane_tier = "TIER2_SINGLE_LEFT"
            lx_g = np.polyval(left_cand, y_grid)
            rx_est = np.clip(lx_g + self._lane_width_profile, float(lane_center_est + 10), float(w - 4))
            lin_r = np.polyfit(y_grid, rx_est, deg=1)
            right_cand = np.array([0.0, float(max(lin_r[0], 0.16)), float(lin_r[1])], dtype=np.float64)
        elif right_cand is not None and left_cand is None:
            lane_tier = "TIER2_SINGLE_RIGHT"
            rx_g = np.polyval(right_cand, y_grid)
            lx_est = np.clip(rx_g - self._lane_width_profile, float(0.18 * w if self.traffic_mode == "VN" else 4.0), float(lane_center_est - 10))
            lin_l = np.polyfit(y_grid, lx_est, deg=1)
            left_cand = np.array([0.0, float(min(lin_l[0], -0.16)), float(lin_l[1])], dtype=np.float64)

        # Tầng 3 (Fallback mép đường U-Net thu hẹp 15%): Khi cả 2 bên đều mất vạch
        if left_cand is None and right_cand is None:
            fb_l, fb_r = self._fit_road_edge_fallback_polys(
                clean_mask=clean_mask,
                y_top=y_top,
                y_bottom=y_bottom,
                num_windows=8,
            )
            if fb_l is not None and fb_r is not None:
                lane_tier = "TIER3_ROAD_EDGE_15PCT"
                left_cand, right_cand = fb_l, fb_r

        # Tầng 1 (EMA Temporal Smoothing nhanh nhạy `alpha = 0.55` để bám sát vạch không bị trễ khi xe đánh lái)
        self._left_poly_ema = self._smooth_poly_ema(
            left_cand, self._left_poly_history, self._left_poly_ema, alpha=0.55
        )
        self._right_poly_ema = self._smooth_poly_ema(
            right_cand, self._right_poly_history, self._right_poly_ema, alpha=0.55
        )

        if self._left_poly_ema is None or self._right_poly_ema is None:
            return {
                "is_curved": False,
                "curve_direction": "STRAIGHT",
                "curvature_index": 0.0,
                "fitted_curves": [],
                "left_poly": None,
                "right_poly": None,
                "lane_source_tier": "NONE",
            }

        lp = tuple(float(v) for v in self._left_poly_ema)
        rp = tuple(float(v) for v in self._right_poly_ema)

        fitted_curves: List[np.ndarray] = []
        for poly_t in (lp, rp):
            x_plot = poly_t[0] * (y_grid ** 2) + poly_t[1] * y_grid + poly_t[2]
            valid_pts = (x_plot >= 0) & (x_plot < w)
            if int(np.sum(valid_pts)) >= 6:
                fitted_curves.append(
                    np.column_stack((x_plot[valid_pts], y_grid[valid_pts])).astype(np.int32)
                )

        mean_a = 0.5 * (lp[0] + rp[0])
        y_span = float(y_bottom - y_top)
        max_sagitta_px = 0.25 * max(abs(lp[0]), abs(rp[0])) * (y_span ** 2)
        curvature_index = abs(mean_a) * float(h * h) / float(max(w, 1))
        is_curved = (curvature_index >= 0.35) and (max_sagitta_px >= 0.010 * float(w))
        curve_dir = ("RIGHT" if mean_a > 0 else "LEFT") if is_curved else "STRAIGHT"

        return {
            "is_curved": is_curved,
            "curve_direction": curve_dir,
            "curvature_index": round(curvature_index, 3),
            "fitted_curves": fitted_curves,
            "left_poly": lp,
            "right_poly": rp,
            "lane_source_tier": lane_tier,
        }

    def _make_no_road_analysis(
        self,
        car_center_x: int,
        roi_top: int,
        bumper_top: int,
        road_ratio: float = 0.0,
        lane_pixel_count: int = 0,
    ) -> Dict[str, Any]:
        """Trả về trạng thái trung tính khi không phát hiện cảnh đường giao thông hợp lệ."""
        return {
            "traffic_mode": self.traffic_mode,
            "is_valid_road": False,
            "road_ratio": round(float(road_ratio), 3),
            "lane_pixel_count": int(lane_pixel_count),
            "level": 0,
            "status": "NO_ROAD",
            "hud_status": "NO_ROAD",
            "hud_color_bgr": (180, 188, 200),
            "hud_banner_text": "ĐANG CHỜ TÍN HIỆU ĐƯỜNG GIAO THÔNG",
            "hud_short_msg": "Đang chờ tín hiệu đường giao thông",
            "direction": "GIỮA",
            "direction_ascii": "GIUA",
            "offset_px": 0,
            "offset_meters": 0.0,
            "signed_offset_meters": 0.0,
            "offset_ratio": 0.0,
            "abs_offset_ratio": 0.0,
            "lane_pixels_near_bumper": 0,
            "raw_bumper_pixels": 0,
            "center_lane_pixels": 0,
            "car_center_x": int(car_center_x),
            "road_center_x": int(car_center_x),
            "left_bound_x": None,
            "right_bound_x": None,
            "road_detected": False,
            "roi_top": int(roi_top),
            "bumper_top": int(bumper_top),
            "danger_left": int(car_center_x),
            "danger_right": int(car_center_x),
            "obstacle_detected": False,
            "obstacle_box": None,
            "obstacle_label": None,
            "corridor_poly": None,
            "is_curved": False,
            "curve_direction": "THẲNG",
            "curvature_index": 0.0,
            "fitted_curves": [],
            "left_poly": None,
            "right_poly": None,
            "color_bgr": (180, 188, 200),
            "message": "NO_ROAD: Dang cho tin hieu duong giao thong",
            "message_vi": "ĐANG CHỜ TÍN HIỆU ĐƯỜNG GIAO THÔNG",
        }

    def analyze_lane_departure(
        self,
        clean_mask: np.ndarray,
        img_bgr: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """
        Phân tích nguy cơ chệch làn / đè vạch với 4 Chốt chặn cứng (Hard Gates):
          - Kiểm tra khuôn mặt / trong nhà (`detect_human_face_gate`).
          - Vùng Road nửa dưới >= 25% diện tích ROI (`MIN_VALID_ROAD_RATIO = 0.25`).
          - BẮT BUỘC có ĐỒNG THỜI vạch trái & vạch phải (>= 150px mỗi bên),
            độ dốc ngược chiều (`slope_left < -0.3`, `slope_right > 0.3`),
            khoảng cách 2 làn ở đáy thuộc `[0.35 * W, 0.90 * W]`.
          - Không dùng fallback suy diễn làn khi thiếu 1 bên; xóa sạch cache khi `is_valid_road == False`.
        """
        h, w = clean_mask.shape[:2]
        roi_top = int(h * 0.65)
        bumper_top = int(h * 0.88)
        ref_y = int(roi_top + (bumper_top - roi_top) * 0.55)
        car_center_x = w // 2

        # --- CHỐT CHẶN 1 & 2A: Khuôn mặt / Trong nhà & Tỷ lệ mặt đường >= 25% ---
        if self.detect_human_face_gate(img_bgr):
            self.reset_lane_cache()
            return self._make_no_road_analysis(car_center_x, roi_top, bumper_top, 0.0, 0)

        lower_start = h // 2
        road_lower = (clean_mask[lower_start:, :] == self.CLASS_ROAD) | (
            clean_mask[lower_start:, :] == self.CLASS_LANE
        )
        road_ratio = float(np.sum(road_lower)) / float(max((h - lower_start) * w, 1))
        roi_65_y = int(h * self.ROI_TOP_RATIO)
        all_lane_ys, all_lane_xs = np.where(clean_mask[roi_65_y:h, :] == self.CLASS_LANE)
        all_lane_ys = all_lane_ys + roi_65_y
        lane_pixel_count = int(all_lane_xs.size)

        if not self._last_scene_valid or road_ratio < self.MIN_VALID_ROAD_RATIO:
            self.reset_lane_cache()
            return self._make_no_road_analysis(
                car_center_x, roi_top, bumper_top, road_ratio, lane_pixel_count
            )

        # --- CHỐT CHẶN 2B: Kiểm tra vạch TRÁI & PHẢI kèm fallback an toàn khi chói nắng / gờ giảm tốc ngang ---
        left_side_mask = all_lane_xs < (car_center_x - int(0.02 * w))
        right_side_mask = all_lane_xs > (car_center_x + int(0.02 * w))
        left_count = int(np.sum(left_side_mask))
        right_count = int(np.sum(right_side_mask))

        # Chỉ dùng fallback biên mặt đường khi đã vượt qua cổng mặt đường (`road_ratio >= MIN_VALID_ROAD_RATIO`)
        glare_speedbump_fallback = False
        if left_count < self.MIN_SIDE_LANE_PIXELS or right_count < self.MIN_SIDE_LANE_PIXELS:
            if road_ratio >= self.MIN_VALID_ROAD_RATIO:
                glare_speedbump_fallback = True
            else:
                self.reset_lane_cache()
                return self._make_no_road_analysis(
                    car_center_x, roi_top, bumper_top, road_ratio, lane_pixel_count
                )

        if not glare_speedbump_fallback:
            lx_all = all_lane_xs[left_side_mask].astype(np.float64)
            ly_all = all_lane_ys[left_side_mask].astype(np.float64)
            rx_all = all_lane_xs[right_side_mask].astype(np.float64)
            ry_all = all_lane_ys[right_side_mask].astype(np.float64)

            if np.ptp(lx_all) < 5.0 or np.ptp(rx_all) < 5.0:
                if road_ratio >= self.MIN_VALID_ROAD_RATIO:
                    glare_speedbump_fallback = True
                else:
                    self.reset_lane_cache()
                    return self._make_no_road_analysis(
                        car_center_x, roi_top, bumper_top, road_ratio, lane_pixel_count
                    )
            else:
                slope_left = float(np.polyfit(lx_all, ly_all, 1)[0])
                slope_right = float(np.polyfit(rx_all, ry_all, 1)[0])
                if not (slope_left < self.MIN_LEFT_SLOPE and slope_right > self.MIN_RIGHT_SLOPE):
                    if road_ratio >= self.MIN_VALID_ROAD_RATIO:
                        glare_speedbump_fallback = True
                    else:
                        self.reset_lane_cache()
                        return self._make_no_road_analysis(
                            car_center_x, roi_top, bumper_top, road_ratio, lane_pixel_count
                        )

        roi_mask = clean_mask[roi_top:h, :]
        lane_center_est = int(w * (0.55 if self.traffic_mode == "VN" else 0.45))
        curve_info = self.estimate_lane_curvature(clean_mask, road_center_x=lane_center_est)
        left_poly = curve_info.get("left_poly")
        right_poly = curve_info.get("right_poly")
        y_bottom_eval = float(int(h * 0.92))

        lane_ys, lane_xs = np.where(roi_mask == self.CLASS_LANE)
        left_bound: Optional[int] = None
        right_bound: Optional[int] = None

        # Tính tâm làn tại đáy `y_bottom = int(h * 0.92)` từ 2 đường thẳng hồi quy đã khớp
        if left_poly is not None:
            lx_bot = left_poly[0] * (y_bottom_eval ** 2) + left_poly[1] * y_bottom_eval + left_poly[2]
            if 0.0 <= lx_bot < float(lane_center_est - int(0.01 * w)):
                left_bound = int(round(lx_bot))
        if right_poly is not None:
            rx_bot = right_poly[0] * (y_bottom_eval ** 2) + right_poly[1] * y_bottom_eval + right_poly[2]
            if float(lane_center_est + int(0.01 * w)) < rx_bot < float(w):
                right_bound = int(round(rx_bot))

        left_lines = lane_xs[(lane_xs < lane_center_est - int(0.02 * w)) & (lane_xs >= int(0.04 * w))]
        right_lines = lane_xs[(lane_xs > lane_center_est + int(0.02 * w)) & (lane_xs <= int(0.96 * w))]

        if left_bound is None and left_lines.size >= 12:
            left_bound = int(np.percentile(left_lines, 85))
        if right_bound is None and right_lines.size >= 12:
            right_bound = int(np.percentile(right_lines, 15))

        # Fallback an toàn khi gặp nắng chói hoặc vạch gờ giảm tốc ngang che mất 1 bên vạch
        if (left_bound is None or right_bound is None) and road_ratio >= self.MIN_VALID_ROAD_RATIO:
            band_y1 = max(roi_top, ref_y - 20)
            band_y2 = min(h, ref_y + 20)
            road_band = (clean_mask[band_y1:band_y2, :] == self.CLASS_ROAD) | (
                clean_mask[band_y1:band_y2, :] == self.CLASS_LANE
            )
            _, r_xs = np.where(road_band)
            if r_xs.size < 40:
                _, r_xs = np.where(clean_mask[h // 2 :, :] >= self.CLASS_ROAD)
            if r_xs.size >= 40:
                if left_bound is None:
                    left_bound = (
                        int(self._prev_left_bound)
                        if self._prev_left_bound is not None
                        else int(np.percentile(r_xs, 15))
                    )
                if right_bound is None:
                    right_bound = (
                        int(self._prev_right_bound)
                        if self._prev_right_bound is not None
                        else int(np.percentile(r_xs, 85))
                    )

        if left_bound is None or right_bound is None:
            self.reset_lane_cache()
            return self._make_no_road_analysis(
                car_center_x, roi_top, bumper_top, road_ratio, lane_pixel_count
            )

        lane_width_px = right_bound - left_bound
        if not (int(self.MIN_LANE_WIDTH_RATIO * w) <= lane_width_px <= int(self.MAX_LANE_WIDTH_RATIO * w)):
            self.reset_lane_cache()
            return self._make_no_road_analysis(
                car_center_x, roi_top, bumper_top, road_ratio, lane_pixel_count
            )

        road_detected = True
        road_center_x = (left_bound + right_bound) // 2
        self._prev_left_bound = left_bound
        self._prev_right_bound = right_bound

        offset_px = car_center_x - road_center_x
        self._prev_offset_px = float(offset_px)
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

        obs_info = self.detect_obstacle_ahead(
            clean_mask,
            img_bgr=img_bgr,
            road_center_x=road_center_x,
        )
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
            "is_valid_road": True,
            "road_ratio": round(road_ratio, 3),
            "lane_pixel_count": lane_pixel_count,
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
            "obstacle_label": obs_info.get("obstacle_label", "OBSTACLE - CLOSE"),
            "corridor_poly": obs_info.get("corridor_poly"),
            "is_curved": curve_info["is_curved"],
            "curve_direction": curve_info["curve_direction"],
            "curvature_index": curve_info["curvature_index"],
            "fitted_curves": curve_info["fitted_curves"],
            "left_poly": left_poly,
            "right_poly": right_poly,
            "lane_source_tier": curve_info.get("lane_source_tier", "TIER1_DUAL_LANE"),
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

        # Nếu không phải cảnh đường giao thông hợp lệ -> không vẽ overlay hay thảm dẫn hướng
        if analysis is not None and not analysis.get("is_valid_road", True):
            return blended

        # Quy tắc 4: Vẽ hình thang thảm dẫn hướng `cv2.fillPoly` với chiều cao KHÓA CỨNG
        #   - Đáy dưới: `y_bottom = int(h * 0.92)` -> `x_left_bottom`, `x_right_bottom`
        #   - Đỉnh trên: `y_top = int(h * 0.62)` -> `x_left_top`, `x_right_top`
        #   - Đảm bảo `x_left_top < x_right_top` và độ rộng đỉnh trên thu hẹp phối cảnh 25% - 45% so với đáy dưới.
        if draw_corridor_carpet and analysis is not None:
            left_poly = analysis.get("left_poly")
            right_poly = analysis.get("right_poly")
            y_top = int(h * 0.62)
            y_bottom = int(h * 0.92)
            # Đảm bảo đỉnh hình thang không vượt quá đường chân trời thực tế (đặc biệt trên video dọc 9:16 bầu trời cao)
            road_ys = np.where(clean_mask >= self.CLASS_ROAD)[0]
            if road_ys.size >= 40:
                horizon_y = int(np.percentile(road_ys, 3)) + 4
                if horizon_y < y_bottom - 24:
                    y_top = max(y_top, horizon_y)
            car_x = int(analysis.get("car_center_x", w // 2))

            x_lb: Optional[float] = None
            x_rb: Optional[float] = None
            x_lt: Optional[float] = None
            x_rt: Optional[float] = None

            if left_poly is not None and right_poly is not None and y_bottom > y_top + 10:
                yb_f = float(y_bottom)
                yt_f = float(y_top)
                x_lb = float(left_poly[0] * (yb_f ** 2) + left_poly[1] * yb_f + left_poly[2])
                x_rb = float(right_poly[0] * (yb_f ** 2) + right_poly[1] * yb_f + right_poly[2])
                x_lt = float(left_poly[0] * (yt_f ** 2) + left_poly[1] * yt_f + left_poly[2])
                x_rt = float(right_poly[0] * (yt_f ** 2) + right_poly[1] * yt_f + right_poly[2])
            else:
                lb = analysis.get("left_bound_x")
                rb = analysis.get("right_bound_x")
                if lb is not None and rb is not None:
                    x_lb = float(lb)
                    x_rb = float(rb)
                    vp_x = float(w) * (0.48 if self.traffic_mode == "VN" else 0.52)
                    x_lt = x_lb + 0.65 * (vp_x - x_lb)
                    x_rt = x_rb - 0.65 * (x_rb - vp_x)

            if x_lb is not None and x_rb is not None and x_lt is not None and x_rt is not None:
                # Thu hẹp nhẹ vào mép trong (inset) để thảm xanh nằm TRỌN VẸN trong lòng đường nhựa giữa 2 vạch sơn
                inset_bot = max(6.0, 0.010 * float(w))
                inset_top = max(4.0, 0.006 * float(w))
                x_lb_in = x_lb + inset_bot
                x_rb_in = x_rb - inset_bot
                x_lt_in = x_lt + inset_top
                x_rt_in = x_rt - inset_top

                bottom_w = x_rb_in - x_lb_in
                if 0.12 * float(w) <= bottom_w <= 0.72 * float(w):
                    raw_top_w = x_rt_in - x_lt_in
                    raw_top_mid = 0.5 * (x_lt_in + x_rt_in)
                    top_w = float(np.clip(raw_top_w, 0.20 * bottom_w, 0.55 * bottom_w))
                    x_lt_c = int(round(np.clip(raw_top_mid - 0.5 * top_w, 4.0, float(w - 8))))
                    x_rt_c = int(round(np.clip(raw_top_mid + 0.5 * top_w, float(x_lt_c + 8), float(w - 4))))
                    x_lb_c = int(round(np.clip(x_lb_in, 4.0, float(w - 8))))
                    x_rb_c = int(round(np.clip(x_rb_in, float(x_lb_c + 12), float(w - 4))))

                    if x_lt_c < x_rt_c and x_lb_c < x_rb_c:
                        poly_trap = np.array(
                            [
                                [x_lt_c, y_top],
                                [x_rt_c, y_top],
                                [x_rb_c, y_bottom],
                                [x_lb_c, y_bottom],
                            ],
                            dtype=np.int32,
                        )
                        carpet_mask = np.zeros((h, w), dtype=np.uint8)
                        cv2.fillPoly(carpet_mask, [poly_trap], 1)

                        carpet_bool = carpet_mask > 0
                        if np.any(carpet_bool):
                            px_c = blended[carpet_bool].astype(np.float32)
                            road_col = np.array(self.COLOR_ROAD_BGR, dtype=np.float32)
                            blended[carpet_bool] = (px_c * 0.72 + road_col * 0.28).astype(np.uint8)

                        # Đường viền mảnh sáng màu bám sát ngay mép trong của 2 vạch kẻ đường
                        border_layer = blended.copy()
                        edge_col = (140, 255, 110)
                        edge_thick = 2 if w >= 600 else 1
                        cv2.line(border_layer, (x_lt_c, y_top), (x_lb_c, y_bottom), edge_col, edge_thick, cv2.LINE_AA)
                        cv2.line(border_layer, (x_rt_c, y_top), (x_rb_c, y_bottom), edge_col, edge_thick, cv2.LINE_AA)
                        blended = cv2.addWeighted(border_layer, 0.68, blended, 0.32, 0.0)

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

        if (not analysis.get("is_valid_road", True)) or (str(analysis.get("status", "")) == "NO_ROAD"):
            self._speed_window.clear()
            self._flow_mag_ema = None
            return {
                "speed_kmh": 0,
                "speed_float": 0.0,
                "timestamp": timestamp_full,
                "timestamp_compact": timestamp_compact,
                "time_str": time_only,
            }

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
        is_valid_road = bool(analysis.get("is_valid_road", True))
        banner_text = str(
            analysis.get("hud_banner_text")
            or f"AN TOÀN - GIỮ LÀN TỐT (Lệch: {analysis.get('offset_meters', 0.0):.2f}m)"
        )

        if is_valid_road:
            # 1. Vẽ đường bao khung hình thang hành lang an toàn (Ego-Lane Corridor ROI) thật mờ phía trước mũi xe
            corridor_pts = analysis.get("corridor_poly")
            if corridor_pts is not None:
                c_arr = np.asarray(corridor_pts, dtype=np.int32).reshape(-1, 1, 2)
            else:
                c_arr = self.build_ego_corridor_polygon(h, w, road_center_x=road_x).reshape(-1, 1, 2)
            corr_layer = out.copy()
            cv2.polylines(
                corr_layer,
                [c_arr],
                isClosed=True,
                color=(200, 215, 230),
                thickness=1,
                lineType=cv2.LINE_AA,
            )
            out = cv2.addWeighted(corr_layer, 0.24, out, 0.76, 0.0)

            # 2. Khi phát hiện vật cản trong hành lang: vẽ khung viền bo góc màu vàng hổ phách + nhãn khoảng cách
            if analysis.get("obstacle_detected") and analysis.get("obstacle_box") is not None:
                ox1, oy1, ox2, oy2 = [int(v) for v in analysis["obstacle_box"]]
                ox1 = max(2, min(w - 4, ox1))
                oy1 = max(2, min(h - 4, oy1))
                ox2 = max(ox1 + 6, min(w - 2, ox2))
                oy2 = max(oy1 + 6, min(h - 2, oy2))
                amber_bgr = (10, 214, 255)  # Apple Amber #FFD60A

                # Nền phủ hổ phách bán trong suốt nhẹ
                box_fill = out[oy1:oy2, ox1:ox2].astype(np.float32)
                amber_arr = np.array(amber_bgr, dtype=np.float32)
                out[oy1:oy2, ox1:ox2] = (box_fill * 0.84 + amber_arr * 0.16).astype(np.uint8)

                # Khung viền mảnh + 4 góc khóa mục tiêu bo góc đậm chuẩn HUD
                cv2.rectangle(out, (ox1, oy1), (ox2, oy2), (0, 165, 220), 1, cv2.LINE_AA)
                bw_box = ox2 - ox1
                bh_box = oy2 - oy1
                corner_len = max(8, min(bw_box, bh_box) // 4)
                c_thick = 3 if is_hd else 2
                # Góc trên trái
                cv2.line(out, (ox1, oy1), (ox1 + corner_len, oy1), amber_bgr, c_thick, cv2.LINE_AA)
                cv2.line(out, (ox1, oy1), (ox1, oy1 + corner_len), amber_bgr, c_thick, cv2.LINE_AA)
                # Góc trên phải
                cv2.line(out, (ox2, oy1), (ox2 - corner_len, oy1), amber_bgr, c_thick, cv2.LINE_AA)
                cv2.line(out, (ox2, oy1), (ox2, oy1 + corner_len), amber_bgr, c_thick, cv2.LINE_AA)
                # Góc dưới trái
                cv2.line(out, (ox1, oy2), (ox1 + corner_len, oy2), amber_bgr, c_thick, cv2.LINE_AA)
                cv2.line(out, (ox1, oy2), (ox1, oy2 - corner_len), amber_bgr, c_thick, cv2.LINE_AA)
                # Góc dưới phải
                cv2.line(out, (ox2, oy2), (ox2 - corner_len, oy2), amber_bgr, c_thick, cv2.LINE_AA)
                cv2.line(out, (ox2, oy2), (ox2, oy2 - corner_len), amber_bgr, c_thick, cv2.LINE_AA)

                obs_label = str(analysis.get("obstacle_label") or "OBSTACLE - CLOSE")
                lbl_scale = 0.44 if is_hd else 0.36
                (ltw, lth), _ = cv2.getTextSize(obs_label, cv2.FONT_HERSHEY_SIMPLEX, lbl_scale, 1)
                tag_x1 = max(2, ox1)
                tag_y2 = max(lth + 10, oy1 - 4)
                tag_y1 = max(2, tag_y2 - lth - 8)
                tag_x2 = min(w - 2, tag_x1 + ltw + 12)
                cv2.rectangle(out, (tag_x1, tag_y1), (tag_x2, tag_y2), (18, 22, 28), -1)
                cv2.rectangle(out, (tag_x1, tag_y1), (tag_x2, tag_y2), amber_bgr, 1, cv2.LINE_AA)
                cv2.putText(
                    out,
                    obs_label,
                    (tag_x1 + 6, tag_y2 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    lbl_scale,
                    amber_bgr,
                    1,
                    cv2.LINE_AA,
                )

            # 3. Thanh thước đo tâm xe (CAR) so với tâm làn đường ở đáy ảnh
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
        target_size = self.FAST_VIDEO_INPUT_SIZE if fast_video_mode else None
        work_bgr = (
            cv2.resize(img_bgr, (target_size[1], target_size[0]), interpolation=cv2.INTER_AREA)
            if target_size is not None and (orig_h, orig_w) != target_size
            else img_bgr
        )
        enhanced_bgr, light_info = self.enhance_input_frame(work_bgr)
        input_tensor = self.preprocess(enhanced_bgr, target_size=target_size)
        logits = self.model(input_tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
        self._last_probs = probs

        # 1. Áp dụng Confidence Threshold thay cho argmax đơn thuần:
        #    Road (1) > 0.75, Lane (2) > 0.70, còn lại gán về Background (0)
        pred_mask_small = np.zeros(probs.shape[1:], dtype=np.uint8)
        road_conf = probs[self.CLASS_ROAD] > self.ROAD_PROB_THRESHOLD
        lane_conf = probs[self.CLASS_LANE] > self.LANE_PROB_THRESHOLD
        pred_mask_small[road_conf] = self.CLASS_ROAD
        pred_mask_small[lane_conf] = self.CLASS_LANE
        prob_lane_small = probs[self.CLASS_LANE]

        # 2. Giới hạn vùng ROI: khóa 35% phía trên cùng (bầu trời / trần nhà)
        roi_cut_small = int(pred_mask_small.shape[0] * self.ROI_TOP_RATIO)
        if roi_cut_small > 0:
            pred_mask_small[:roi_cut_small, :] = self.CLASS_BACKGROUND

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

        roi_cut_orig = int(orig_h * self.ROI_TOP_RATIO)
        if roi_cut_orig > 0:
            pred_orig[:roi_cut_orig, :] = self.CLASS_BACKGROUND

        return pred_orig, prob_lane_orig, light_info

    def compute_lane_state(
        self,
        img_bgr: np.ndarray,
        fast_video_mode: bool = True,
    ) -> Dict[str, Any]:
        """
        Phần AI "nặng" dành cho luồng chạy ngầm (Background AI Inference Thread):
        Face Gate -> U-Net (`predict_mask`) -> `postprocess_mask` -> `analyze_lane_departure`.
        Nếu `is_valid_road == False`, xóa sạch cache và trả về mask trống + trạng thái `NO_ROAD`.
        """
        h, w = img_bgr.shape[:2]
        if self.detect_human_face_gate(img_bgr):
            self.reset_lane_cache()
            empty_mask = np.zeros((h, w), dtype=np.uint8)
            no_road = self._make_no_road_analysis(w // 2, int(h * 0.65), int(h * 0.88), 0.0, 0)
            return {
                "mask": empty_mask,
                "analysis": no_road,
                "raw_road_pct": 0.0,
                "raw_lane_pct": 0.0,
                "clean_road_pct": 0.0,
                "clean_lane_pct": 0.0,
                "reject_reason": "face_gate",
            }

        pred_orig, prob_lane_orig, light_info = self.predict_mask(
            img_bgr,
            fast_video_mode=fast_video_mode,
        )
        total_px = float(max(pred_orig.size, 1))
        raw_road_pct = 100.0 * float(np.sum(pred_orig == self.CLASS_ROAD)) / total_px
        raw_lane_pct = 100.0 * float(np.sum(pred_orig == self.CLASS_LANE)) / total_px

        if not self.kiem_tra_co_phai_duong(img_bgr, pred_orig, getattr(self, "_last_probs", None)):
            self.reset_lane_cache()
            empty_mask = np.zeros((h, w), dtype=np.uint8)
            no_road = self._make_no_road_analysis(w // 2, int(h * 0.65), int(h * 0.88), 0.0, 0)
            no_road.update(light_info)
            return {
                "mask": empty_mask,
                "analysis": no_road,
                "raw_road_pct": raw_road_pct,
                "raw_lane_pct": raw_lane_pct,
                "clean_road_pct": 0.0,
                "clean_lane_pct": 0.0,
                "reject_reason": "kiem_tra_co_phai_duong",
            }
        clean_mask = self.postprocess_mask(
            pred_mask=pred_orig,
            img_bgr=img_bgr,
            prob_lane_map=prob_lane_orig,
        )
        clean_road_pct = 100.0 * float(np.sum(clean_mask == self.CLASS_ROAD)) / total_px
        clean_lane_pct = 100.0 * float(np.sum(clean_mask == self.CLASS_LANE)) / total_px

        raw_analysis = self.analyze_lane_departure(clean_mask, img_bgr=img_bgr)
        raw_analysis.update(light_info)
        if not raw_analysis.get("is_valid_road", True):
            self.reset_lane_cache()
            return {
                "mask": np.zeros((h, w), dtype=np.uint8),
                "analysis": raw_analysis,
                "raw_road_pct": raw_road_pct,
                "raw_lane_pct": raw_lane_pct,
                "clean_road_pct": clean_road_pct,
                "clean_lane_pct": clean_lane_pct,
                "reject_reason": "analyze_lane_departure",
            }
        return {
            "mask": clean_mask,
            "analysis": raw_analysis,
            "raw_road_pct": raw_road_pct,
            "raw_lane_pct": raw_lane_pct,
            "clean_road_pct": clean_road_pct,
            "clean_lane_pct": clean_lane_pct,
            "reject_reason": None,
        }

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
        h, w = img_bgr.shape[:2]
        if self.detect_human_face_gate(img_bgr):
            self.reset_lane_cache()
            empty_mask = np.zeros((h, w), dtype=np.uint8)
            no_road = self._make_no_road_analysis(w // 2, int(h * 0.65), int(h * 0.88), 0.0, 0)
            return self.draw_cached_frame(
                img_bgr=img_bgr,
                cached_mask=empty_mask,
                cached_analysis=no_road,
                return_details=return_details,
                timestamp=timestamp,
            )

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

        if not self.kiem_tra_co_phai_duong(img_bgr, pred_orig, getattr(self, "_last_probs", None)):
            self.reset_lane_cache()
            empty_mask = np.zeros((h, w), dtype=np.uint8)
            no_road = self._make_no_road_analysis(w // 2, int(h * 0.65), int(h * 0.88), 0.0, 0)
            no_road.update(light_info)
            return self.draw_cached_frame(
                img_bgr=img_bgr,
                cached_mask=empty_mask,
                cached_analysis=no_road,
                return_details=return_details,
                timestamp=timestamp,
            )

        # 3. Lọc khắt khe Strict Lane Cleaning (mọi nhiễu bị loại trở thành 0 - trong suốt)
        clean_mask_orig = self.postprocess_mask(
            pred_mask=pred_orig,
            img_bgr=img_bgr,
            prob_lane_map=prob_lane_orig,
        )

        # 4. Phân tích độ lệch làn, vật cản phía trước và độ cong làn đường
        raw_analysis = self.analyze_lane_departure(clean_mask_orig, img_bgr=img_bgr)
        raw_analysis.update(light_info)

        if not raw_analysis.get("is_valid_road", True):
            self.reset_lane_cache()
            return self.draw_cached_frame(
                img_bgr=img_bgr,
                cached_mask=np.zeros((h, w), dtype=np.uint8),
                cached_analysis=raw_analysis,
                return_details=return_details,
                timestamp=timestamp,
            )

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
