"""
Ứng dụng Giao diện Web App (app.py - Minimalist Dashboard):
Hệ thống Phân đoạn Mặt đường, Vạch kẻ đường (U-Net) & Cảnh báo Chệch làn đường (ADAS).

Tối ưu trình chiếu thuyết trình (Minimalist) & tương thích 100% DevTunnels (không phụ thuộc
module JS động như Metric.js / ImageList.js).

Chạy ứng dụng bằng lệnh:
    python -m streamlit run app.py
"""

import base64
from datetime import datetime
import hashlib
import importlib
import io
import json
import os
import threading
import time
import traceback
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image
import streamlit as st
import torch

import src.lane_warning as lane_warning_module
from src.lane_warning import LaneWarningSystem, imread_unicode


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_PATH = os.path.join(BASE_DIR, "weights", "best_unet_camvid.pth")
VAL_DIR = os.path.join(BASE_DIR, "data", "CamVid", "val")
DEFAULT_VIDEO_PATH = os.path.join(BASE_DIR, "cam_oto.mp4")
VN_EXP_DIR = os.path.join(BASE_DIR, "outputs", "week7_vn_experiment")
VN_VIDEO_PATH = os.path.join(VN_EXP_DIR, "demo_lane_warning.mp4")
STREAM_CACHE_DIR = os.path.join(VN_EXP_DIR, "_stream_uploads")
AUDIO_ASSETS_DIR = os.path.join(BASE_DIR, "assets", "audio")
DANGER_AUDIO_PATH = os.path.join(AUDIO_ASSETS_DIR, "danger_lane.mp3")
WARNING_AUDIO_PATH = os.path.join(AUDIO_ASSETS_DIR, "warning_obstacle.mp3")
ALERT_COOLDOWN: float = 4.5
VN_SUMMARY_PATH = os.path.join(VN_EXP_DIR, "warning_summary.json")
STREAM_TARGET_HEIGHT: int = 480
STREAM_TARGET_SIZE: Tuple[int, int] = (854, 480)
STREAM_JPEG_QUALITY: int = 65
TRAINING_CURVES_PATH = os.path.join(BASE_DIR, "outputs", "week8_final_report", "training_curves.png")


st.set_page_config(
    page_title="Cảnh báo Chệch làn đường - Minimalist ADAS",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)


MODEL_CACHE_VERSION = "async_worker_v17"
AI_FRAME_SKIP: int = 3
ENABLE_STREAM_DIAG_LOG: bool = True


@st.cache_resource
def get_lane_warning_system(
    weights_path: str,
    cache_version: str = MODEL_CACHE_VERSION,
) -> LaneWarningSystem:
    """
    Khởi tạo và cache mô hình U-Net 1 lần duy nhất.
    `cache_version` (KHÔNG có dấu `_` nên được tính vào khóa cache) buộc Streamlit tạo lại đối tượng
    khi mã nguồn `LaneWarningSystem` thay đổi, tránh lỗi đối tượng cũ thiếu phương thức mới
    (nguyên nhân gốc của `AttributeError: ... no attribute 'predict_mask'`).
    """
    _ = cache_version
    if not torch.cuda.is_available():
        try:
            torch.set_num_threads(max(2, os.cpu_count() or 4))
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
    if not hasattr(lane_warning_module.LaneWarningSystem, "compute_lane_state"):
        importlib.reload(lane_warning_module)
    return lane_warning_module.LaneWarningSystem(weights_path=weights_path, traffic_mode="VN")


def image_to_base64(img: Union[np.ndarray, Image.Image, str]) -> Tuple[str, str]:
    """Chuyển ảnh (numpy RGB, PIL Image hoặc path) sang Base64 PNG cho thẻ <img>."""
    if isinstance(img, str):
        ext = os.path.splitext(img)[1].lower()
        mime = "image/jpeg" if ext in (".jpg", ".jpeg") else "image/png"
        with open(img, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8"), mime
    pil_img = Image.fromarray(img) if isinstance(img, np.ndarray) else img
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8"), "image/png"


def frame_bgr_to_base64_jpeg(frame_bgr: np.ndarray, quality: int = STREAM_JPEG_QUALITY) -> str:
    """Nén nhanh frame BGR sang Base64 JPEG (mặc định JPEG 65% để giảm 50% dung lượng truyền tải)."""
    ok, buf = cv2.imencode(
        ".jpg",
        frame_bgr,
        [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)],
    )
    if ok:
        return base64.b64encode(buf.tobytes()).decode("ascii")
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    b64, _ = image_to_base64(rgb)
    return b64


def inject_apple_carplay_css(is_spotlight: bool = False) -> None:
    """
    Hệ thống nền & Phông chữ chuẩn Apple (Apple CarPlay / Dynamic Island / macOS Spotlight):
      - Nền tổng thể màu tối sâu `#0B0F17`, bộ phông `-apple-system, BlinkMacSystemFont, "SF Pro Display", "Segoe UI", sans-serif`.
      - Chỉ số số học dùng `font-variant-numeric: tabular-nums`.
      - Ẩn toàn bộ thanh công cụ mặc định của Streamlit (`header[data-testid="stHeader"]`, `#MainMenu`, `footer`, sidebar).
      - Không dùng `@keyframes` lặp vô hạn, giới hạn `backdrop-filter: blur(10px)` để tối ưu CPU/RAM.
    """
    layout_rules = (
        ".block-container{max-width:580px !important;padding-top:2.2rem !important;padding-bottom:2rem !important;margin:0 auto !important;}"
        "[data-testid='stVerticalBlockBorderWrapper']{background:rgba(28,28,32,0.78) !important;backdrop-filter:blur(10px) !important;-webkit-backdrop-filter:blur(10px) !important;border:1px solid rgba(255,255,255,0.14) !important;border-radius:20px !important;box-shadow:0 24px 48px rgba(0,0,0,0.55) !important;padding:24px 26px !important;}"
        if is_spotlight
        else ".block-container{max-width:1280px !important;padding-top:0.45rem !important;padding-bottom:0.35rem !important;padding-left:1rem !important;padding-right:1rem !important;margin:0 auto !important;}"
    )
    css = (
        "<style>"
        "html,body,[data-testid='stAppViewContainer'],[data-testid='stApp']{background-color:#0B0F17 !important;color:#F5F5F7 !important;font-family:-apple-system,BlinkMacSystemFont,'SF Pro Display','Segoe UI',sans-serif !important;}"
        "header[data-testid='stHeader'],#MainMenu,footer,[data-testid='stToolbar'],[data-testid='stDecoration'],section[data-testid='stSidebar'],[data-testid='collapsedControl']{display:none !important;}"
        f"{layout_rules}"
        ".tabular-num{font-variant-numeric:tabular-nums !important;font-feature-settings:'tnum' 1 !important;}"
        ".stButton>button[kind='primary']{background:#0A84FF !important;color:#FFFFFF !important;border:none !important;border-radius:999px !important;height:46px !important;font-weight:600 !important;font-size:0.98rem !important;letter-spacing:0.01em !important;box-shadow:0 8px 20px rgba(10,132,255,0.38) !important;width:100% !important;}"
        ".stButton>button[kind='primary']:hover{background:#2090FF !important;}"
        ".stButton>button[kind='secondary']{background:rgba(28,28,32,0.75) !important;color:#F5F5F7 !important;backdrop-filter:blur(10px) !important;-webkit-backdrop-filter:blur(10px) !important;border:1px solid rgba(255,255,255,0.16) !important;border-radius:999px !important;height:38px !important;padding:0 16px !important;font-weight:600 !important;font-size:0.88rem !important;}"
        ".stButton>button[kind='secondary']:hover{border-color:rgba(255,255,255,0.32) !important;background:rgba(44,44,48,0.85) !important;}"
        ".stImage,[data-testid='stImage']{width:100% !important;display:flex !important;justify-content:center !important;align-items:center !important;margin:4px 0 !important;}"
        ".stImage img,[data-testid='stImage'] img{width:auto !important;height:auto !important;max-width:100% !important;max-height:82vh !important;object-fit:contain !important;border-radius:16px !important;background:#080B11 !important;border:1px solid rgba(255,255,255,0.10) !important;box-shadow:0 16px 36px rgba(0,0,0,0.48) !important;}"
        "</style>"
    )
    st.markdown(css, unsafe_allow_html=True)


def resize_preserve_aspect(frame_bgr: np.ndarray, target_h: int = STREAM_TARGET_HEIGHT) -> np.ndarray:
    """
    Resize frame theo chiều cao chuẩn (`target_h = 480`) và tự tính `target_w` theo đúng tỷ lệ `orig_w / orig_h`
    của video gốc để cả video ngang (16:9) lẫn video dọc (9:16) đều giữ nguyên Aspect Ratio, không bị kéo bẹt.
    """
    orig_h, orig_w = frame_bgr.shape[:2]
    if orig_h <= 0 or orig_w <= 0:
        return frame_bgr
    target_w = max(2, int(orig_w * (float(target_h) / float(orig_h))))
    if (orig_w, orig_h) == (target_w, target_h):
        return frame_bgr
    return cv2.resize(frame_bgr, (target_w, target_h), interpolation=cv2.INTER_LINEAR)


def build_fast_stream_frame_html(frame_bgr: np.ndarray, quality: int = STREAM_JPEG_QUALITY) -> str:
    """DOM tối giản cho khung hình stream (giữ nguyên tỷ lệ gốc, max-height 82vh, object-fit contain)."""
    b64 = frame_bgr_to_base64_jpeg(frame_bgr, quality=quality)
    return (
        f'<img src="data:image/jpeg;base64,{b64}" '
        f'style="width:auto;height:auto;max-width:100%;max-height:82vh;object-fit:contain;border-radius:16px;display:block;margin:4px auto;background:#080B11;border:1px solid rgba(255,255,255,0.10);" />'
    )


def build_html_image_block(
    img: Union[np.ndarray, Image.Image, str],
    caption: str = "",
    is_bgr: bool = False,
    jpeg_quality: int = STREAM_JPEG_QUALITY,
) -> str:
    """Tạo khối HTML Base64 cho khung hình chính chuẩn Apple CarPlay (bo góc 16px, max-height 82vh, giữ tỷ lệ gốc)."""
    if is_bgr and isinstance(img, np.ndarray):
        b64 = frame_bgr_to_base64_jpeg(img, quality=jpeg_quality)
        mime = "image/jpeg"
    else:
        b64, mime = image_to_base64(img)
    cap_html = (
        f'<div style="margin-top:8px;font-size:0.86rem;color:#98989D;font-weight:500;">{caption}</div>'
        if caption
        else ""
    )
    return (
        '<div style="border:1px solid rgba(255,255,255,0.10);border-radius:16px;padding:8px;background:rgba(16,18,24,0.82);margin:4px auto 8px auto;text-align:center;box-shadow:0 16px 36px rgba(0,0,0,0.45);">'
        f'<img src="data:{mime};base64,{b64}" style="width:auto;height:auto;max-width:100%;max-height:82vh;object-fit:contain;border-radius:14px;display:block;margin:0 auto;background:#080B11;" />'
        f'{cap_html}'
        '</div>'
    )


def render_html_image(
    img: Union[np.ndarray, Image.Image, str],
    caption: str = "",
) -> None:
    """Hiển thị khung hình chính to, rõ nét bằng HTML Base64 (tương thích DevTunnels)."""
    st.markdown(build_html_image_block(img, caption=caption), unsafe_allow_html=True)


def _get_dynamic_island_theme(hud_status: str) -> Dict[str, str]:
    """Bảng màu và hiệu ứng Siri Glow tĩnh cho thanh Dynamic Island theo trạng thái cảnh báo."""
    theme_map = {
        "SAFE": {
            "accent": "#30D158",
            "border": "rgba(48, 209, 88, 0.42)",
            "glow": "0 0 20px rgba(48, 209, 88, 0.45)",
            "title": "AN TOÀN — GIỮ LÀN TỐT",
        },
        "WARNING": {
            "accent": "#FFD60A",
            "border": "rgba(255, 214, 10, 0.48)",
            "glow": "0 0 20px rgba(255, 214, 10, 0.45)",
            "title": "CHÚ Ý — LỆCH LÀN / VẬT CẢN",
        },
        "DANGER": {
            "accent": "#FF453A",
            "border": "rgba(255, 69, 58, 0.58)",
            "glow": "0 0 24px rgba(255, 69, 58, 0.55)",
            "title": "NGUY HIỂM — CHỆCH LÀN ĐƯỜNG",
        },
        "NO_ROAD": {
            "accent": "#E5E5EA",
            "border": "rgba(255, 255, 255, 0.18)",
            "glow": "0 0 14px rgba(255, 255, 255, 0.18)",
            "title": "ĐANG CHỜ TÍN HIỆU ĐƯỜNG GIAO THÔNG",
        },
    }
    return theme_map.get(hud_status, theme_map["NO_ROAD"])


def build_dynamic_island_html(
    hud_status: str,
    short_msg: str = "",
    timestamp_str: str = "",
    stream_label: str = "",
) -> str:
    """
    Thanh trạng thái cảnh báo HUD kiểu Dynamic Island + Siri Glow (1 dòng phẳng, không thụt lề):
      - Hình viên thuốc (`border-radius: 999px`), nền kính mờ tối `rgba(22, 22, 26, 0.72)`, `backdrop-filter: blur(10px)`.
      - Đổi màu viền phát sáng tĩnh (`box-shadow`) theo đúng `SAFE` / `WARNING` / `DANGER` / `NO_ROAD`.
    """
    th = _get_dynamic_island_theme(hud_status)
    ts_display = timestamp_str or datetime.now().strftime("%H:%M:%S")
    sub_txt = short_msg if short_msg else ("Đang chờ tín hiệu đường..." if hud_status == "NO_ROAD" else "Hệ thống ADAS đang giám sát")
    meta_txt = f"{stream_label} · {ts_display}" if stream_label else ts_display

    return (
        f'<div style="display:flex;align-items:center;justify-content:space-between;gap:14px;max-width:780px;margin:2px auto 8px auto;padding:9px 20px;border-radius:999px;background:rgba(22,22,26,0.72);backdrop-filter:blur(10px);-webkit-backdrop-filter:blur(10px);border:1px solid {th["border"]};box-shadow:{th["glow"]};">'
        '<div style="display:flex;align-items:center;gap:10px;min-width:0;">'
        f'<span style="display:inline-block;width:10px;height:10px;border-radius:50%;background:{th["accent"]};box-shadow:0 0 8px {th["accent"]};flex-shrink:0;"></span>'
        f'<span style="font-size:0.92rem;font-weight:700;color:{th["accent"]};letter-spacing:0.02em;white-space:nowrap;">{th["title"]}</span>'
        '<span style="color:rgba(255,255,255,0.22);">|</span>'
        f'<span style="font-size:0.86rem;color:#E5E5EA;font-weight:500;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">{sub_txt}</span>'
        '</div>'
        f'<span class="tabular-num" style="font-size:0.78rem;color:#98989D;font-weight:500;white-space:nowrap;font-variant-numeric:tabular-nums;">{meta_txt}</span>'
        '</div>'
    )


def build_carplay_telemetry_html(
    hud_status: str,
    offset_meters: float,
    direction: str,
    speed_kmh: Optional[int] = None,
    lighting_mode: str = "NORMAL",
    infer_ms: float = 0.0,
    fps_val: float = 0.0,
) -> str:
    """
    Cụm đồng hồ Telemetry kiểu Apple CarPlay (4 thẻ kính mờ bo góc 16px ở cạnh dưới khung hình):
      1. Tốc độ (`km/h`)
      2. Độ lệch tâm làn (`m`)
      3. Chế độ ánh sáng (`NORMAL / ANTI-GLARE / LOW LIGHT`)
      4. Độ trễ AI (`ms`)
    Toàn bộ chỉ số số học dùng `font-variant-numeric: tabular-nums`.
    """
    th = _get_dynamic_island_theme(hud_status)
    spd_display = 0 if hud_status == "NO_ROAD" else (int(speed_kmh) if speed_kmh is not None else 60)

    abs_m = abs(float(offset_meters))
    if hud_status == "NO_ROAD":
        offset_val_txt = "-- m"
        offset_dir_txt = "Chờ tín hiệu làn"
    elif direction == "GIỮA" or abs_m < 0.03:
        offset_val_txt = "0.00 m"
        offset_dir_txt = "Đúng tâm làn"
    else:
        dir_pretty = "Lệch Trái" if direction == "TRÁI" else ("Lệch Phải" if direction == "PHẢI" else direction)
        offset_val_txt = f"{abs_m:.2f} m"
        offset_dir_txt = dir_pretty

    raw_light = str(lighting_mode or "NORMAL").upper()
    if "ANTI-GLARE" in raw_light:
        light_short = "ANTI-GLARE"
        light_sub = "Khử chói CLAHE"
        light_color = "#FFD60A"
    elif "LOW LIGHT" in raw_light:
        light_short = "LOW LIGHT"
        light_sub = "Bù sáng CLAHE"
        light_color = "#64D2FF"
    else:
        light_short = "NORMAL"
        light_sub = "Ánh sáng chuẩn"
        light_color = "#30D158"

    ms_val = max(0.0, float(infer_ms))
    ms_txt = f"{ms_val:.0f} ms" if ms_val > 0.0 else "-- ms"
    fps_sub = f"{fps_val:.0f} FPS · U-Net" if fps_val > 0.0 else "PyTorch U-Net"

    card_style = (
        "background:rgba(28,28,32,0.72);backdrop-filter:blur(10px);-webkit-backdrop-filter:blur(10px);"
        "border:1px solid rgba(255,255,255,0.12);border-radius:16px;padding:12px 16px;"
    )

    return (
        '<div style="display:grid;grid-template-columns:repeat(4,minmax(135px,1fr));gap:12px;max-width:1120px;margin:6px auto 4px auto;">'
        f'<div style="{card_style}">'
        '<div style="font-size:0.74rem;color:#98989D;font-weight:600;text-transform:uppercase;letter-spacing:0.05em;">Tốc độ hành trình</div>'
        f'<div class="tabular-num" style="font-size:1.55rem;font-weight:700;color:{th["accent"]};margin-top:4px;font-variant-numeric:tabular-nums;">{spd_display} <span style="font-size:0.85rem;color:#98989D;font-weight:500;">km/h</span></div>'
        '<div style="font-size:0.76rem;color:#8E8E93;margin-top:2px;">Giới hạn 80 km/h</div>'
        '</div>'
        f'<div style="{card_style}">'
        '<div style="font-size:0.74rem;color:#98989D;font-weight:600;text-transform:uppercase;letter-spacing:0.05em;">Độ lệch tâm làn</div>'
        f'<div class="tabular-num" style="font-size:1.55rem;font-weight:700;color:#F5F5F7;margin-top:4px;font-variant-numeric:tabular-nums;">{offset_val_txt}</div>'
        f'<div style="font-size:0.76rem;color:#98989D;margin-top:2px;">{offset_dir_txt}</div>'
        '</div>'
        f'<div style="{card_style}">'
        '<div style="font-size:0.74rem;color:#98989D;font-weight:600;text-transform:uppercase;letter-spacing:0.05em;">Chế độ ánh sáng</div>'
        f'<div style="font-size:1.25rem;font-weight:700;color:{light_color};margin-top:6px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">{light_short}</div>'
        f'<div style="font-size:0.76rem;color:#8E8E93;margin-top:4px;">{light_sub}</div>'
        '</div>'
        f'<div style="{card_style}">'
        '<div style="font-size:0.74rem;color:#98989D;font-weight:600;text-transform:uppercase;letter-spacing:0.05em;">Độ trễ AI</div>'
        f'<div class="tabular-num" style="font-size:1.55rem;font-weight:700;color:#0A84FF;margin-top:4px;font-variant-numeric:tabular-nums;">{ms_txt}</div>'
        f'<div class="tabular-num" style="font-size:0.76rem;color:#8E8E93;margin-top:2px;font-variant-numeric:tabular-nums;">{fps_sub}</div>'
        '</div>'
        '</div>'
    )


def build_two_status_cards_html(
    hud_status: str,
    short_msg: str,
    offset_meters: float,
    direction: str,
    speed_kmh: Optional[int] = None,
    timestamp_str: str = "",
    stream_label: str = "",
    lighting_mode: str = "NORMAL",
    infer_ms: float = 0.0,
    fps_val: float = 0.0,
) -> str:
    """
    Tạo chuỗi HTML phẳng 1 dòng kết hợp thanh Dynamic Island + cụm 4 đồng hồ Apple CarPlay Telemetry.
    Giữ nguyên chữ ký hàm để tương thích ngược 100%.
    """
    island_html = build_dynamic_island_html(
        hud_status=hud_status,
        short_msg=short_msg,
        timestamp_str=timestamp_str,
        stream_label=stream_label,
    )
    telemetry_html = build_carplay_telemetry_html(
        hud_status=hud_status,
        offset_meters=offset_meters,
        direction=direction,
        speed_kmh=speed_kmh,
        lighting_mode=lighting_mode,
        infer_ms=infer_ms,
        fps_val=fps_val,
    )
    return island_html + telemetry_html


def render_two_status_cards(
    hud_status: str,
    short_msg: str,
    offset_meters: float,
    direction: str,
    speed_kmh: Optional[int] = None,
    timestamp_str: str = "",
    stream_label: str = "",
    lighting_mode: str = "NORMAL",
    infer_ms: float = 0.0,
    fps_val: float = 0.0,
) -> None:
    """Hiển thị thanh Dynamic Island kèm cụm 4 đồng hồ Apple CarPlay Telemetry."""
    html = build_two_status_cards_html(
        hud_status=hud_status,
        short_msg=short_msg,
        offset_meters=offset_meters,
        direction=direction,
        speed_kmh=speed_kmh,
        timestamp_str=timestamp_str,
        stream_label=stream_label,
        lighting_mode=lighting_mode,
        infer_ms=infer_ms,
        fps_val=fps_val,
    )
    st.markdown(html, unsafe_allow_html=True)


@st.cache_data
def load_audio_base64(filepath: str) -> str:
    """Đọc file âm thanh `.mp3` có sẵn từ `assets/audio/` và mã hóa Base64 1 lần duy nhất (`@st.cache_data`)."""
    if not os.path.isfile(filepath):
        return ""
    with open(filepath, "rb") as f:
        return base64.b64encode(f.read()).decode("ascii")


@st.cache_data
def get_precached_audio_b64() -> Dict[str, str]:
    """
    Nạp sẵn 2 file giọng đọc tiếng Việt trong `assets/audio/` thành chuỗi Base64 khi khởi động app:
      - `DANGER`: `assets/audio/danger_lane.mp3` (Cảnh báo lệch làn nguy hiểm).
      - `WARNING`: `assets/audio/warning_obstacle.mp3` (Cảnh báo có vật cản / lệch nhẹ).
    """
    danger_b64 = load_audio_base64(DANGER_AUDIO_PATH)
    warning_b64 = load_audio_base64(WARNING_AUDIO_PATH)
    return {
        "DANGER": danger_b64,
        "WARNING": warning_b64,
        "audio_danger_b64": danger_b64,
        "audio_warning_b64": warning_b64,
    }


def trigger_live_voice_alert(
    placeholder: Any,
    hud_status: str = "DANGER",
    voice_text: str = "",
    alert_level: int = 2,
    nonce: int = 0,
) -> None:
    """
    Phát giọng nói cảnh báo tiếng Việt bằng thẻ HTML5 `<audio autoplay>` qua `placeholder.markdown`:
      - Gắn comment `<!-- {time.time()} -->` thay đổi theo thời gian thực để buộc Streamlit render lại thẻ `<audio>`.
      - Không dùng `winsound.Beep`, `pygame`, `playsound` hay gọi `gTTS` trực tiếp khi chạy video.
    """
    _ = (voice_text, nonce)
    audio_cache = get_precached_audio_b64()
    status_key = "DANGER" if (str(hud_status).upper() == "DANGER" or alert_level >= 2) else "WARNING"
    b64_str = audio_cache.get(status_key, "")
    if not b64_str:
        return
    ts_token = f"{time.time():.6f}"
    html = (
        f'<!-- {ts_token} -->'
        f'<audio autoplay style="display:none;">'
        f'<source src="data:audio/mp3;base64,{b64_str}" type="audio/mpeg">'
        f'</audio>'
    )
    placeholder.markdown(html, unsafe_allow_html=True)


def play_vietnamese_voice_warning(
    voice_text: str = "",
    alert_level: int = 2,
    placeholder: Optional[Any] = None,
) -> None:
    """Phát giọng nói cảnh báo tiếng Việt từ file `.mp3` đã nạp sẵn (dùng cho chế độ ảnh tĩnh / điện thoại)."""
    target = placeholder if placeholder is not None else st
    status_key = "DANGER" if alert_level >= 2 else "WARNING"
    trigger_live_voice_alert(
        placeholder=target,
        hud_status=status_key,
        voice_text=voice_text,
        alert_level=alert_level,
    )


def find_analysis_image(filename: str) -> Optional[str]:
    """Tìm ảnh phân tích lỗi trong các thư mục outputs."""
    candidates = [
        os.path.join(BASE_DIR, "outputs", "week6_analysis", filename),
        os.path.join(BASE_DIR, "outputs", filename),
        os.path.join(BASE_DIR, "outputs", "week8_final_report", filename),
    ]
    for path in candidates:
        if os.path.isfile(path):
            return path
    return None


def render_sidebar() -> Dict[str, Any]:
    """
    Sidebar tối giản tuyệt đối với đúng 3 nút điều khiển gọn gàng:
      1. Chế độ giao thông: Việt Nam (Đi bên phải) / UK (Đi bên trái)
      2. Lật ngang ảnh mẫu CamVid
      3. Bật giọng nói cảnh báo tiếng Việt
    """
    st.sidebar.header("⚙️ Cấu hình")

    mode_choice = st.sidebar.radio(
        "Chế độ giao thông",
        options=["Việt Nam (Đi bên phải)", "UK (Đi bên trái)"],
        index=0,
    )
    traffic_mode = "VN" if mode_choice.startswith("Việt Nam") else "UK"

    simulate_vn = st.sidebar.checkbox(
        "Lật ngang ảnh mẫu CamVid",
        value=(traffic_mode == "VN"),
    )

    enable_voice = st.sidebar.checkbox(
        "Bật giọng nói cảnh báo tiếng Việt",
        value=True,
    )

    return {
        "traffic_mode": traffic_mode,
        "simulate_vn": simulate_vn,
        "enable_voice": enable_voice,
    }


def render_tab1_demo(system: LaneWarningSystem, config: Dict[str, Any]) -> None:
    """
    Tab 1 - Kiểm thử Ảnh (Minimalist):
    Hiển thị khung hình chính to, rõ nét kèm theo 2 thẻ trạng thái lớn.
    """
    system.traffic_mode = config["traffic_mode"]
    simulate_vn = config["simulate_vn"]

    col_src, col_picker = st.columns([1, 2])
    with col_src:
        input_source = st.radio(
            "Nguồn ảnh kiểm thử",
            options=["Ảnh mẫu CamVid", "Tải ảnh từ máy tính"],
            index=0,
        )

    selected_bgr: Optional[np.ndarray] = None
    with col_picker:
        if input_source == "Ảnh mẫu CamVid":
            val_files: List[str] = []
            if os.path.isdir(VAL_DIR):
                val_files = sorted(
                    f
                    for f in os.listdir(VAL_DIR)
                    if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp"))
                )
            if val_files:
                chosen_name = st.selectbox(
                    "Chọn ảnh đường phố",
                    options=val_files,
                    index=0,
                )
                selected_bgr = imread_unicode(os.path.join(VAL_DIR, chosen_name))
            else:
                st.warning("Chưa tìm thấy ảnh trong thư mục `data/CamVid/val`.")
        else:
            uploaded_file = st.file_uploader(
                "Tải ảnh (.png, .jpg, .jpeg)",
                type=["png", "jpg", "jpeg", "bmp"],
            )
            if uploaded_file is not None:
                file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
                selected_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if selected_bgr is None:
        st.info("Vui lòng chọn ảnh hoặc tải ảnh lên để bắt đầu.")
        return

    input_bgr = cv2.flip(selected_bgr, 1) if (simulate_vn and input_source == "Ảnh mẫu CamVid") else selected_bgr.copy()
    t_infer0 = time.perf_counter()
    hud_bgr, analysis = system.process_frame(input_bgr, return_details=True)
    infer_ms = (time.perf_counter() - t_infer0) * 1000.0

    hud_status = str(analysis.get("hud_status", analysis["status"]))
    short_msg = str(analysis.get("hud_short_msg", "Xe đang giữ làn đường tốt"))
    st.markdown(
        build_dynamic_island_html(
            hud_status=hud_status,
            short_msg=short_msg,
            timestamp_str=str(analysis.get("timestamp", "")),
            stream_label="Kiểm thử Ảnh tĩnh",
        ),
        unsafe_allow_html=True,
    )
    render_html_image(cv2.cvtColor(hud_bgr, cv2.COLOR_BGR2RGB))
    st.markdown(
        build_carplay_telemetry_html(
            hud_status=hud_status,
            offset_meters=float(analysis.get("offset_meters", 0.0)),
            direction=str(analysis["direction"]),
            speed_kmh=int(analysis.get("speed_kmh", 60)),
            lighting_mode=str(analysis.get("lighting_mode", "NORMAL")),
            infer_ms=infer_ms,
        ),
        unsafe_allow_html=True,
    )
    voice_spot = st.empty()
    if config.get("enable_voice", True) and bool(analysis.get("is_valid_road", True)):
        if hud_status in ("DANGER", "WARNING"):
            trigger_live_voice_alert(
                placeholder=voice_spot,
                hud_status=hud_status,
                alert_level=2 if hud_status == "DANGER" else 1,
            )


TAB2_MODES = (
    "🔴 LIVE CAMERA (Webcam / USB Dashcam trực tiếp)",
    "📱 CAMERA ĐIỆN THOẠI (Trình duyệt Mobile / DevTunnels)",
    "🎬 VIDEO HÀNH TRÌNH (Chạy trực tiếp ngay khi chọn file)",
)


def release_active_worker() -> None:
    """Dừng sạch luồng AI Worker cũ nếu người dùng tải video mới hoặc quay lại cấu hình."""
    old_worker = st.session_state.pop("_tab2_active_worker", None)
    if old_worker is not None:
        try:
            old_worker.stop(timeout=0.5)
        except Exception:
            pass


def release_active_capture() -> None:
    """Giải phóng an toàn handle OpenCV VideoCapture và AI Worker cũ khi chuyển chế độ/tab."""
    release_active_worker()
    old_cap = st.session_state.pop("_tab2_active_cap", None)
    if old_cap is not None:
        try:
            old_cap.release()
        except Exception:
            pass


def open_live_camera(cam_idx: int) -> cv2.VideoCapture:
    """Mở Camera trực tiếp (ưu tiên DirectShow trên Windows cho tốc độ mở nhanh & buffer nhỏ)."""
    release_active_capture()
    cap: Optional[cv2.VideoCapture] = None
    if os.name == "nt" and hasattr(cv2, "CAP_DSHOW"):
        cap = cv2.VideoCapture(int(cam_idx), cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = None
    if cap is None:
        cap = cv2.VideoCapture(int(cam_idx))
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    st.session_state["_tab2_active_cap"] = cap
    return cap


def resolve_stream_video_path(uploaded_video: Any) -> Tuple[Optional[str], str]:
    """
    Trả về đường dẫn video sẵn sàng cho cv2.VideoCapture NGAY LẬP TỨC (không chờ render 60 frames).
    File tải lên được lưu byte thô 1 lần theo MD5 để đảm bảo đọc trực tiếp ổn định qua OpenCV.
    """
    if uploaded_video is not None:
        os.makedirs(STREAM_CACHE_DIR, exist_ok=True)
        raw_bytes = uploaded_video.getvalue()
        file_hash = hashlib.md5(raw_bytes).hexdigest()[:10]
        ext = os.path.splitext(uploaded_video.name)[1].lower() or ".mp4"
        dest_path = os.path.join(STREAM_CACHE_DIR, f"stream_{file_hash}{ext}")
        if not os.path.isfile(dest_path) or os.path.getsize(dest_path) != len(raw_bytes):
            with open(dest_path, "wb") as f:
                f.write(raw_bytes)
        try:
            rel_path = os.path.relpath(dest_path)
        except ValueError:
            rel_path = dest_path
        return rel_path, uploaded_video.name

    for fallback_path, label in (
        (DEFAULT_VIDEO_PATH, "cam_oto.mp4"),
        (VN_VIDEO_PATH, "demo_lane_warning.mp4"),
    ):
        if os.path.isfile(fallback_path):
            try:
                rel_path = os.path.relpath(fallback_path)
            except ValueError:
                rel_path = fallback_path
            return rel_path, label

    return None, ""


def _maybe_trigger_stream_voice(
    enable_voice: bool,
    voice_placeholder: Any,
    hud_status: str,
    last_voice_ts: float,
    last_voice_status: str,
    nonce: int = 0,
    direction: str = "GIỮA",
    is_valid_road: bool = True,
) -> Tuple[float, str]:
    """
    Quản lý giãn cách thời gian (`ALERT_COOLDOWN = 4.5` giây) phát giọng nói cảnh báo tiếng Việt:
      - Chỉ phát khi người dùng bật `"Bật giọng nói cảnh báo tiếng Việt"` (`enable_voice=True`).
      - `DANGER` -> phát `assets/audio/danger_lane.mp3`.
      - `WARNING` -> phát `assets/audio/warning_obstacle.mp3`.
      - Khi `is_valid_road == False` hoặc `hud_status in ("SAFE", "NO_ROAD")`, ngắt ngay âm thanh.
    """
    _ = direction
    if (not enable_voice) or (not is_valid_road) or (hud_status in ("SAFE", "NO_ROAD")):
        if last_voice_status in ("WARNING", "DANGER"):
            voice_placeholder.empty()
        return last_voice_ts, ("NO_ROAD" if not is_valid_road else hud_status)

    now_mono = time.monotonic()
    if (now_mono - last_voice_ts) >= ALERT_COOLDOWN:
        trigger_live_voice_alert(
            placeholder=voice_placeholder,
            hud_status=hud_status,
            alert_level=2 if hud_status == "DANGER" else 1,
            nonce=nonce,
        )
        return now_mono, hud_status
    return last_voice_ts, last_voice_status


USE_NATIVE_ST_IMAGE: bool = True
TELEMETRY_REFRESH_EVERY: int = 6


class AsyncLaneAIWorker:
    """
    Luồng AI chạy ngầm (Background AI Inference Thread) theo mô hình ADAS thực tế:
      - Luồng giao diện chỉ gửi frame mới nhất vào `shared_state["latest_frame"]` (không bao giờ chờ).
      - Luồng phụ liên tục lấy frame mới nhất, chạy U-Net + `postprocess_mask` + `analyze_lane_departure`
        (qua `LaneWarningSystem.compute_lane_state`), rồi ghi `{"mask", "analysis"}` vào
        `shared_state["latest_result"]`.
      - Frame cũ chưa kịp xử lý sẽ bị ghi đè (luôn suy luận trên khung hình mới nhất, không dồn hàng đợi).
    """

    def __init__(self, system: LaneWarningSystem, fast_video_mode: bool = True) -> None:
        self.system = system
        self.fast_video_mode = fast_video_mode
        self._lock = threading.Lock()
        self._new_frame_event = threading.Event()
        self._stop_event = threading.Event()
        self.shared_state: Dict[str, Any] = {
            "latest_frame": None,
            "latest_frame_id": -1,
            "latest_result": None,
            "result_frame_id": -1,
            "infer_ms": 0.0,
            "infer_count": 0,
            "error": None,
        }
        self._thread = threading.Thread(target=self._ai_worker, name="LaneAIWorker", daemon=True)

    def start(self) -> "AsyncLaneAIWorker":
        self._thread.start()
        return self

    def submit_frame(self, frame_bgr: np.ndarray, frame_id: int) -> None:
        """Gửi frame mới nhất cho luồng AI (ghi đè frame cũ nếu AI đang bận)."""
        with self._lock:
            self.shared_state["latest_frame"] = frame_bgr
            self.shared_state["latest_frame_id"] = frame_id
        self._new_frame_event.set()

    def get_latest_result(self) -> Tuple[Optional[Dict[str, Any]], float, int, Optional[str]]:
        with self._lock:
            return (
                self.shared_state["latest_result"],
                float(self.shared_state["infer_ms"]),
                int(self.shared_state["infer_count"]),
                self.shared_state["error"],
            )

    def is_alive(self) -> bool:
        return bool(self._thread.is_alive())

    def stop(self, timeout: float = 0.5) -> None:
        self._stop_event.set()
        self._new_frame_event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=timeout)

    def _ai_worker(self) -> None:
        try:
            self.system.model.eval()
            if self.system.device.type == "cpu":
                try:
                    torch.set_num_threads(max(2, os.cpu_count() or 4))
                except RuntimeError:
                    pass

            while not self._stop_event.is_set():
                if not self._new_frame_event.wait(timeout=0.25):
                    continue
                self._new_frame_event.clear()

                with self._lock:
                    frame_bgr = self.shared_state["latest_frame"]
                    frame_id = self.shared_state["latest_frame_id"]
                    self.shared_state["latest_frame"] = None
                if frame_bgr is None or self._stop_event.is_set():
                    continue

                t_start = time.perf_counter()
                try:
                    with torch.inference_mode():
                        lane_state = self.system.compute_lane_state(
                            frame_bgr,
                            fast_video_mode=self.fast_video_mode,
                        )
                except Exception as exc:  # Không để lỗi AI làm sập luồng giao diện nhưng luôn in traceback ra Terminal
                    print(f"[AI-WORKER ERROR] frame_id={frame_id}: {exc!r}", flush=True)
                    traceback.print_exc()
                    with self._lock:
                        self.shared_state["error"] = repr(exc)
                    continue

                with self._lock:
                    self.shared_state["latest_result"] = lane_state
                    self.shared_state["result_frame_id"] = frame_id
                    self.shared_state["infer_ms"] = (time.perf_counter() - t_start) * 1000.0
                    self.shared_state["infer_count"] += 1
                    self.shared_state["error"] = None

                # Nhường CPU ngắn giữa các lần inference để luồng UI & WebSocket luôn mượt
                time.sleep(0.02)
        except Exception as fatal_exc:
            print(f"[AI-WORKER FATAL] Luồng AI dừng đột ngột: {fatal_exc!r}", flush=True)
            traceback.print_exc()
            with self._lock:
                self.shared_state["error"] = repr(fatal_exc)


def _show_stream_frame(video_spot: Any, hud_bgr: np.ndarray) -> None:
    """Hiển thị khung hình stream giữ nguyên tỷ lệ gốc (không kéo giãn ngang video dọc 9:16)."""
    if USE_NATIVE_ST_IMAGE:
        hud_rgb = cv2.cvtColor(hud_bgr, cv2.COLOR_BGR2RGB)
        video_spot.image(hud_rgb, channels="RGB", width="content", output_format="JPEG")
    else:
        video_spot.markdown(build_fast_stream_frame_html(hud_bgr), unsafe_allow_html=True)


def _run_async_adas_stream(
    system: LaneWarningSystem,
    config: Dict[str, Any],
    read_frame_fn: Any,
    source_label: str,
    video_spot: Any,
    telemetry_spot: Any,
    voice_spot: Any,
    target_period: float,
    snapshot_key: str,
    island_spot: Optional[Any] = None,
) -> None:
    """
    Vòng lặp giao diện chính (Main UI Video Loop) dùng chung cho LIVE CAMERA và VIDEO HÀNH TRÌNH:
      1. Đọc frame (`read_frame_fn`), resize ngay về 640x360.
      2. Gửi frame cho luồng AI chạy ngầm, lấy NGAY kết quả AI mới nhất đang có (không chờ U-Net).
      3. Vẽ HUD nhanh (`draw_cached_frame`) và hiển thị bằng `video_spot.image(...)`.
      4. Bảng đồng hồ (`telemetry_spot`) chỉ cập nhật mỗi 6 frames hoặc khi đổi mức cảnh báo.
    """
    get_precached_audio_b64()
    system.traffic_mode = config["traffic_mode"]
    system.reset_telemetry()
    max_test_frames = st.session_state.get("_test_max_stream_frames")

    release_active_worker()
    worker = AsyncLaneAIWorker(system, fast_video_mode=True).start()
    st.session_state["_tab2_active_worker"] = worker

    frame_idx = 0
    last_level_sig: Optional[Tuple[Any, ...]] = None
    last_voice_ts = 0.0
    last_voice_status = "SAFE"
    fps_ema: Optional[float] = None
    t_prev_frame = time.perf_counter()
    last_hud_bgr: Optional[np.ndarray] = None
    last_cards_html: Optional[str] = None

    try:
        while True:
            t_loop_start = time.perf_counter()
            frame_bgr = read_frame_fn()
            if frame_bgr is None:
                break

            # 1. Thu nhỏ frame theo đúng tỷ lệ gốc `orig_w / orig_h` (cố định `target_h = 480`)
            frame_bgr = resize_preserve_aspect(frame_bgr, target_h=STREAM_TARGET_HEIGHT)

            # 2. Áp dụng Frame Skipping (chỉ gửi frame cho luồng AI mỗi AI_FRAME_SKIP frame)
            # Các frame xen giữa tái sử dụng mask & kết quả cảnh báo gần nhất để vẽ đè tức thời
            if frame_idx == 0 or frame_idx % AI_FRAME_SKIP == 0:
                worker.submit_frame(frame_bgr.copy(), frame_idx)
            lane_state, infer_ms, infer_count, ai_error = worker.get_latest_result()

            # 3. Vẽ HUD nhanh bằng kết quả AI gần nhất
            analysis: Optional[Dict[str, Any]] = None
            if lane_state is not None:
                hud_bgr, analysis = system.draw_cached_frame(
                    img_bgr=frame_bgr,
                    cached_mask=lane_state["mask"],
                    cached_analysis=lane_state["analysis"],
                    return_details=True,
                )
            else:
                hud_bgr = frame_bgr
            _show_stream_frame(video_spot, hud_bgr)
            last_hud_bgr = hud_bgr

            now_t = time.perf_counter()
            inst_fps = 1.0 / max(now_t - t_prev_frame, 1e-3)
            fps_ema = inst_fps if fps_ema is None else (0.85 * fps_ema + 0.15 * inst_fps)
            t_prev_frame = now_t

            # 4. Cập nhật thanh Dynamic Island & cụm đồng hồ CarPlay mỗi 6 frames hoặc khi đổi mức cảnh báo
            if analysis is not None:
                hud_status = str(analysis.get("hud_status", analysis["status"]))
                level_sig = (int(analysis.get("level", 0)), hud_status)
                if frame_idx % TELEMETRY_REFRESH_EVERY == 0 or level_sig != last_level_sig:
                    short_msg = str(analysis.get("hud_short_msg", "Xe đang giữ làn đường tốt"))
                    ts_str = str(analysis.get("timestamp", ""))
                    light_mode = str(analysis.get("lighting_mode", "NORMAL"))
                    island_html = build_dynamic_island_html(
                        hud_status=hud_status,
                        short_msg=short_msg,
                        timestamp_str=ts_str,
                        stream_label=source_label,
                    )
                    carplay_html = build_carplay_telemetry_html(
                        hud_status=hud_status,
                        offset_meters=float(analysis.get("offset_meters", 0.0)),
                        direction=str(analysis["direction"]),
                        speed_kmh=int(analysis.get("speed_kmh", 60)),
                        lighting_mode=light_mode,
                        infer_ms=infer_ms,
                        fps_val=float(fps_ema or 0.0),
                    )
                    if island_spot is not None:
                        island_spot.markdown(island_html, unsafe_allow_html=True)
                        telemetry_spot.markdown(carplay_html, unsafe_allow_html=True)
                    else:
                        telemetry_spot.markdown(island_html + carplay_html, unsafe_allow_html=True)
                    last_cards_html = island_html + carplay_html
                    last_level_sig = level_sig

                last_voice_ts, last_voice_status = _maybe_trigger_stream_voice(
                    enable_voice=bool(config["enable_voice"]),
                    voice_placeholder=voice_spot,
                    hud_status=hud_status,
                    last_voice_ts=last_voice_ts,
                    last_voice_status=last_voice_status,
                    nonce=frame_idx,
                    direction=str(analysis.get("direction", "GIỮA")),
                    is_valid_road=bool(analysis.get("is_valid_road", True)),
                )
            elif frame_idx == 0 or frame_idx % TELEMETRY_REFRESH_EVERY == 0:
                if ai_error:
                    telemetry_spot.error(f"Luồng AI gặp lỗi: {ai_error}")
                else:
                    wait_island = build_dynamic_island_html(
                        hud_status="NO_ROAD",
                        short_msg=f"Khởi động U-Net nền ({fps_ema:.0f} FPS)...",
                        stream_label=source_label,
                    )
                    wait_carplay = build_carplay_telemetry_html(
                        hud_status="NO_ROAD",
                        offset_meters=0.0,
                        direction="GIỮA",
                        speed_kmh=0,
                        lighting_mode="NORMAL",
                        infer_ms=0.0,
                        fps_val=float(fps_ema or 0.0),
                    )
                    if island_spot is not None:
                        island_spot.markdown(wait_island, unsafe_allow_html=True)
                        telemetry_spot.markdown(wait_carplay, unsafe_allow_html=True)
                    else:
                        telemetry_spot.markdown(wait_island + wait_carplay, unsafe_allow_html=True)

            if ENABLE_STREAM_DIAG_LOG and (frame_idx % 30 == 0):
                if lane_state is not None and lane_state.get("mask") is not None:
                    m_diag = lane_state["mask"]
                    raw_r = float(lane_state.get("raw_road_pct", 0.0))
                    raw_l = float(lane_state.get("raw_lane_pct", 0.0))
                    cln_r = float(lane_state.get("clean_road_pct", 0.0))
                    cln_l = float(lane_state.get("clean_lane_pct", 0.0))
                    an_diag = lane_state.get("analysis") or {}
                    print(
                        f"[ADAS-DIAG f={frame_idx}] worker_alive={worker.is_alive()} infer_cnt={infer_count} "
                        f"infer_ms={infer_ms:.0f} mask={m_diag.shape} "
                        f"raw(R={raw_r:.1f}%,L={raw_l:.1f}%) clean(R={cln_r:.1f}%,L={cln_l:.1f}%) "
                        f"status={an_diag.get('hud_status')} valid={an_diag.get('is_valid_road')} "
                        f"reject={lane_state.get('reject_reason')} light={an_diag.get('lighting_mode')} err={ai_error}",
                        flush=True,
                    )
                else:
                    print(
                        f"[ADAS-DIAG f={frame_idx}] worker_alive={worker.is_alive()} infer_cnt={infer_count} "
                        f"mask=None status=WAITING err={ai_error}",
                        flush=True,
                    )

            frame_idx += 1
            if max_test_frames is not None and frame_idx >= int(max_test_frames):
                break

            elapsed = time.perf_counter() - t_loop_start
            if elapsed < target_period:
                time.sleep(target_period - elapsed)
    finally:
        worker.stop()
        if st.session_state.get("_tab2_active_worker") is worker:
            st.session_state.pop("_tab2_active_worker", None)
        if last_hud_bgr is not None:
            st.session_state[snapshot_key] = {
                "source": source_label,
                "hud_bgr": last_hud_bgr,
                "cards_html": last_cards_html,
            }


def _show_paused_snapshot(video_spot: Any, telemetry_spot: Any, snapshot_key: str, source_label: str) -> bool:
    snap = st.session_state.get(snapshot_key)
    if snap is None or snap.get("source") != source_label:
        return False
    _show_stream_frame(video_spot, snap["hud_bgr"])
    if snap.get("cards_html"):
        telemetry_spot.markdown(snap["cards_html"], unsafe_allow_html=True)
    return True


def _stream_live_camera(
    system: LaneWarningSystem,
    config: Dict[str, Any],
    cam_idx: int,
    video_spot: Any,
    telemetry_spot: Any,
    voice_spot: Any,
    island_spot: Optional[Any] = None,
) -> None:
    """Chạy luồng Live Camera với AsyncLaneAIWorker."""
    source_label = f"LIVE Camera {cam_idx}"
    snapshot_key = "_tab2_last_live_snapshot"
    cap = open_live_camera(cam_idx)
    if not cap.isOpened():
        release_active_capture()
        video_spot.warning(
            f"Không thể mở Camera {cam_idx} từ thiết bị máy chủ. "
            "Hãy bấm ‹ Cấu hình để chọn cổng Camera khác hoặc chuyển sang Video / Ảnh tĩnh."
        )
        return

    def read_live_frame() -> Optional[np.ndarray]:
        # Xả buffer để luôn lấy khung hình mới nhất của ống kính
        cap.grab()
        ret, frame = cap.read()
        if not ret or frame is None:
            video_spot.warning(f"Mất tín hiệu từ Camera {cam_idx}. Đang chờ kết nối lại...")
            return None
        return frame

    try:
        _run_async_adas_stream(
            system=system,
            config=config,
            read_frame_fn=read_live_frame,
            source_label=source_label,
            video_spot=video_spot,
            telemetry_spot=telemetry_spot,
            voice_spot=voice_spot,
            target_period=1.0 / 20.0,
            snapshot_key=snapshot_key,
            island_spot=island_spot,
        )
    finally:
        try:
            cap.release()
        except Exception:
            pass
        if st.session_state.get("_tab2_active_cap") is cap:
            st.session_state.pop("_tab2_active_cap", None)


def _render_tab2_live_camera(system: LaneWarningSystem, config: Dict[str, Any]) -> None:
    """Chế độ 1: LIVE CAMERA (khi bật chạy sẽ chuyển sang chế độ Toàn màn hình HUD Ô tô)."""
    ctrl_c1, ctrl_c2 = st.columns([1.4, 1.6])
    with ctrl_c1:
        cam_idx = st.selectbox(
            "Chọn cổng Camera",
            options=[0, 1],
            index=0,
            format_func=lambda idx: f"Camera {idx} ({'Webcam chính' if idx == 0 else 'Camera USB / Phụ'})",
            key="tab2_cam_index",
        )
    with ctrl_c2:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        live_running = st.toggle(
            "🔴 Bật Live Camera (Toàn màn hình HUD)",
            value=False,
            key="tab2_live_running",
        )

    video_spot = st.empty()
    telemetry_spot = st.empty()
    source_label = f"LIVE Camera {cam_idx}"
    snapshot_key = "_tab2_last_live_snapshot"

    if not live_running:
        release_active_capture()
        if not _show_paused_snapshot(video_spot, telemetry_spot, snapshot_key, source_label):
            video_spot.info("Live Camera đang sẵn sàng. Bật công tắc phía trên để mở chế độ Toàn màn hình HUD Ô tô.")
        return

    # Kiểm tra camera mở được trước khi chuyển sang chế độ Full-screen
    probe_cap = open_live_camera(cam_idx)
    if not probe_cap.isOpened():
        release_active_capture()
        video_spot.warning(
            f"Không thể mở Camera {cam_idx} từ thiết bị máy chủ. "
            "Hãy thử chọn cổng Camera khác hoặc chuyển sang chế độ **📱 CAMERA ĐIỆN THOẠI** / **🎬 VIDEO HÀNH TRÌNH**."
        )
        return
    try:
        probe_cap.release()
    except Exception:
        pass
    st.session_state.pop("_tab2_active_cap", None)

    st.session_state["_fullscreen_mode"] = "live"
    st.session_state["_fullscreen_cam_idx"] = int(cam_idx)
    st.session_state["is_fullscreen"] = True
    st.rerun()


def process_phone_camera_bytes(
    system: LaneWarningSystem,
    raw_bytes: bytes,
    traffic_mode: str,
) -> Optional[Tuple[np.ndarray, Dict[str, Any]]]:
    """Giải mã ảnh chụp từ `st.camera_input` trên điện thoại (giữ nguyên tỷ lệ gốc) và phân tích tức thời."""
    img_arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    frame_bgr = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)
    if frame_bgr is None:
        return None
    if frame_bgr.shape[0] > STREAM_TARGET_HEIGHT:
        frame_bgr = resize_preserve_aspect(frame_bgr, target_h=STREAM_TARGET_HEIGHT)
    system.traffic_mode = traffic_mode
    return system.process_frame(frame_bgr, return_details=True)


def _render_tab2_phone_camera(system: LaneWarningSystem, config: Dict[str, Any]) -> None:
    """Chế độ 2: CAMERA ĐIỆN THOẠI (Trình duyệt Mobile / DevTunnels qua st.camera_input)."""
    release_active_capture()
    st.info(
        "📱 Mở liên kết Web App trên điện thoại (HTTPS / DevTunnels), chọn **Camera sau** hướng ra làn đường "
        "và nhấn chụp để nhận phân tích khoảng cách làn (mét) & cảnh báo tức thời."
    )
    cam_photo = st.camera_input(
        "Chụp trực tiếp từ Camera điện thoại / Máy tính bảng",
        key="tab2_phone_camera_input",
    )

    if cam_photo is None:
        return

    res = process_phone_camera_bytes(
        system=system,
        raw_bytes=cam_photo.getvalue(),
        traffic_mode=config["traffic_mode"],
    )
    if res is None:
        st.error("Không thể giải mã ảnh từ camera thiết bị. Vui lòng chụp lại.")
        return

    hud_bgr, analysis = res
    render_html_image(cv2.cvtColor(hud_bgr, cv2.COLOR_BGR2RGB))

    hud_status = str(analysis.get("hud_status", analysis["status"]))
    short_msg = str(analysis.get("hud_short_msg", "Xe đang giữ làn đường tốt"))
    render_two_status_cards(
        hud_status=hud_status,
        short_msg=short_msg,
        offset_meters=float(analysis.get("offset_meters", 0.0)),
        direction=str(analysis["direction"]),
        speed_kmh=int(analysis.get("speed_kmh", 60)),
        timestamp_str=str(analysis.get("timestamp", "")),
        stream_label="Camera Điện thoại",
    )

    if config["enable_voice"]:
        if hud_status == "DANGER":
            play_vietnamese_voice_warning(
                "Cảnh báo nguy hiểm! Phát hiện xe đè vạch kẻ đường! Vui lòng giữ đúng làn đường!",
                alert_level=2,
            )
        elif hud_status == "WARNING":
            play_vietnamese_voice_warning(
                "Chú ý! Phát hiện xe có dấu hiệu lệch làn đường hoặc có vật cản phía trước!",
                alert_level=1,
            )


def _stream_video_file(
    system: LaneWarningSystem,
    config: Dict[str, Any],
    video_rel_path: str,
    video_label: str,
    video_spot: Any,
    telemetry_spot: Any,
    voice_spot: Any,
    island_spot: Optional[Any] = None,
) -> None:
    """Phát video hành trình với AsyncLaneAIWorker (đọc đồng bộ thời gian thực & tự tua lặp)."""
    snapshot_key = "_tab2_last_video_snapshot"
    cap = cv2.VideoCapture(video_rel_path)
    if not cap.isOpened():
        video_spot.error(f"Không thể mở file video `{video_label}` bằng OpenCV.")
        return
    st.session_state["_tab2_active_cap"] = cap

    video_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if video_fps <= 1.0 or video_fps > 120.0:
        video_fps = 30.0

    # Trạng thái đồng bộ tốc độ phát theo đồng hồ thực
    clock = {"cap": cap, "t0": time.perf_counter(), "pos": 0, "fails": 0}

    def read_video_frame() -> Optional[np.ndarray]:
        cur_cap = clock["cap"]
        # Nếu luồng giao diện chậm hơn tốc độ video -> bỏ nhanh các frame trễ bằng grab() (không giải mã)
        target_pos = int((time.perf_counter() - clock["t0"]) * video_fps)
        skipped = 0
        while clock["pos"] < target_pos - 1 and skipped < 8:
            if not cur_cap.grab():
                break
            clock["pos"] += 1
            skipped += 1

        ret, frame = cur_cap.read()
        if not ret or frame is None:
            clock["fails"] += 1
            if clock["fails"] >= 3:
                video_spot.warning(f"Không thể đọc tiếp video `{video_label}`.")
                return None
            # Hết video -> tua về đầu và phát lặp liên tục như camera hành trình thực thụ
            cur_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = cur_cap.read()
            if not ret or frame is None:
                cur_cap.release()
                cur_cap = cv2.VideoCapture(video_rel_path)
                clock["cap"] = cur_cap
                st.session_state["_tab2_active_cap"] = cur_cap
                ret, frame = cur_cap.read()
            system.reset_telemetry()
            clock["t0"] = time.perf_counter()
            clock["pos"] = 0
            if not ret or frame is None:
                return None

        clock["fails"] = 0
        clock["pos"] += 1
        return frame

    try:
        _run_async_adas_stream(
            system=system,
            config=config,
            read_frame_fn=read_video_frame,
            source_label=video_label,
            video_spot=video_spot,
            telemetry_spot=telemetry_spot,
            voice_spot=voice_spot,
            target_period=1.0 / min(video_fps, 20.0),
            snapshot_key=snapshot_key,
            island_spot=island_spot,
        )
    finally:
        try:
            clock["cap"].release()
        except Exception:
            pass
        st.session_state.pop("_tab2_active_cap", None)


def _render_tab2_video_stream(system: LaneWarningSystem, config: Dict[str, Any]) -> None:
    """
    Chế độ 3: VIDEO HÀNH TRÌNH:
      - Chọn file video (.mp4, .avi, .mov, .mkv) và bật toggle "▶️ Phát trực tiếp"
        để tự động chuyển sang Chế độ Màn hình HUD Ô tô toàn màn hình.
    """
    release_active_capture()

    up_c, play_c = st.columns([3.2, 1.1])
    with up_c:
        uploaded_video = st.file_uploader(
            "Chọn video camera hành trình (.mp4, .avi, .mov, .mkv) — chạy AI ngay lập tức",
            type=["mp4", "avi", "mov", "mkv"],
            key="tab2_video_uploader",
        )
    with play_c:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        video_playing = st.toggle(
            "▶️ Phát trực tiếp",
            value=False,
            key="tab2_video_playing",
        )

    video_rel_path, video_label = resolve_stream_video_path(uploaded_video)
    if video_rel_path is None:
        st.warning("Chưa tìm thấy video mẫu `cam_oto.mp4`. Hãy tải video từ máy tính để bắt đầu.")
        return

    video_spot = st.empty()
    telemetry_spot = st.empty()
    snapshot_key = "_tab2_last_video_snapshot"

    if not video_playing:
        if not _show_paused_snapshot(video_spot, telemetry_spot, snapshot_key, video_label):
            video_spot.info(
                f"Video **{video_label}** đã sẵn sàng. Bật **▶️ Phát trực tiếp** để mở chế độ Toàn màn hình HUD Ô tô."
            )
        return

    # Lưu thông tin video vào session_state trước khi ẩn file_uploader ở chế độ Full-screen
    st.session_state["_fullscreen_mode"] = "video"
    st.session_state["_fullscreen_video_path"] = video_rel_path
    st.session_state["_fullscreen_video_label"] = video_label
    st.session_state["is_fullscreen"] = True
    st.rerun()


def render_tab2_video(system: LaneWarningSystem, config: Dict[str, Any]) -> None:
    """
    Tab 2 - Camera Hành trình Thực tế (Live Camera / Mobile Camera / Live Video Stream):
      1. 🔴 LIVE CAMERA (Webcam / USB Dashcam trực tiếp)
      2. 📱 CAMERA ĐIỆN THOẠI (Trình duyệt Mobile / DevTunnels)
      3. 🎬 VIDEO HÀNH TRÌNH (Chạy trực tiếp ngay khi chọn file)
    """
    selected_mode = st.radio(
        "Nguồn đầu vào Màn hình Ô tô",
        options=list(TAB2_MODES),
        index=0,
        horizontal=True,
        key="tab2_input_source_mode",
    )

    if selected_mode == TAB2_MODES[0]:
        _render_tab2_live_camera(system, config)
    elif selected_mode == TAB2_MODES[1]:
        _render_tab2_phone_camera(system, config)
    else:
        _render_tab2_video_stream(system, config)


def render_tab3_report() -> None:
    """
    Chẩn đoán AI & Kết quả Mô hình U-Net chuẩn Apple CarPlay:
      - Thanh Dynamic Island trạng thái mô hình + 4 thẻ kính mờ bo góc 16px (`Pixel Accuracy`, `Mean IoU`, `Road IoU`, `Lane IoU`)
        với `font-variant-numeric: tabular-nums`.
      - Bên dưới dùng `st.expander` thu gọn cho Biểu đồ huấn luyện và Phân tích lỗi Top 5.
    """
    st.markdown(
        build_dynamic_island_html(
            hud_status="SAFE",
            short_msg="U-Net CamVid 3 lớp (Background · Road · Lane) — 20 Epochs",
            stream_label="Chẩn đoán AI",
        ),
        unsafe_allow_html=True,
    )
    card_style = (
        "background:rgba(28,28,32,0.72);backdrop-filter:blur(10px);-webkit-backdrop-filter:blur(10px);"
        "border:1px solid rgba(255,255,255,0.12);border-radius:16px;padding:16px 18px;text-align:center;"
    )
    cards_html = (
        '<div style="display:grid;grid-template-columns:repeat(4,minmax(140px,1fr));gap:12px;margin:10px 0 18px 0;">'
        f'<div style="{card_style}">'
        '<div style="font-size:0.76rem;color:#98989D;font-weight:600;text-transform:uppercase;letter-spacing:0.05em;">Pixel Accuracy</div>'
        '<div class="tabular-num" style="font-size:1.85rem;font-weight:700;color:#64D2FF;margin-top:6px;font-variant-numeric:tabular-nums;">96.75%</div>'
        '</div>'
        f'<div style="{card_style}">'
        '<div style="font-size:0.76rem;color:#98989D;font-weight:600;text-transform:uppercase;letter-spacing:0.05em;">Mean IoU</div>'
        '<div class="tabular-num" style="font-size:1.85rem;font-weight:700;color:#30D158;margin-top:6px;font-variant-numeric:tabular-nums;">80.92%</div>'
        '</div>'
        f'<div style="{card_style}">'
        '<div style="font-size:0.76rem;color:#98989D;font-weight:600;text-transform:uppercase;letter-spacing:0.05em;">Road IoU</div>'
        '<div class="tabular-num" style="font-size:1.85rem;font-weight:700;color:#FFD60A;margin-top:6px;font-variant-numeric:tabular-nums;">89.48%</div>'
        '</div>'
        f'<div style="{card_style}">'
        '<div style="font-size:0.76rem;color:#98989D;font-weight:600;text-transform:uppercase;letter-spacing:0.05em;">Lane IoU</div>'
        '<div class="tabular-num" style="font-size:1.85rem;font-weight:700;color:#FF9F0A;margin-top:6px;font-variant-numeric:tabular-nums;">56.29%</div>'
        '</div>'
        '</div>'
    )
    st.markdown(cards_html, unsafe_allow_html=True)

    with st.expander("📈 Biểu đồ Quá trình Huấn luyện (Train/Val Loss & IoU - 20 Epochs)", expanded=True):
        if os.path.isfile(TRAINING_CURVES_PATH):
            render_html_image(
                TRAINING_CURVES_PATH,
                caption="Đồ thị Loss và chỉ số IoU qua 20 Epochs (Best Mean IoU: 80.92%)",
            )
        else:
            st.warning(f"Chưa tìm thấy `{TRAINING_CURVES_PATH}`.")

    with st.expander("🔍 Phân tích Lỗi: Top 5 Dự đoán Tốt nhất & Top 5 Dự đoán Tệ nhất", expanded=False):
        best_img_path = find_analysis_image("top5_best_overview.png")
        worst_img_path = find_analysis_image("top5_worst_overview.png")

        err_col1, err_col2 = st.columns(2)
        with err_col1:
            if best_img_path:
                render_html_image(best_img_path, caption="Top 5 Ảnh Dự đoán Tốt nhất")
            else:
                st.info("Chưa tìm thấy `top5_best_overview.png`.")
        with err_col2:
            if worst_img_path:
                render_html_image(worst_img_path, caption="Top 5 Ảnh Dự đoán Tệ nhất")
            else:
                st.info("Chưa tìm thấy `top5_worst_overview.png`.")


SPOTLIGHT_SOURCES = (
    "🎬 Video mẫu cam_oto.mp4",
    "📂 Tải video lên",
    "🔴 Live Camera (Webcam / USB)",
    "📱 Camera Điện thoại (Mobile)",
    "🖼️ Kiểm thử ảnh tĩnh",
    "📊 Chẩn đoán AI",
)


def render_spotlight_launcher() -> Dict[str, Any]:
    """
    Màn hình cấu hình khởi động kiểu macOS Spotlight:
      - Thẻ nổi bo góc lớn (`border-radius: 20px`, `max-width: 580px`) căn giữa màn hình.
      - Chất liệu kính mờ (`rgba(28, 28, 32, 0.78)`, `backdrop-filter: blur(10px)`).
      - Nút khởi chạy chính dạng viên thuốc màu xanh Apple (`#0A84FF`).
    """
    release_active_capture()
    inject_apple_carplay_css(is_spotlight=True)

    with st.container(border=True):
        header_html = (
            '<div style="text-align:center;padding:2px 0 14px 0;border-bottom:1px solid rgba(255,255,255,0.10);margin-bottom:14px;">'
            '<div style="display:inline-flex;align-items:center;gap:8px;padding:4px 12px;border-radius:999px;background:rgba(10,132,255,0.16);border:1px solid rgba(10,132,255,0.35);color:#64D2FF;font-size:0.76rem;font-weight:600;letter-spacing:0.04em;text-transform:uppercase;"> Apple CarPlay · ADAS HUD</div>'
            '<div style="font-size:1.55rem;font-weight:700;color:#F5F5F7;margin-top:8px;letter-spacing:-0.01em;">VN-ADAS Spotlight</div>'
            '<div style="font-size:0.86rem;color:#98989D;margin-top:4px;">Phân đoạn Làn đường U-Net & Cảnh báo Chệch làn Thời gian thực</div>'
            '</div>'
        )
        st.markdown(header_html, unsafe_allow_html=True)

        prev_traffic = st.session_state.get("_cfg_traffic_mode", "VN")
        mode_choice = st.radio(
            "Chế độ giao thông",
            options=["Việt Nam - Đi bên phải", "UK - Đi bên trái"],
            index=0 if prev_traffic == "VN" else 1,
            horizontal=True,
            key="spotlight_traffic_radio",
        )
        traffic_mode = "VN" if mode_choice.startswith("Việt Nam") else "UK"

        opt_c1, opt_c2 = st.columns(2)
        with opt_c1:
            simulate_vn = st.checkbox(
                "Lật ngang ảnh mẫu CamVid",
                value=bool(st.session_state.get("_cfg_simulate_vn", traffic_mode == "VN")),
                key="spotlight_simulate_vn",
            )
        with opt_c2:
            enable_voice = st.checkbox(
                "Bật giọng nói cảnh báo tiếng Việt",
                value=bool(st.session_state.get("_cfg_enable_voice", True)),
                key="spotlight_enable_voice",
            )

        src_choice = st.selectbox(
            "Chọn nguồn đầu vào",
            options=list(SPOTLIGHT_SOURCES),
            index=0,
            key="spotlight_source_select",
        )

        uploaded_video: Any = None
        cam_idx: int = 0
        if src_choice == "📂 Tải video lên":
            uploaded_video = st.file_uploader(
                "Chọn file video hành trình (.mp4, .avi, .mov, .mkv)",
                type=["mp4", "avi", "mov", "mkv"],
                key="spotlight_video_uploader",
            )
        elif src_choice == "🔴 Live Camera (Webcam / USB)":
            cam_idx = st.selectbox(
                "Chọn cổng Camera",
                options=[0, 1],
                index=0,
                format_func=lambda idx: f"Camera {idx} ({'Webcam chính' if idx == 0 else 'Camera USB / Phụ'})",
                key="spotlight_cam_idx",
            )

        st.markdown('<div style="height:8px;"></div>', unsafe_allow_html=True)
        launch_clicked = st.button(
            "🚀 Khởi chạy Màn hình Giám sát CarPlay",
            key="btn_spotlight_launch",
            type="primary",
            width="stretch",
        )

        if launch_clicked:
            st.session_state["_cfg_traffic_mode"] = traffic_mode
            st.session_state["_cfg_simulate_vn"] = simulate_vn
            st.session_state["_cfg_enable_voice"] = enable_voice

            if src_choice == "🎬 Video mẫu cam_oto.mp4":
                v_path, v_lbl = resolve_stream_video_path(None)
                st.session_state["_fullscreen_mode"] = "video"
                st.session_state["_fullscreen_video_path"] = v_path
                st.session_state["_fullscreen_video_label"] = v_lbl or "cam_oto.mp4"
                st.session_state["is_fullscreen"] = True
                st.rerun()
            elif src_choice == "📂 Tải video lên":
                if uploaded_video is None:
                    st.warning("Vui lòng chọn file video để tải lên trước khi khởi chạy.")
                else:
                    v_path, v_lbl = resolve_stream_video_path(uploaded_video)
                    st.session_state["_fullscreen_mode"] = "video"
                    st.session_state["_fullscreen_video_path"] = v_path
                    st.session_state["_fullscreen_video_label"] = v_lbl
                    st.session_state["is_fullscreen"] = True
                    st.rerun()
            elif src_choice == "🔴 Live Camera (Webcam / USB)":
                st.session_state["_fullscreen_mode"] = "live"
                st.session_state["_fullscreen_cam_idx"] = int(cam_idx)
                st.session_state["is_fullscreen"] = True
                st.rerun()
            elif src_choice == "📱 Camera Điện thoại (Mobile)":
                st.session_state["_fullscreen_mode"] = "phone"
                st.session_state["is_fullscreen"] = True
                st.rerun()
            elif src_choice == "🖼️ Kiểm thử ảnh tĩnh":
                st.session_state["_fullscreen_mode"] = "image"
                st.session_state["is_fullscreen"] = True
                st.rerun()
            elif src_choice == "📊 Chẩn đoán AI":
                st.session_state["_fullscreen_mode"] = "report"
                st.session_state["is_fullscreen"] = True
                st.rerun()

    return {
        "traffic_mode": traffic_mode,
        "simulate_vn": simulate_vn,
        "enable_voice": enable_voice,
    }


def _render_fullscreen_hud_view(system: LaneWarningSystem, config: Dict[str, Any]) -> None:
    """
    Màn hình giám sát hành trình chuẩn Apple CarPlay + Dynamic Island:
      - Góc trên trái: nút kính mờ nhỏ gọn `"‹ Cấu hình"` quay về màn hình Spotlight.
      - Phía trên khung hình: thanh trạng thái Dynamic Island + Siri Glow (`SAFE` / `WARNING` / `DANGER` / `NO_ROAD`).
      - Chính giữa: khung hình video bo góc `16px`, `max-height: 78vh`, `object-fit: contain`.
      - Cạnh dưới: 4 thẻ kính mờ Apple CarPlay Telemetry (`Tốc độ`, `Độ lệch tâm làn`, `Chế độ ánh sáng`, `Độ trễ AI`).
    """
    inject_apple_carplay_css(is_spotlight=False)

    fs_mode = st.session_state.get("_fullscreen_mode", "video")
    top_c1, top_c2 = st.columns([1.35, 6.65])
    with top_c1:
        if st.button(
            "‹ Cấu hình",
            key="btn_exit_fullscreen_hud",
            type="secondary",
        ):
            release_active_capture()
            st.session_state["is_fullscreen"] = False
            st.session_state["tab2_live_running"] = False
            st.session_state["tab2_video_playing"] = False
            st.rerun()
    with top_c2:
        island_spot = st.empty()

    if fs_mode == "image":
        render_tab1_demo(system, config)
        return
    if fs_mode == "report":
        render_tab3_report()
        return
    if fs_mode == "phone":
        _render_tab2_phone_camera(system, config)
        return

    video_spot = st.empty()
    telemetry_spot = st.empty()
    voice_spot = st.empty()

    if fs_mode == "live":
        cam_idx = int(st.session_state.get("_fullscreen_cam_idx", 0))
        _stream_live_camera(
            system=system,
            config=config,
            cam_idx=cam_idx,
            video_spot=video_spot,
            telemetry_spot=telemetry_spot,
            voice_spot=voice_spot,
            island_spot=island_spot,
        )
    else:
        video_rel_path = st.session_state.get("_fullscreen_video_path")
        video_label = str(st.session_state.get("_fullscreen_video_label", "cam_oto.mp4"))
        if not video_rel_path or not os.path.isfile(video_rel_path):
            video_rel_path, video_label = resolve_stream_video_path(None)
        if not video_rel_path:
            st.warning("Không tìm thấy nguồn video để phát. Vui lòng bấm ‹ Cấu hình để chọn lại file.")
            return
        _stream_video_file(
            system=system,
            config=config,
            video_rel_path=video_rel_path,
            video_label=video_label,
            video_spot=video_spot,
            telemetry_spot=telemetry_spot,
            voice_spot=voice_spot,
            island_spot=island_spot,
        )


def main() -> None:
    if "is_fullscreen" not in st.session_state:
        st.session_state["is_fullscreen"] = False

    system = get_lane_warning_system(WEIGHTS_PATH)
    get_precached_audio_b64()

    if st.session_state.get("is_fullscreen", False):
        config = {
            "traffic_mode": st.session_state.get("_cfg_traffic_mode", "VN"),
            "simulate_vn": bool(st.session_state.get("_cfg_simulate_vn", True)),
            "enable_voice": bool(st.session_state.get("_cfg_enable_voice", True)),
        }
        _render_fullscreen_hud_view(system, config)
        return

    render_spotlight_launcher()


if __name__ == "__main__":
    main()
