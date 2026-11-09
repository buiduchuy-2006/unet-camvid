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
from typing import Any, Dict, List, Optional, Tuple, Union
import wave

import cv2
import numpy as np
from PIL import Image
import streamlit as st
import streamlit.components.v1 as components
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
VN_SUMMARY_PATH = os.path.join(VN_EXP_DIR, "warning_summary.json")
STREAM_TARGET_SIZE: Tuple[int, int] = (640, 360)
STREAM_JPEG_QUALITY: int = 65
TRAINING_CURVES_PATH = os.path.join(BASE_DIR, "outputs", "week8_final_report", "training_curves.png")


st.set_page_config(
    page_title="Cảnh báo Chệch làn đường - Minimalist ADAS",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)


MODEL_CACHE_VERSION = "async_worker_v3"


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
    try:
        torch.set_num_threads(4)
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


def build_fast_stream_frame_html(frame_bgr: np.ndarray, quality: int = STREAM_JPEG_QUALITY) -> str:
    """DOM tối giản cho khung hình stream (JPEG 65%, không dựng khối CSS nặng mỗi frame, không dùng ImageList.js)."""
    b64 = frame_bgr_to_base64_jpeg(frame_bgr, quality=quality)
    return (
        f'<img src="data:image/jpeg;base64,{b64}" '
        f'style="width:100%;max-height:520px;object-fit:contain;border-radius:10px;display:block;margin:4px auto 8px auto;background:#0f141d;" />'
    )


def build_html_image_block(
    img: Union[np.ndarray, Image.Image, str],
    caption: str = "",
    is_bgr: bool = False,
    jpeg_quality: int = STREAM_JPEG_QUALITY,
) -> str:
    """Tạo khối HTML Base64 cho khung hình chính (không phụ thuộc ImageList.js)."""
    if is_bgr and isinstance(img, np.ndarray):
        b64 = frame_bgr_to_base64_jpeg(img, quality=jpeg_quality)
        mime = "image/jpeg"
    else:
        b64, mime = image_to_base64(img)
    cap_html = (
        f'<div style="margin-top: 8px; font-size: 0.92rem; color: #cbd5e1; font-weight: 500;">{caption}</div>'
        if caption
        else ""
    )
    return f"""
    <div style="border: 1px solid #2d3748; border-radius: 14px; padding: 10px; background: #0f141d; margin: 6px 0 12px 0; text-align: center; box-shadow: 0 8px 24px rgba(0,0,0,0.35);">
        <img src="data:{mime};base64,{b64}" style="width: 100%; max-height: 560px; object-fit: contain; border-radius: 10px; display: block; margin: 0 auto;" />
        {cap_html}
    </div>
    """


def render_html_image(
    img: Union[np.ndarray, Image.Image, str],
    caption: str = "",
) -> None:
    """Hiển thị khung hình chính to, rõ nét bằng HTML Base64 (tương thích DevTunnels)."""
    st.markdown(build_html_image_block(img, caption=caption), unsafe_allow_html=True)


def build_two_status_cards_html(
    hud_status: str,
    short_msg: str,
    offset_meters: float,
    direction: str,
    speed_kmh: Optional[int] = None,
    timestamp_str: str = "",
    stream_label: str = "",
) -> str:
    """
    Tạo HTML thanh Dashcam Telemetry (● REC | Ngày Giờ thực tế + Tốc độ + Biển báo 80)
    kèm 2 thẻ trạng thái lớn theo phong cách Minimalist Dashboard:
      - Thẻ 1: Trạng thái lái xe (Đổi màu Xanh / Vàng cam / Đỏ + thông báo ngắn gọn).
      - Thẻ 2: Độ lệch tâm làn: X.XX m (Trái/Phải) kèm giá trị cm trực quan khi < 1.0m.
    """
    theme_map = {
        "SAFE": {
            "accent": "#00e676",
            "speed_color": "#00e5ff",
            "bg": "linear-gradient(135deg, #0d2818 0%, #102018 100%)",
            "icon": "🟢",
            "title": "AN TOÀN",
        },
        "WARNING": {
            "accent": "#ffb300",
            "speed_color": "#ffb300",
            "bg": "linear-gradient(135deg, #332409 0%, #241b0b 100%)",
            "icon": "🟠",
            "title": "CHÚ Ý",
        },
        "DANGER": {
            "accent": "#ff5252",
            "speed_color": "#ff5252",
            "bg": "linear-gradient(135deg, #381016 0%, #260d12 100%)",
            "icon": "🔴",
            "title": "NGUY HIỂM",
        },
    }
    th = theme_map.get(hud_status, theme_map["SAFE"])

    abs_m = abs(float(offset_meters))
    offset_cm = int(round(abs_m * 100.0))

    if direction == "GIỮA" or abs_m < 0.03:
        main_offset_txt = "0.00 m (Giữa)"
        sub_offset_txt = "Đi đúng tâm làn đường (0 cm)"
    else:
        dir_pretty = "Trái" if direction == "TRÁI" else ("Phải" if direction == "PHẢI" else direction)
        main_offset_txt = f"{abs_m:.2f} m ({dir_pretty})"
        if abs_m < 1.0:
            sub_offset_txt = f"≈ {offset_cm} cm lệch sang {dir_pretty.lower()} (chuẩn làn 3.5 m)"
        else:
            sub_offset_txt = f"Lệch sang {dir_pretty.lower()} so với tâm làn (3.5 m)"

    ts_display = timestamp_str or datetime.now().strftime("%d/%m/%Y | %H:%M:%S")
    spd_display = int(speed_kmh) if speed_kmh is not None else 60
    badge_html = (
        f'<span style="color: #94a3b8; font-size: 0.85rem; font-weight: 500; margin-left: 6px;">• {stream_label}</span>'
        if stream_label
        else ""
    )

    dashcam_bar = f"""
    <div style="display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 10px; background: rgba(12, 16, 24, 0.94); border: 1px solid #334155; border-radius: 12px; padding: 10px 18px; margin: 6px 0 12px 0; box-shadow: 0 4px 14px rgba(0,0,0,0.28);">
        <div style="display: flex; flex-wrap: wrap; align-items: center; gap: 8px; font-size: 0.96rem; color: #f8fafc; font-weight: 600;">
            <span style="display: inline-block; width: 10px; height: 10px; border-radius: 50%; background: #ff3b30; box-shadow: 0 0 8px #ff3b30;"></span>
            <span>REC</span>
            <span style="color: #64748b;">|</span>
            <span>{ts_display}</span>
            {badge_html}
        </div>
        <div style="display: flex; align-items: center; gap: 12px;">
            <span style="font-size: 1.35rem; font-weight: 800; color: {th['speed_color']};">{spd_display} <span style="font-size: 0.88rem; color: #cbd5e1; font-weight: 600;">km/h</span></span>
            <span style="display: inline-flex; align-items: center; justify-content: center; width: 32px; height: 32px; border-radius: 50%; background: #ffffff; border: 3.5px solid #e11d2a; color: #111827; font-size: 0.80rem; font-weight: 800;">80</span>
        </div>
    </div>
    """

    return dashcam_bar + f"""
    <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 16px; margin: 0 0 12px 0;">
        <div style="background: {th['bg']}; border: 1.5px solid {th['accent']}; border-left: 6px solid {th['accent']}; border-radius: 14px; padding: 18px 22px; box-shadow: 0 6px 18px rgba(0,0,0,0.28);">
            <div style="font-size: 0.88rem; letter-spacing: 0.04em; text-transform: uppercase; color: #cbd5e1; font-weight: 600;">
                Trạng thái lái xe
            </div>
            <div style="font-size: 1.75rem; font-weight: 800; color: {th['accent']}; margin-top: 6px; line-height: 1.2;">
                {th['icon']} {th['title']}
            </div>
            <div style="font-size: 1.02rem; color: #f8fafc; font-weight: 500; margin-top: 8px;">
                {short_msg}
            </div>
        </div>
        <div style="background: linear-gradient(135deg, #101b2d 0%, #131c29 100%); border: 1.5px solid #38bdf8; border-left: 6px solid #38bdf8; border-radius: 14px; padding: 18px 22px; box-shadow: 0 6px 18px rgba(0,0,0,0.28);">
            <div style="font-size: 0.88rem; letter-spacing: 0.04em; text-transform: uppercase; color: #cbd5e1; font-weight: 600;">
                Độ lệch tâm làn
            </div>
            <div style="font-size: 1.75rem; font-weight: 800; color: #38bdf8; margin-top: 6px; line-height: 1.2;">
                {main_offset_txt}
            </div>
            <div style="font-size: 1.02rem; color: #f8fafc; font-weight: 500; margin-top: 8px;">
                {sub_offset_txt}
            </div>
        </div>
    </div>
    """


def render_two_status_cards(
    hud_status: str,
    short_msg: str,
    offset_meters: float,
    direction: str,
    speed_kmh: Optional[int] = None,
    timestamp_str: str = "",
    stream_label: str = "",
) -> None:
    """Hiển thị thanh Dashcam Telemetry kèm 2 thẻ trạng thái lớn."""
    html = build_two_status_cards_html(
        hud_status=hud_status,
        short_msg=short_msg,
        offset_meters=offset_meters,
        direction=direction,
        speed_kmh=speed_kmh,
        timestamp_str=timestamp_str,
        stream_label=stream_label,
    )
    st.markdown(html, unsafe_allow_html=True)


def generate_alarm_wav_bytes(level: int = 2, sample_rate: int = 22050) -> bytes:
    """Tạo âm thanh còi cảnh báo (.wav) trong bộ nhớ."""
    buf = io.BytesIO()
    if level >= 2:
        pattern = [(880.0, 0.18), (0.0, 0.05), (660.0, 0.18), (0.0, 0.05)] * 3
    else:
        pattern = [(587.33, 0.22), (0.0, 0.10), (587.33, 0.22)]

    segments: List[np.ndarray] = []
    for freq, dur in pattern:
        n_samples = int(sample_rate * dur)
        if freq <= 0.0:
            segments.append(np.zeros(n_samples, dtype=np.int16))
        else:
            t = np.linspace(0.0, dur, n_samples, endpoint=False)
            envelope = np.ones_like(t)
            fade = min(int(0.015 * sample_rate), n_samples // 4)
            if fade > 0:
                envelope[:fade] = np.linspace(0.0, 1.0, fade)
                envelope[-fade:] = np.linspace(1.0, 0.0, fade)
            tone = 0.65 * envelope * np.sin(2.0 * np.pi * freq * t)
            segments.append((tone * 32767).astype(np.int16))

    pcm_data = np.concatenate(segments) if segments else np.zeros(1000, dtype=np.int16)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_data.tobytes())
    return buf.getvalue()


@st.cache_resource
def get_precached_audio_b64() -> Dict[str, str]:
    """
    Pre-cached Audio (tạo sẵn đúng 1 lần khi khởi động ứng dụng):
      - `audio_warning_b64`: âm báo chú ý lệch làn / vật cản.
      - `audio_danger_b64`: còi cảnh báo khẩn đè vạch.
    Khi phát trong vòng lặp stream chỉ chèn thẻ `<audio autoplay>`, tốn 0ms xử lý.
    """
    warn_wav = generate_alarm_wav_bytes(level=1)
    danger_wav = generate_alarm_wav_bytes(level=2)
    return {
        "audio_warning_b64": base64.b64encode(warn_wav).decode("ascii"),
        "audio_danger_b64": base64.b64encode(danger_wav).decode("ascii"),
    }


def trigger_live_voice_alert(
    placeholder: Any,
    voice_text: str,
    alert_level: int,
    nonce: int,
) -> None:
    """
    Chèn tức thời thẻ `<audio autoplay>` dùng chuỗi Base64 đã pre-cache sẵn (0ms, không gọi gTTS/mạng).
    """
    _ = voice_text
    audio_cache = get_precached_audio_b64()
    b64_key = "audio_danger_b64" if alert_level >= 2 else "audio_warning_b64"
    audio_b64 = audio_cache[b64_key]
    placeholder.markdown(
        f'<!-- audio-nonce-{nonce} --><audio autoplay src="data:audio/wav;base64,{audio_b64}" style="display:none;"></audio>',
        unsafe_allow_html=True,
    )


def play_vietnamese_voice_warning(
    voice_text: str,
    alert_level: int = 2,
) -> None:
    """Phát còi cảnh báo + giọng đọc tiếng Việt qua Web Speech API (cho chế độ chụp ảnh)."""
    wav_bytes = generate_alarm_wav_bytes(level=alert_level)
    st.audio(wav_bytes, format="audio/wav", autoplay=True)

    safe_js_text = json.dumps(voice_text, ensure_ascii=False)
    html_code = f"""
    <script>
    (function() {{
        try {{
            if ('speechSynthesis' in window) {{
                window.speechSynthesis.cancel();
                var utter = new SpeechSynthesisUtterance({safe_js_text});
                utter.lang = 'vi-VN';
                utter.rate = 1.05;
                utter.pitch = 1.0;
                var voices = window.speechSynthesis.getVoices();
                for (var i = 0; i < voices.length; i++) {{
                    if (voices[i].lang && voices[i].lang.toLowerCase().indexOf('vi') !== -1) {{
                        utter.voice = voices[i];
                        break;
                    }}
                }}
                window.speechSynthesis.speak(utter);
            }}
        }} catch (e) {{
            console.warn('SpeechSynthesis error:', e);
        }}
    }})();
    </script>
    """
    components.html(html_code, height=0, width=0)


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
    hud_bgr, analysis = system.process_frame(input_bgr, return_details=True)

    # Khung hình chính to, rõ nét
    render_html_image(cv2.cvtColor(hud_bgr, cv2.COLOR_BGR2RGB))

    # 2 Thẻ trạng thái lớn
    hud_status = str(analysis.get("hud_status", analysis["status"]))
    short_msg = str(analysis.get("hud_short_msg", "Xe đang giữ làn đường tốt"))
    render_two_status_cards(
        hud_status=hud_status,
        short_msg=short_msg,
        offset_meters=float(analysis.get("offset_meters", 0.0)),
        direction=str(analysis["direction"]),
        speed_kmh=int(analysis.get("speed_kmh", 60)),
        timestamp_str=str(analysis.get("timestamp", "")),
    )


TAB2_MODES = (
    "🔴 LIVE CAMERA (Webcam / USB Dashcam trực tiếp)",
    "📱 CAMERA ĐIỆN THOẠI (Trình duyệt Mobile / DevTunnels)",
    "🎬 VIDEO HÀNH TRÌNH (Chạy trực tiếp ngay khi chọn file)",
)


def release_active_capture() -> None:
    """Giải phóng an toàn handle OpenCV VideoCapture cũ nếu người dùng chuyển chế độ/tab."""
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
    nonce: int,
) -> Tuple[float, str]:
    """Quản lý cooldown (5 giây) phát cảnh báo tiếng Việt khi đang stream trực tiếp."""
    if not enable_voice or hud_status == "SAFE":
        return last_voice_ts, hud_status

    now_mono = time.monotonic()
    escalated = (hud_status == "DANGER") and (last_voice_status != "DANGER") and ((now_mono - last_voice_ts) >= 1.5)
    if (now_mono - last_voice_ts) >= 5.0 or escalated:
        if hud_status == "DANGER":
            trigger_live_voice_alert(
                placeholder=voice_placeholder,
                voice_text="Cảnh báo nguy hiểm! Xe đang đè vạch kẻ đường!",
                alert_level=2,
                nonce=nonce,
            )
        else:
            trigger_live_voice_alert(
                placeholder=voice_placeholder,
                voice_text="Chú ý! Phát hiện lệch làn hoặc có vật cản phía trước!",
                alert_level=1,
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

    def stop(self, timeout: float = 0.3) -> None:
        self._stop_event.set()
        self._new_frame_event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=timeout)

    def _ai_worker(self) -> None:
        try:
            torch.set_num_threads(4)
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
                lane_state = self.system.compute_lane_state(
                    frame_bgr,
                    fast_video_mode=self.fast_video_mode,
                )
            except Exception as exc:  # Không để lỗi AI làm sập luồng giao diện
                with self._lock:
                    self.shared_state["error"] = repr(exc)
                continue

            with self._lock:
                self.shared_state["latest_result"] = lane_state
                self.shared_state["result_frame_id"] = frame_id
                self.shared_state["infer_ms"] = (time.perf_counter() - t_start) * 1000.0
                self.shared_state["infer_count"] += 1
                self.shared_state["error"] = None


def _show_stream_frame(video_spot: Any, hud_bgr: np.ndarray) -> None:
    """Hiển thị khung hình stream: mặc định `st.image` trực tiếp (nhẹ hơn chuỗi Base64 HTML)."""
    if USE_NATIVE_ST_IMAGE:
        hud_rgb = cv2.cvtColor(hud_bgr, cv2.COLOR_BGR2RGB)
        video_spot.image(hud_rgb, channels="RGB", width="stretch", output_format="JPEG")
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

    worker = AsyncLaneAIWorker(system, fast_video_mode=True).start()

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

            # 1. Thu nhỏ ngay về 640x360 (không xử lý / không gửi ảnh Full HD qua Streamlit)
            if (frame_bgr.shape[1], frame_bgr.shape[0]) != STREAM_TARGET_SIZE:
                frame_bgr = cv2.resize(frame_bgr, STREAM_TARGET_SIZE, interpolation=cv2.INTER_LINEAR)

            # 2. Gửi frame mới nhất cho luồng AI và lấy kết quả mới nhất đang có (không chờ)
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

            # 4. Cập nhật bảng đồng hồ mỗi 6 frames hoặc khi đổi mức cảnh báo
            if analysis is not None:
                hud_status = str(analysis.get("hud_status", analysis["status"]))
                level_sig = (int(analysis.get("level", 0)), hud_status)
                if frame_idx % TELEMETRY_REFRESH_EVERY == 0 or level_sig != last_level_sig:
                    stream_lbl = f"{source_label} • {fps_ema:.0f} FPS • AI {infer_ms / 1000.0:.1f}s"
                    last_cards_html = build_two_status_cards_html(
                        hud_status=hud_status,
                        short_msg=str(analysis.get("hud_short_msg", "Xe đang giữ làn đường tốt")),
                        offset_meters=float(analysis.get("offset_meters", 0.0)),
                        direction=str(analysis["direction"]),
                        speed_kmh=int(analysis.get("speed_kmh", 60)),
                        timestamp_str=str(analysis.get("timestamp", "")),
                        stream_label=stream_lbl,
                    )
                    telemetry_spot.markdown(last_cards_html, unsafe_allow_html=True)
                    last_level_sig = level_sig

                last_voice_ts, last_voice_status = _maybe_trigger_stream_voice(
                    enable_voice=bool(config["enable_voice"]),
                    voice_placeholder=voice_spot,
                    hud_status=hud_status,
                    last_voice_ts=last_voice_ts,
                    last_voice_status=last_voice_status,
                    nonce=frame_idx,
                )
            elif frame_idx % TELEMETRY_REFRESH_EVERY == 0:
                if ai_error:
                    telemetry_spot.error(f"Luồng AI gặp lỗi: {ai_error}")
                else:
                    telemetry_spot.info(
                        f"⏳ Video đang phát, U-Net đang khởi động ở luồng nền "
                        f"({fps_ema:.0f} FPS • {source_label})..."
                    )

            frame_idx += 1
            if max_test_frames is not None and frame_idx >= int(max_test_frames):
                break

            elapsed = time.perf_counter() - t_loop_start
            if elapsed < target_period:
                time.sleep(target_period - elapsed)
    finally:
        worker.stop()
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


def _render_tab2_live_camera(system: LaneWarningSystem, config: Dict[str, Any]) -> None:
    """Chế độ 1: LIVE CAMERA (luồng AI chạy ngầm + vẽ HUD tức thì ở luồng giao diện)."""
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
            "🔴 Đang phát Live Camera (Zero-latency HUD)",
            value=True,
            key="tab2_live_running",
        )

    video_spot = st.empty()
    telemetry_spot = st.empty()
    voice_spot = st.empty()
    source_label = f"LIVE Camera {cam_idx}"
    snapshot_key = "_tab2_last_live_snapshot"

    if not live_running:
        release_active_capture()
        if not _show_paused_snapshot(video_spot, telemetry_spot, snapshot_key, source_label):
            video_spot.info("Live Camera đang tạm dừng. Bật công tắc phía trên để tiếp tục quay trực tiếp.")
        return

    cap = open_live_camera(cam_idx)
    if not cap.isOpened():
        release_active_capture()
        video_spot.warning(
            f"Không thể mở Camera {cam_idx} từ thiết bị máy chủ. "
            "Hãy thử chọn cổng Camera khác hoặc chuyển sang chế độ **📱 CAMERA ĐIỆN THOẠI** / **🎬 VIDEO HÀNH TRÌNH**."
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
            target_period=1.0 / 30.0,
            snapshot_key=snapshot_key,
        )
    finally:
        try:
            cap.release()
        except Exception:
            pass
        if st.session_state.get("_tab2_active_cap") is cap:
            st.session_state.pop("_tab2_active_cap", None)


def process_phone_camera_bytes(
    system: LaneWarningSystem,
    raw_bytes: bytes,
    traffic_mode: str,
) -> Optional[Tuple[np.ndarray, Dict[str, Any]]]:
    """Giải mã ảnh chụp từ `st.camera_input` trên điện thoại (resize <= 640x360) và phân tích tức thời."""
    img_arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    frame_bgr = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)
    if frame_bgr is None:
        return None
    if frame_bgr.shape[1] > STREAM_TARGET_SIZE[0] or frame_bgr.shape[0] > STREAM_TARGET_SIZE[1]:
        frame_bgr = cv2.resize(frame_bgr, STREAM_TARGET_SIZE, interpolation=cv2.INTER_LINEAR)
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


def _render_tab2_video_stream(system: LaneWarningSystem, config: Dict[str, Any]) -> None:
    """
    Chế độ 3: VIDEO HÀNH TRÌNH (kiến trúc đa luồng bất đồng bộ):
      - Luồng giao diện đọc video theo đồng hồ thực (tự bỏ frame khi chậm để luôn phát đúng tốc độ 1x),
        resize 640x360 và vẽ HUD từ kết quả AI mới nhất.
      - Luồng AI chạy ngầm suy luận U-Net trên tensor 256x320 (`fast_video_mode=True`).
      - Hết video tự động tua về đầu và phát lặp liên tục.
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
            value=True,
            key="tab2_video_playing",
        )

    video_rel_path, video_label = resolve_stream_video_path(uploaded_video)
    if video_rel_path is None:
        st.warning("Chưa tìm thấy video mẫu `cam_oto.mp4`. Hãy tải video từ máy tính để bắt đầu.")
        return

    video_spot = st.empty()
    telemetry_spot = st.empty()
    voice_spot = st.empty()
    snapshot_key = "_tab2_last_video_snapshot"

    if not video_playing:
        if not _show_paused_snapshot(video_spot, telemetry_spot, snapshot_key, video_label):
            video_spot.info("Video đang tạm dừng. Bật **▶️ Phát trực tiếp** để tiếp tục.")
        return

    cap = cv2.VideoCapture(video_rel_path)
    if not cap.isOpened():
        st.error(f"Không thể mở file video `{video_label}` bằng OpenCV.")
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
            target_period=1.0 / min(video_fps, 30.0),
            snapshot_key=snapshot_key,
        )
    finally:
        try:
            clock["cap"].release()
        except Exception:
            pass
        st.session_state.pop("_tab2_active_cap", None)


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
    Tab 3 - Kết quả Mô hình (Minimalist):
      - 4 thẻ chỉ số chính trên 1 hàng (`Pixel Accuracy`, `Mean IoU`, `Road IoU`, `Lane IoU`).
      - Bên dưới dùng `st.expander` thu gọn cho Biểu đồ huấn luyện và Phân tích lỗi Top 5.
    """
    cards_html = """
    <div style="display: grid; grid-template-columns: repeat(4, minmax(150px, 1fr)); gap: 14px; margin: 10px 0 22px 0;">
        <div style="background: #111827; border: 1.5px solid #38bdf8; border-top: 4px solid #38bdf8; border-radius: 14px; padding: 18px 16px; text-align: center;">
            <div style="font-size: 0.85rem; color: #cbd5e1; font-weight: 600;">Pixel Accuracy</div>
            <div style="font-size: 2.0rem; font-weight: 800; color: #38bdf8; margin-top: 6px;">96.75%</div>
        </div>
        <div style="background: #111827; border: 1.5px solid #00e676; border-top: 4px solid #00e676; border-radius: 14px; padding: 18px 16px; text-align: center;">
            <div style="font-size: 0.85rem; color: #cbd5e1; font-weight: 600;">Mean IoU</div>
            <div style="font-size: 2.0rem; font-weight: 800; color: #00e676; margin-top: 6px;">80.92%</div>
        </div>
        <div style="background: #111827; border: 1.5px solid #ffd54f; border-top: 4px solid #ffd54f; border-radius: 14px; padding: 18px 16px; text-align: center;">
            <div style="font-size: 0.85rem; color: #cbd5e1; font-weight: 600;">Road IoU</div>
            <div style="font-size: 2.0rem; font-weight: 800; color: #ffd54f; margin-top: 6px;">89.48%</div>
        </div>
        <div style="background: #111827; border: 1.5px solid #ff8a65; border-top: 4px solid #ff8a65; border-radius: 14px; padding: 18px 16px; text-align: center;">
            <div style="font-size: 0.85rem; color: #cbd5e1; font-weight: 600;">Lane IoU</div>
            <div style="font-size: 2.0rem; font-weight: 800; color: #ff8a65; margin-top: 6px;">56.29%</div>
        </div>
    </div>
    """
    st.markdown(cards_html, unsafe_allow_html=True)

    with st.expander("📈 Biểu đồ Quá trình Huấn luyện (Train/Val Loss & IoU - 20 Epochs)", expanded=False):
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


def main() -> None:
    st.title("🚗 Hệ thống Cảnh báo Chệch làn đường (U-Net)")

    config = render_sidebar()
    system = get_lane_warning_system(WEIGHTS_PATH)

    tab1, tab2, tab3 = st.tabs(
        [
            "📷 Tab 1: Kiểm thử Ảnh",
            "🎥 Tab 2: Camera Hành trình Thực tế",
            "📊 Tab 3: Kết quả Mô hình",
        ],
        key="main_nav_tabs",
        on_change="rerun",
    )

    if not tab2.open:
        release_active_capture()

    with tab1:
        if tab1.open:
            render_tab1_demo(system, config)

    with tab2:
        if tab2.open:
            render_tab2_video(system, config)

    with tab3:
        if tab3.open:
            render_tab3_report()


if __name__ == "__main__":
    main()
