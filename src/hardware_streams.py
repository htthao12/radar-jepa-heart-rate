"""
Live Hardware Stream Readers (Radar, Finger Pulse Oximeter, Camera)
==================================================================
Các luồng đọc phần cứng thời gian thực chạy nền bằng `threading.Thread`
để không làm đứng giao diện Matplotlib của `demo_monitor.py`:

1. `RadarStreamReader`:
   - Đọc trực tiếp từ cổng Serial (`pyserial`, VD: `COM3`) theo từng frame ASCII/CSV
     hoặc theo dõi file CSV đang được script thu dữ liệu của lab ghi nối tiếp (`csv_tail`).
   - Tự động nội suy (resample) từ tần số lấy mẫu thực tế của radar trong lab
     (VD: 20.0 Hz với 562 range bins) về chuẩn `44.9 Hz` (450 frames) của mô hình AI.

2. `OximeterStreamReader`:
   - Đọc nhịp tim tham chiếu (BPM) từ máy đo nhịp tim kẹp tay qua cổng Serial
     (hỗ trợ chuỗi số `78`, `HR:78`, `BPM=78,SpO2=98`, JSON `{"hr": 78}`)
     hoặc theo dõi file `*_Results.csv` đang ghi trực tiếp.

3. `CameraStreamReader`:
   - Đọc luồng hình ảnh thời gian thực từ Webcam / Camera USB qua OpenCV (`cv2`).
"""

from collections import deque
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Callable, Optional

import numpy as np


def _parse_float_row(line: str) -> Optional[np.ndarray]:
    """Chuyển một dòng text phân tách bởi dấu phẩy / khoảng trắng / chấm phẩy thành vector float32."""
    text = line.strip()
    if not text:
        return None
    parts = [p for p in re.split(r"[,;\s]+", text) if p]
    if not parts:
        return None
    try:
        vals = np.array([float(x) for x in parts], dtype=np.float32)
    except ValueError:
        return None
    if vals.size == 0 or not np.all(np.isfinite(vals)):
        return None
    return vals


def _parse_bpm_line(line: str) -> Optional[float]:
    """Trích xuất giá trị nhịp tim (BPM) từ chuỗi Serial của máy đo kẹp tay."""
    text = line.strip()
    if not text:
        return None

    # Dạng JSON: {"hr": 76} hoặc {"bpm": 76}
    if text.startswith("{") and text.endswith("}"):
        try:
            obj = json.loads(text)
            for key in ("hr", "HR", "bpm", "BPM", "pulse", "Pulse"):
                if key in obj:
                    val = float(obj[key])
                    if 30.0 <= val <= 220.0:
                        return val
        except Exception:
            pass

    # Dạng có nhãn: HR: 76, BPM=76, PR=76
    match = re.search(r"(?:hr|bpm|pr|pulse)\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)", text, re.IGNORECASE)
    if match:
        val = float(match.group(1))
        if 30.0 <= val <= 220.0:
            return val

    # Dạng CSV hoặc số đơn: "76" hoặc "1234,76"
    parts = [p for p in re.split(r"[,;\s]+", text) if p]
    for p in reversed(parts):
        try:
            val = float(p)
            if 30.0 <= val <= 220.0:
                return val
        except ValueError:
            continue
    return None


class RadarStreamReader:
    """Luồng đọc dữ liệu Radar trực tiếp từ Serial COM hoặc file CSV đang ghi."""

    def __init__(
        self,
        source: str,
        source_fs: float = 44.9,
        baudrate: int = 115200,
        max_bins: int = 225,
        buffer_seconds: float = 20.0,
        packet_parser: Optional[Callable[[bytes], Optional[np.ndarray]]] = None,
    ):
        self.source = str(source)
        self.source_fs = float(source_fs)
        self.baudrate = int(baudrate)
        self.max_bins = int(max_bins)
        self.packet_parser = packet_parser

        # Xác định chế độ nguồn: file CSV nếu đường dẫn kết thúc bằng .csv hoặc tồn tại trên đĩa
        is_csv = self.source.lower().endswith(".csv") or Path(self.source).exists()
        self.mode = "csv_tail" if is_csv else "serial"

        max_len = max(600, int(round(buffer_seconds * max(self.source_fs, 10.0))))
        self._buffer: deque = deque(maxlen=max_len)
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self.is_connected = False
        self.last_error: Optional[str] = None
        self.frames_received = 0
        self.n_bins: Optional[int] = None

    def start(self):
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        target = self._run_csv_tail if self.mode == "csv_tail" else self._run_serial
        self._thread = threading.Thread(target=target, name="RadarStreamThread", daemon=True)
        self._thread.start()

    def stop(self):
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
        self.is_connected = False

    def _push_frame(self, vec: np.ndarray):
        if vec.ndim != 1 or vec.size < 50:
            return
        if vec.size > self.max_bins:
            vec = vec[:self.max_bins]
        with self._lock:
            if self.n_bins is None:
                self.n_bins = int(vec.size)
            elif vec.size != self.n_bins:
                return
            self._buffer.append(vec.astype(np.float32))
            self.frames_received += 1

    def _run_serial(self):
        try:
            import serial
        except ImportError as exc:
            self.last_error = f"Thiếu thư viện pyserial: {exc}"
            return

        try:
            with serial.Serial(self.source, self.baudrate, timeout=0.5) as ser:
                self.is_connected = True
                self.last_error = None
                while not self._stop_event.is_set():
                    raw_line = ser.readline()
                    if not raw_line:
                        continue
                    if self.packet_parser is not None:
                        vec = self.packet_parser(raw_line)
                    else:
                        vec = _parse_float_row(raw_line.decode("utf-8", errors="ignore"))
                    if vec is not None:
                        self._push_frame(vec)
        except Exception as exc:
            self.last_error = f"Lỗi Serial Radar ({self.source}): {exc}"
            self.is_connected = False

    def _run_csv_tail(self):
        csv_path = Path(self.source)
        while not csv_path.exists() and not self._stop_event.is_set():
            self.last_error = f"Đang chờ file Radar CSV: {csv_path.name}"
            time.sleep(0.25)

        if self._stop_event.is_set():
            return

        try:
            with open(csv_path, "r", encoding="utf-8", errors="ignore") as f:
                self.is_connected = True
                self.last_error = None
                # Đọc các dòng hiện có ở phần cuối (tối đa 500 dòng gần nhất) để khởi động nhanh
                existing = f.readlines()
                for line in existing[-500:]:
                    vec = _parse_float_row(line)
                    if vec is not None:
                        self._push_frame(vec)

                # Tiếp tục theo dõi dòng mới được script lab ghi thêm
                while not self._stop_event.is_set():
                    line = f.readline()
                    if not line:
                        time.sleep(max(0.01, 0.5 / max(self.source_fs, 1.0)))
                        continue
                    vec = _parse_float_row(line)
                    if vec is not None:
                        self._push_frame(vec)
        except Exception as exc:
            self.last_error = f"Lỗi đọc live CSV ({csv_path.name}): {exc}"
            self.is_connected = False

    def buffered_count(self) -> int:
        with self._lock:
            return len(self._buffer)

    def required_source_frames(self, target_frames: int = 450, target_fs: float = 44.9) -> int:
        return max(10, int(round(target_frames * self.source_fs / target_fs)))

    def get_resampled_window(self, target_frames: int = 450, target_fs: float = 44.9) -> Optional[np.ndarray]:
        """
        Trả về cửa sổ kích thước (target_frames, n_bins) tại tần số `target_fs` (44.9 Hz).
        Nếu `source_fs` khác `target_fs` (VD: 20 FPS của radar lab), tự động nội suy tuyến tính.
        Trả về None nếu bộ đệm chưa đủ dữ liệu.
        """
        req_n = self.required_source_frames(target_frames=target_frames, target_fs=target_fs)
        with self._lock:
            if len(self._buffer) < req_n:
                return None
            window = np.stack(list(self._buffer)[-req_n:], axis=0)

        if abs(self.source_fs - target_fs) < 0.25 and window.shape[0] == target_frames:
            return window.astype(np.float32)

        t_src = np.linspace(0.0, 1.0, window.shape[0], dtype=np.float32)
        t_dst = np.linspace(0.0, 1.0, target_frames, dtype=np.float32)
        out = np.empty((target_frames, window.shape[1]), dtype=np.float32)
        for col in range(window.shape[1]):
            out[:, col] = np.interp(t_dst, t_src, window[:, col])
        return out


class OximeterStreamReader:
    """Luồng đọc nhịp tim từ máy đo kẹp tay (Pulse Oximeter) qua Serial COM hoặc CSV."""

    def __init__(
        self,
        source: str,
        baudrate: int = 115200,
        packet_parser: Optional[Callable[[bytes], Optional[float]]] = None,
    ):
        self.source = str(source)
        self.baudrate = int(baudrate)
        self.packet_parser = packet_parser

        is_csv = self.source.lower().endswith(".csv") or Path(self.source).exists()
        self.mode = "csv_tail" if is_csv else "serial"

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self.is_connected = False
        self.last_error: Optional[str] = None
        self._latest_bpm: Optional[float] = None
        self._last_update_ts: float = 0.0

    def start(self):
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        target = self._run_csv_tail if self.mode == "csv_tail" else self._run_serial
        self._thread = threading.Thread(target=target, name="OximeterStreamThread", daemon=True)
        self._thread.start()

    def stop(self):
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
        self.is_connected = False

    def _set_bpm(self, bpm: float):
        with self._lock:
            self._latest_bpm = float(bpm)
            self._last_update_ts = time.monotonic()

    def get_latest_bpm(self, max_age_sec: float = 5.0) -> Optional[float]:
        with self._lock:
            if self._latest_bpm is None:
                return None
            if (time.monotonic() - self._last_update_ts) > max_age_sec:
                return None
            return self._latest_bpm

    def _run_serial(self):
        try:
            import serial
        except ImportError as exc:
            self.last_error = f"Thiếu thư viện pyserial: {exc}"
            return

        try:
            with serial.Serial(self.source, self.baudrate, timeout=0.5) as ser:
                self.is_connected = True
                self.last_error = None
                while not self._stop_event.is_set():
                    raw = ser.readline()
                    if not raw:
                        continue
                    if self.packet_parser is not None:
                        bpm = self.packet_parser(raw)
                    else:
                        bpm = _parse_bpm_line(raw.decode("utf-8", errors="ignore"))
                    if bpm is not None:
                        self._set_bpm(bpm)
        except Exception as exc:
            self.last_error = f"Lỗi Serial Kẹp tay ({self.source}): {exc}"
            self.is_connected = False

    def _run_csv_tail(self):
        csv_path = Path(self.source)
        while not csv_path.exists() and not self._stop_event.is_set():
            self.last_error = f"Đang chờ file PPG CSV: {csv_path.name}"
            time.sleep(0.25)

        if self._stop_event.is_set():
            return

        try:
            with open(csv_path, "r", encoding="utf-8", errors="ignore") as f:
                self.is_connected = True
                self.last_error = None
                existing = f.readlines()
                if existing:
                    bpm = _parse_bpm_line(existing[-1])
                    if bpm is not None:
                        self._set_bpm(bpm)
                while not self._stop_event.is_set():
                    line = f.readline()
                    if not line:
                        time.sleep(0.05)
                        continue
                    bpm = _parse_bpm_line(line)
                    if bpm is not None:
                        self._set_bpm(bpm)
        except Exception as exc:
            self.last_error = f"Lỗi đọc PPG CSV ({csv_path.name}): {exc}"
            self.is_connected = False


class CameraStreamReader:
    """Luồng đọc hình ảnh thời gian thực từ Webcam / Camera USB qua OpenCV."""

    def __init__(self, cam_index: int = 0, width: int = 640, height: int = 480):
        self.cam_index = int(cam_index)
        self.width = int(width)
        self.height = int(height)

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self.is_connected = False
        self.last_error: Optional[str] = None
        self._latest_frame: Optional[np.ndarray] = None

    def start(self):
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_capture, name="CameraStreamThread", daemon=True)
        self._thread.start()

    def stop(self):
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
        self.is_connected = False

    def get_latest_frame(self) -> Optional[np.ndarray]:
        with self._lock:
            return None if self._latest_frame is None else self._latest_frame.copy()

    def _run_capture(self):
        try:
            import cv2
        except ImportError as exc:
            self.last_error = f"Thiếu OpenCV (cv2): {exc}"
            return

        backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
        cap = cv2.VideoCapture(self.cam_index, backend)
        if not cap.isOpened():
            cap = cv2.VideoCapture(self.cam_index)

        if not cap.isOpened():
            self.last_error = f"Không mở được Camera index={self.cam_index}"
            self.is_connected = False
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.is_connected = True
        self.last_error = None

        try:
            while not self._stop_event.is_set():
                ok, frame = cap.read()
                if not ok or frame is None:
                    time.sleep(0.03)
                    continue
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                with self._lock:
                    self._latest_frame = rgb
                time.sleep(0.015)
        except Exception as exc:
            self.last_error = f"Lỗi luồng Camera: {exc}"
        finally:
            cap.release()
            self.is_connected = False
