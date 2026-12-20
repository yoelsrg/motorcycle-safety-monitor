import sys
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
import yt_dlp
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO

from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
                             QLabel, QPushButton, QFrame, QFileDialog, QInputDialog,
                             QSlider, QStackedWidget, QGroupBox)
from PyQt5.QtCore import QThread, pyqtSignal, Qt, QObject
from PyQt5.QtGui import QImage, QPixmap, QFont

# --- CREATE OUTPUT FOLDERS BY CATEGORY ---
folder_simpan = "hasil_deteksi"
folder_berlebih = os.path.join(folder_simpan, "penumpang_berlebih")
folder_helm = os.path.join(folder_simpan, "tidak_pakai_helm")

for folder in (folder_simpan, folder_berlebih, folder_helm):
    os.makedirs(folder, exist_ok=True)


# ====================================================================
# DETECTION ENGINE (SEPARATE CHECKS AND CENTROID-BASED MOTORCYCLE IDs)
# ====================================================================
class DeteksiEngine(QObject):
    signal_galeri_update = pyqtSignal(str, list)

    def __init__(self):
        super().__init__()
        self.model = None
        self.io_executor = ThreadPoolExecutor(max_workers=1)

        # Default IDs for the three classes
        self.helmet_cls_id = 0
        self.motor_cls_id = 1
        self.no_helmet_cls_id = 2

        # Minimum confidence for a no-helmet violation
        self.no_helmet_min_conf = 0.60

        # Track motorcycles by centroid without ByteTrack
        self.tracks = {}
        self.next_id = 1

        # Record each motorcycle ID once per violation category
        self.overload_violation_ids = set()
        self.helmet_violation_ids = set()

        self.captured_images = {
            "penumpang_berlebih": [],
            "tidak_pakai_helm": []
        }

        # Separate sliding windows for temporal voting
        self.violation_history = {}         # Excess rider history (at least three people)
        self.helmet_violation_history = {}  # No-helmet history
        self.centroid_history = {}          # Motorcycle positions used to detect movement

    def load_model(self):
        if self.model is None:
            self.model = YOLO("final.pt", task="detect")
            names = self.model.names
            try:
                # Look up the three class IDs by name
                self.helmet_cls_id = [k for k, v in names.items() if 'helmet' in v.lower() and 'no' not in v.lower()][0]
                self.no_helmet_cls_id = [k for k, v in names.items() if 'no_helmet' in v.lower() or 'no helmet' in v.lower()][0]
                self.motor_cls_id = [k for k, v in names.items() if 'motorcycle' in v.lower()][0]
            except IndexError:
                pass

    def reset_state(self):
        self.tracks.clear()
        self.next_id = 1
        self.overload_violation_ids.clear()
        self.helmet_violation_ids.clear()
        self.captured_images["penumpang_berlebih"].clear()
        self.captured_images["tidak_pakai_helm"].clear()
        self.violation_history.clear()
        self.helmet_violation_history.clear()
        self.centroid_history.clear()

    def reset_tracking_only(self):
        self.tracks.clear()
        self.violation_history.clear()
        self.helmet_violation_history.clear()
        self.centroid_history.clear()

    # ====================================================================
    # STAGE 2A: HUNGARIAN ASSIGNMENT FOR EXCESS RIDERS (FROM deteksi.py)
    # ====================================================================
    def run_stage2_hungarian_overload(self, head_boxes, current_active_motors):
        assignments = {mid: [] for mid in current_active_motors}
        if len(head_boxes) == 0 or len(current_active_motors) == 0:
            return assignments

        motor_ids = list(current_active_motors.keys())
        num_heads = len(head_boxes)
        num_motors = len(motor_ids)
        max_heads_per_motor = 4

        cost_matrix = np.full((num_heads, num_motors * max_heads_per_motor), 10000.0)

        for i, hbox in enumerate(head_boxes):
            hx1, hy1, hx2, hy2 = hbox[:4]
            hcx = (hx1 + hx2) / 2.0
            h_bottom = hy2

            for j, mid in enumerate(motor_ids):
                mx1, my1, mx2, my2 = current_active_motors[mid]
                mw = max(1.0, mx2 - mx1)
                mh = max(1.0, my2 - my1)
                mcx = (mx1 + mx2) / 2.0

                margin_x = mw * 0.40

                if not ((mx1 - margin_x) <= hcx <= (mx2 + margin_x)):
                    continue
                if h_bottom > (my2 + 30):
                    continue
                if h_bottom < (my1 - mh * 0.8):
                    continue

                v_dist = abs(h_bottom - my1)
                h_dist = abs(hcx - mcx)

                v_norm = v_dist / mh
                h_norm = h_dist / mw

                cost = (v_norm * 2.5) + h_norm

                for slot in range(max_heads_per_motor):
                    col_idx = j * max_heads_per_motor + slot
                    cost_matrix[i, col_idx] = cost

        head_indices, col_indices = linear_sum_assignment(cost_matrix)

        for h_idx, c_idx in zip(head_indices, col_indices):
            cost = cost_matrix[h_idx, c_idx]

            if cost < 3.0:
                m_idx = c_idx // max_heads_per_motor
                mid = motor_ids[m_idx]
                assignments[mid].append(head_boxes[h_idx])

        return assignments

    # ====================================================================
    # STAGE 2B: HUNGARIAN ASSIGNMENT FOR HELMET DETECTION (FROM track.py)
    # ====================================================================
    def run_stage2_hungarian_helmet(self, head_boxes, current_active_motors):
        assignments = {mid: [] for mid in current_active_motors}
        if len(head_boxes) == 0 or len(current_active_motors) == 0:
            return assignments

        motor_ids = list(current_active_motors.keys())
        num_heads = len(head_boxes)
        num_motors = len(motor_ids)
        max_heads_per_motor = 4

        cost_matrix = np.full((num_heads, num_motors * max_heads_per_motor), 10000.0)

        for i, hbox in enumerate(head_boxes):
            hx1, hy1, hx2, hy2 = hbox[:4]
            hcx = (hx1 + hx2) / 2.0
            h_bottom = hy2

            for j, mid in enumerate(motor_ids):
                mx1, my1, mx2, my2 = current_active_motors[mid]
                mw = max(1.0, mx2 - mx1)
                mh = max(1.0, my2 - my1)
                mcx = (mx1 + mx2) / 2.0

                margin_x = mw * 0.25

                if not ((mx1 - margin_x) <= hcx <= (mx2 + margin_x)):
                    continue
                if h_bottom > (my2 + 15):
                    continue
                if h_bottom < (my1 - mh * 0.4):
                    continue

                v_dist = abs(h_bottom - my1)
                h_dist = abs(hcx - mcx)

                v_norm = v_dist / mh
                h_norm = h_dist / mw

                cost = (v_norm * 2.5) + h_norm

                for slot in range(max_heads_per_motor):
                    col_idx = j * max_heads_per_motor + slot
                    cost_matrix[i, col_idx] = cost

        head_indices, col_indices = linear_sum_assignment(cost_matrix)

        for h_idx, c_idx in zip(head_indices, col_indices):
            cost = cost_matrix[h_idx, c_idx]

            if cost < 2.5:
                m_idx = c_idx // max_heads_per_motor
                mid = motor_ids[m_idx]
                assignments[mid].append(head_boxes[h_idx])

        return assignments

    def _is_valid_no_helmet_for_motor(self, hbox, mbox):
        hx1, hy1, hx2, hy2, cls, conf = hbox[:6]

        # 1. Check the no_helmet class and its minimum confidence
        if int(cls) != self.no_helmet_cls_id:
            return False
        if float(conf) < self.no_helmet_min_conf:
            return False

        # 2. Restrict head positions to the area above the motorcycle body
        mx1, my1, mx2, my2 = mbox
        mw = max(1.0, mx2 - mx1)
        mh = max(1.0, my2 - my1)
        hcx = (hx1 + hx2) / 2.0
        h_bottom = hy2

        strict_margin_x = mw * 0.15
        if not ((mx1 - strict_margin_x) <= hcx <= (mx2 + strict_margin_x)):
            return False
        if h_bottom < (my1 - mh * 0.65) or h_bottom > (my1 + mh * 0.45):
            return False

        return True

    def _simpan_bukti_pelanggaran(self, original_frame, mx1, my1, mx2, my2, display_heads, mid, kategori):
        # 1. Start with a clean frame
        frame_simpan = original_frame.copy()

        # 2. Start with the motorcycle bounding box
        union_x1, union_y1, union_x2, union_y2 = mx1, my1, mx2, my2

        # 3. Expand the box to include all heads
        for vh in display_heads:
            vhx1, vhy1, vhx2, vhy2 = int(vh[0]), int(vh[1]), int(vh[2]), int(vh[3])
            if vhx1 < union_x1:
                union_x1 = vhx1
            if vhy1 < union_y1:
                union_y1 = vhy1
            if vhx2 > union_x2:
                union_x2 = vhx2
            if vhy2 > union_y2:
                union_y2 = vhy2

        # Raise the top edge slightly to keep the border clear of the heads
        tinggi_box = max(1, union_y2 - union_y1)
        padding_atas = max(15, int(tinggi_box * 0.08))
        union_y1 = max(0, union_y1 - padding_atas)

        # 4. Draw a single red box around the motorcycle and heads
        cv2.rectangle(frame_simpan, (union_x1, union_y1), (union_x2, union_y2), (0, 0, 255), 4)

        # 5. Select the violation label and output folder
        if kategori == "penumpang_berlebih":
            judul_pelanggaran = "VIOLATION: EXCESS RIDERS"
            target_folder = folder_berlebih
            prefix_file = "berlebih"
        else:
            judul_pelanggaran = "VIOLATION: NO HELMET"
            target_folder = folder_helm
            prefix_file = "helm"

        # 6. Draw the violation label above the red box
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.75
        thickness = 2
        (text_w, text_h), _ = cv2.getTextSize(judul_pelanggaran, font, font_scale, thickness)

        pad_x = 10
        pad_y = 8
        box_w = text_w + (pad_x * 2)
        box_h = text_h + (pad_y * 2)

        h_f, w_f = frame_simpan.shape[:2]

        # Align the label with the left edge and shift it left if it would extend past the frame
        label_x1 = max(0, min(union_x1, w_f - box_w))
        label_x2 = label_x1 + box_w

        # Place the label inside the box if there is too little space above it
        if union_y1 - box_h >= 0:
            label_y2 = union_y1
            label_y1 = union_y1 - box_h
        else:
            label_y1 = max(0, union_y1)
            label_y2 = label_y1 + box_h

        cv2.rectangle(frame_simpan, (label_x1, label_y1), (label_x2, label_y2), (0, 0, 255), -1)
        cv2.putText(
            frame_simpan,
            judul_pelanggaran,
            (label_x1 + pad_x, label_y2 - pad_y),
            font,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA
        )

        # 7. Save asynchronously to keep video playback smooth
        waktu_file = time.strftime("%Y%m%d_%H%M%S")
        filename = os.path.join(target_folder, f"{prefix_file}_M{mid}_{waktu_file}.jpg")
        self.captured_images[kategori].append(filename)
        updated_list = list(self.captured_images[kategori])

        def _write_and_notify():
            cv2.imwrite(filename, frame_simpan)
            self.signal_galeri_update.emit(kategori, updated_list)

        self.io_executor.submit(_write_and_notify)

    def _update_voting_history(self, history_dict, mid, value, max_frames):
        hist = history_dict.get(mid)
        if hist is None:
            hist = deque(maxlen=max_frames)
            history_dict[mid] = hist
        elif hist.maxlen != max_frames:
            hist = deque(hist, maxlen=max_frames)
            history_dict[mid] = hist
        hist.append(value)
        return hist

    def process_frame(self, frame):
        self.load_model()

        # 1. Run inference with the original deteksi.py settings
        results = self.model(frame, imgsz=1280, conf=0.4, verbose=False)
        boxes = results[0].boxes.xyxy.cpu().numpy()
        classes = results[0].boxes.cls.cpu().numpy()
        confs = results[0].boxes.conf.cpu().numpy()

        # Head boxes for excess rider detection [x1, y1, x2, y2, cls_id]
        head_mask = (classes == self.helmet_cls_id) | (classes == self.no_helmet_cls_id)
        if np.any(head_mask):
            head_boxes_overload = np.hstack((
                boxes[head_mask],
                classes[head_mask].reshape(-1, 1)
            ))
            # Head boxes for helmet checks [x1, y1, x2, y2, cls_id, conf]
            head_boxes_helmet = np.hstack((
                boxes[head_mask],
                classes[head_mask].reshape(-1, 1),
                confs[head_mask].reshape(-1, 1)
            ))
        else:
            head_boxes_overload = np.empty((0, 5))
            head_boxes_helmet = np.empty((0, 6))

        motor_boxes = boxes[classes == self.motor_cls_id]

        # 2. Track motorcycle IDs using the original centroid algorithm from deteksi.py
        current_active_motors = {}
        for mx1, my1, mx2, my2 in motor_boxes:
            cx, cy = (mx1 + mx2) / 2, (my1 + my2) / 2
            best_id, min_dist = None, float('inf')

            for tid, tdata in self.tracks.items():
                tcx, tcy = (tdata[0] + tdata[2]) / 2, (tdata[1] + tdata[3]) / 2
                dist = np.hypot(cx - tcx, cy - tcy)
                if dist < 100 and dist < min_dist:
                    min_dist = dist
                    best_id = tid

            if best_id is not None and best_id in current_active_motors:
                best_id = None

            if best_id is None:
                best_id = self.next_id
                self.next_id += 1

            current_active_motors[best_id] = [mx1, my1, mx2, my2]

            if best_id not in self.centroid_history:
                self.centroid_history[best_id] = []
            self.centroid_history[best_id].append((cx, cy))
            if len(self.centroid_history[best_id]) > 15:
                self.centroid_history[best_id].pop(0)

        self.tracks = current_active_motors

        # Clear the history of motorcycles that have left the frame
        for history_map in (self.violation_history, self.helmet_violation_history, self.centroid_history):
            for mid in list(history_map.keys()):
                if mid not in current_active_motors:
                    del history_map[mid]

        # ====================================================================
        # PATH 1: EXCESS RIDERS (ORIGINAL deteksi.py LOGIC)
        # ====================================================================
        fast_assignments_overload = {mid: [] for mid in current_active_motors}
        for hbox in head_boxes_overload:
            hx1, hy1, hx2, hy2, cls = hbox
            hcx = (hx1 + hx2) / 2.0
            h_bottom = hy2

            for mid, mbox in current_active_motors.items():
                mx1, my1, mx2, my2 = mbox
                mw = max(1.0, mx2 - mx1)
                mh = max(1.0, my2 - my1)
                margin_x = mw * 0.10

                if (mx1 - margin_x) <= hcx <= (mx2 + margin_x):
                    if h_bottom > (my1 - mh * 0.8) and h_bottom < (my2 + 30):
                        fast_assignments_overload[mid].append(tuple(hbox))

        candidates_overload = [mid for mid, heads in fast_assignments_overload.items() if len(heads) >= 3]
        stage2_overload = (
            self.run_stage2_hungarian_overload(head_boxes_overload, current_active_motors)
            if len(candidates_overload) > 0 else {}
        )

        # ====================================================================
        # PATH 2: NO HELMET (INDEPENDENT ALGORITHM FROM track.py)
        # ====================================================================
        fast_assignments_helmet = {mid: [] for mid in current_active_motors}
        if len(head_boxes_helmet) > 0:
            for hbox in head_boxes_helmet:
                hcx = (hbox[0] + hbox[2]) / 2.0
                h_bottom = hbox[3]

                for mid, mbox in current_active_motors.items():
                    mx1, my1, mx2, my2 = mbox
                    mw = max(1.0, mx2 - mx1)
                    mh = max(1.0, my2 - my1)
                    margin_x = mw * 0.10

                    if (mx1 - margin_x) <= hcx <= (mx2 + margin_x):
                        if (my1 - mh * 0.8) < h_bottom < (my2 + 30):
                            fast_assignments_helmet[mid].append(hbox)

        candidates_helmet = {mid for mid, heads in fast_assignments_helmet.items() if len(heads) >= 1}
        stage2_helmet = (
            self.run_stage2_hungarian_helmet(head_boxes_helmet, current_active_motors)
            if candidates_helmet else {}
        )

        # 3. Evaluate each category using independent temporal voting
        original_frame = None
        render_items = []

        for mid, mbox in current_active_motors.items():
            mx1, my1, mx2, my2 = map(int, mbox)

            # Check whether the motorcycle is moving or stationary
            is_stationary = False
            hist = self.centroid_history.get(mid, [])
            if len(hist) >= 10:
                awal_cx, awal_cy = hist[0]
                skrg_cx, skrg_cy = hist[-1]
                jarak_geser = np.hypot(skrg_cx - awal_cx, skrg_cy - awal_cy)
                if jarak_geser < 15.0:
                    is_stationary = True

            # Temporal voting settings from deteksi.py
            if is_stationary:
                max_frames_overload, threshold_overload = 30, 25
                max_frames_helmet, threshold_helmet = 20, 17
            else:
                max_frames_overload, threshold_overload = 20, 15
                max_frames_helmet, threshold_helmet = 15, 12

            # --- Check 1: Excess riders (at least three people) ---
            display_heads_overload = fast_assignments_overload.get(mid, [])
            is_violating_overload = False
            if mid in candidates_overload:
                display_heads_overload = stage2_overload.get(mid, [])
                if len(display_heads_overload) >= 3:
                    is_violating_overload = True

            if mid not in self.overload_violation_ids:
                if mid not in self.violation_history:
                    self.violation_history[mid] = []

                self.violation_history[mid].append(is_violating_overload)
                while len(self.violation_history[mid]) > max_frames_overload:
                    self.violation_history[mid].pop(0)

                if sum(self.violation_history[mid]) >= threshold_overload:
                    self.overload_violation_ids.add(mid)
                    if original_frame is None:
                        original_frame = frame.copy()
                    self._simpan_bukti_pelanggaran(
                        original_frame, mx1, my1, mx2, my2,
                        display_heads_overload, mid, "penumpang_berlebih"
                    )
                    self.violation_history[mid] = []

            # --- Check 2: No helmet ---
            display_heads_helmet = stage2_helmet.get(mid, []) if mid in candidates_helmet else []
            is_violating_helmet = any(self._is_valid_no_helmet_for_motor(h, mbox) for h in display_heads_helmet)

            if mid not in self.helmet_violation_ids:
                h_hist = self._update_voting_history(
                    self.helmet_violation_history, mid, is_violating_helmet, max_frames_helmet
                )
                if sum(h_hist) >= threshold_helmet:
                    self.helmet_violation_ids.add(mid)
                    if original_frame is None:
                        original_frame = frame.copy()
                    self._simpan_bukti_pelanggaran(
                        original_frame, mx1, my1, mx2, my2,
                        display_heads_helmet, mid, "tidak_pakai_helm"
                    )
                    h_hist.clear()

            # Merge head boxes for live display without duplicates
            combined_heads = []
            seen_coords = set()
            for h in list(display_heads_helmet) + (list(display_heads_overload) if mid in candidates_overload else []):
                key = (int(h[0]), int(h[1]), int(h[2]), int(h[3]))
                if key not in seen_coords:
                    seen_coords.add(key)
                    combined_heads.append(h)

            render_items.append((mid, mx1, my1, mx2, my2, combined_heads))

        # 4. Color the bounding boxes as in track.py
        for mid, mx1, my1, mx2, my2, display_heads in render_items:
            color = (0, 0, 255) if (mid in self.overload_violation_ids or mid in self.helmet_violation_ids) else (255, 255, 0)
            cv2.rectangle(frame, (mx1, my1), (mx2, my2), color, 2)

            for hbox in display_heads:
                hx1, hy1, hx2, hy2 = int(hbox[0]), int(hbox[1]), int(hbox[2]), int(hbox[3])
                warna_head = (0, 255, 0) if int(hbox[4]) == self.helmet_cls_id else (0, 165, 255)
                cv2.rectangle(frame, (hx1, hy1), (hx2, hy2), warna_head, 2)

        return frame


# ====================================================================
# VIDEO AND STREAM WORKER THREADS WITH AUTOMATIC RECONNECTION AND SEEKING
# ====================================================================
class AIWorker(QThread):
    signal_frame = pyqtSignal(QImage)
    signal_info = pyqtSignal(str)
    signal_slider = pyqtSignal(int)
    signal_setup_ui = pyqtSignal(int, bool)
    signal_finished = pyqtSignal()

    def __init__(self, source, engine, is_stream=False):
        super().__init__()
        self.source = source
        self.engine = engine
        self.is_stream = is_stream
        self._run_flag = True
        self.is_paused = False
        self.is_finished = False
        self.seek_frame = -1
        self.user_is_seeking = False

    def _get_stream_url(self, source_url):
        self.signal_info.emit("Extracting stream URL. Please wait...")
        ydl_opts = {
            'format': 'best[ext=mp4][height<=720]/best',
            'quiet': True,
            'noplaylist': True
        }
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(source_url, download=False)
            return info['url']

    def run(self):
        stream_path = self.source

        if self.is_stream and ("youtube.com" in stream_path or "youtu.be" in stream_path):
            try:
                stream_path = self._get_stream_url(self.source)
            except Exception:
                self.signal_info.emit("ERROR: Could not extract the YouTube stream URL.")
                return

        cap = cv2.VideoCapture(stream_path)
        if not cap.isOpened():
            self.signal_info.emit("ERROR: Could not open the video or stream.")
            return

        fps_video = cap.get(cv2.CAP_PROP_FPS)
        if fps_video == 0 or np.isnan(fps_video):
            fps_video = 30.0
        frame_delay = 1.0 / fps_video

        total_frames = 0
        if self.is_stream:
            self.signal_setup_ui.emit(0, False)
        else:
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.signal_setup_ui.emit(total_frames, True)

        while self._run_flag:
            start_time = time.time()
            did_seek = False

            if self.seek_frame != -1 and not self.is_stream:
                target_frame = max(0, min(self.seek_frame, max(0, total_frames - 1)))
                cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
                self.engine.reset_tracking_only()
                self.seek_frame = -1
                self.is_finished = False
                did_seek = True

            if self.is_paused and not self.is_stream and not did_seek:
                time.sleep(0.05)
                continue

            ret, frame = cap.read()

            if not ret:
                if self.is_stream:
                    self.signal_info.emit("⚠️ Connection lost. Retrying in 3 seconds...")
                    cap.release()
                    time.sleep(3)

                    if "youtube.com" in self.source or "youtu.be" in self.source:
                        try:
                            stream_path = self._get_stream_url(self.source)
                        except Exception:
                            pass

                    cap = cv2.VideoCapture(stream_path)
                    continue
                else:
                    self.is_finished = True
                    self.is_paused = True
                    self.signal_slider.emit(total_frames)
                    self.signal_info.emit("Video ended.")
                    self.signal_finished.emit()
                    time.sleep(0.05)
                    continue

            processed_frame = self.engine.process_frame(frame)

            elapsed = time.time() - start_time
            fps_sekarang = 1 / elapsed if elapsed > 0 else 30.0
            prefix = "🔴 LIVE STREAM" if self.is_stream else "🎥 VIDEO FILE"
            status_suffix = " (Paused)" if (self.is_paused and not self.is_stream) else ""
            self.signal_info.emit(f"{prefix} | {fps_sekarang:.1f} FPS{status_suffix}")

            if not self.is_stream and not self.user_is_seeking:
                curr_frame = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
                self.signal_slider.emit(curr_frame)

            disp_frame = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
            h, w, ch = disp_frame.shape
            q_img = QImage(disp_frame.data, w, h, ch * w, QImage.Format_RGB888).copy()

            self.signal_frame.emit(q_img)

            process_time = time.time() - start_time
            if not self.is_stream and not self.is_paused and process_time < frame_delay:
                time.sleep(max(0, frame_delay - process_time))

        cap.release()

    def stop(self):
        self._run_flag = False
        self.wait()


# ====================================================================
# CUSTOM DRAG-AND-DROP UPLOAD WIDGET
# ====================================================================
class UploadArea(QFrame):
    file_dropped = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.setAcceptDrops(True)
        self.setObjectName("DropArea")
        self.setStyleSheet("#DropArea { background-color: #e8eaf6; border-radius: 20px; border: 3px dashed #5c6bc0; }")
        self.setFixedSize(550, 280)

        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignCenter)

        icon_lbl = QLabel("⬆")
        icon_lbl.setFont(QFont("Arial", 65, QFont.Bold))
        icon_lbl.setStyleSheet("color: #3f51b5; border: none; background: transparent;")
        icon_lbl.setAlignment(Qt.AlignCenter)

        text_lbl = QLabel("Click or drop a video file here")
        text_lbl.setFont(QFont("Arial", 16, QFont.Bold))
        text_lbl.setStyleSheet("color: #3f51b5; border: none; background: transparent;")
        text_lbl.setAlignment(Qt.AlignCenter)

        layout.addWidget(icon_lbl)
        layout.addWidget(text_lbl)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        urls = event.mimeData().urls()
        if urls:
            file_path = urls[0].toLocalFile()
            if file_path.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
                self.file_dropped.emit(file_path)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            path, _ = QFileDialog.getOpenFileName(self, "Select Video", "", "Video (*.mp4 *.avi *.mov *.mkv)")
            if path:
                self.file_dropped.emit(path)


# ====================================================================
# MAIN INTERFACE (PYQT DASHBOARD BASED ON track.py)
# ====================================================================
class ETLEDashboard(QMainWindow):
    def __init__(self):
        super().__init__()
        self.engine = DeteksiEngine()
        self.engine.signal_galeri_update.connect(self.update_galeri_data)

        # Shared gallery state by violation category
        self.active_galeri_tab = "penumpang_berlebih"
        self.galeri_state = {
            "penumpang_berlebih": {"images": [], "idx": 0},
            "tidak_pakai_helm": {"images": [], "idx": 0}
        }

        self.worker = None
        self.selected_video_path = None

        self.init_ui()

    def _buat_header_halaman(self, judul_teks, aksi_kembali):
        header = QFrame()
        header.setFixedHeight(80)
        header.setStyleSheet("background-color: #1a237e;")
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(20, 10, 20, 10)

        btn_kembali = QPushButton("◀ Back")
        btn_kembali.setFixedSize(120, 40)
        btn_kembali.setStyleSheet("background-color: #ffffff; color: #1a237e; border-radius: 8px; font-weight: bold; font-size: 15px;")
        btn_kembali.setCursor(Qt.PointingHandCursor)
        btn_kembali.clicked.connect(aksi_kembali)

        lbl_title = QLabel(judul_teks)
        lbl_title.setFont(QFont("Arial", 22, QFont.Bold))
        lbl_title.setStyleSheet("color: white;")
        lbl_title.setAlignment(Qt.AlignCenter)

        dummy = QWidget()
        dummy.setFixedSize(120, 40)

        header_layout.addWidget(btn_kembali, alignment=Qt.AlignLeft)
        header_layout.addWidget(lbl_title, 1)
        header_layout.addWidget(dummy, alignment=Qt.AlignRight)
        return header

    def init_ui(self):
        self.setWindowTitle("Monitoring Dashboard")
        self.setFixedSize(1600, 950)
        self.setStyleSheet("background-color: #f8f9fa;")

        self.stacked_widget = QStackedWidget()
        self.setCentralWidget(self.stacked_widget)

        # ----------------------------------------------------------------
        # PAGE 1: MAIN MENU (Index 0)
        # ----------------------------------------------------------------
        self.page_menu = QWidget()
        menu_layout = QVBoxLayout(self.page_menu)
        menu_layout.setAlignment(Qt.AlignCenter)

        title = QLabel("EXCESS RIDER MONITORING SYSTEM")
        title.setFont(QFont("Arial", 26, QFont.Bold))
        title.setStyleSheet("color: #1a237e;")
        title.setAlignment(Qt.AlignCenter)
        menu_layout.addWidget(title)
        menu_layout.addSpacing(60)

        btn_buka = QPushButton("📂 OPEN VIDEO FILE")
        btn_buka.setFixedSize(600, 80)
        btn_buka.setStyleSheet("background-color: #0d47a1; color: white; border-radius: 10px; font-weight: bold; font-size: 18px;")
        btn_buka.clicked.connect(self.buka_halaman_upload)
        menu_layout.addWidget(btn_buka, 0, Qt.AlignCenter)

        btn_stream = QPushButton("🌐 LIVE STREAM")
        btn_stream.setFixedSize(600, 80)
        btn_stream.setStyleSheet("background-color: #ff5722; color: white; border-radius: 10px; font-weight: bold; font-size: 18px;")
        btn_stream.clicked.connect(self.pilih_streaming)
        menu_layout.addWidget(btn_stream, 0, Qt.AlignCenter)

        # ----------------------------------------------------------------
        # PAGE 2: FILE UPLOAD (Index 1)
        # ----------------------------------------------------------------
        self.page_upload = QWidget()
        self.page_upload.setStyleSheet("background-color: #f4f6f9;")
        upload_main_layout = QVBoxLayout(self.page_upload)
        upload_main_layout.setContentsMargins(0, 0, 0, 0)
        upload_main_layout.addWidget(
            self._buat_header_halaman("CCTV Video Upload", lambda: self.stacked_widget.setCurrentIndex(0))
        )

        body_upload = QFrame()
        body_layout = QVBoxLayout(body_upload)
        body_layout.setAlignment(Qt.AlignCenter)

        container_upload = QFrame()
        container_upload.setObjectName("UploadContainer")
        container_upload.setFixedSize(900, 500)
        container_upload.setStyleSheet("#UploadContainer { background-color: white; border: 1px solid #cfd8dc; border-radius: 15px; }")

        container_layout = QVBoxLayout(container_upload)
        container_layout.setAlignment(Qt.AlignCenter)
        container_layout.setSpacing(30)

        lbl_desc = QLabel("Select a video to test the YOLO11 detection model")
        lbl_desc.setFont(QFont("Arial", 16))
        lbl_desc.setStyleSheet("color: #455a64; border: none;")
        lbl_desc.setAlignment(Qt.AlignCenter)

        self.drop_area = UploadArea()
        self.drop_area.file_dropped.connect(self.proses_video_upload)

        container_layout.addWidget(lbl_desc)
        container_layout.addWidget(self.drop_area, alignment=Qt.AlignCenter)

        body_layout.addWidget(container_upload)
        upload_main_layout.addWidget(body_upload)

        # ----------------------------------------------------------------
        # PAGE 3: FILE PREVIEW (Index 2)
        # ----------------------------------------------------------------
        self.page_preview = QWidget()
        self.page_preview.setStyleSheet("background-color: #f4f6f9;")
        preview_main_layout = QVBoxLayout(self.page_preview)
        preview_main_layout.setContentsMargins(0, 0, 0, 0)
        preview_main_layout.addWidget(
            self._buat_header_halaman("Video Preview", lambda: self.stacked_widget.setCurrentIndex(1))
        )

        body_preview = QFrame()
        body_p_layout = QVBoxLayout(body_preview)
        body_p_layout.setAlignment(Qt.AlignCenter)

        container_preview = QFrame()
        container_preview.setFixedSize(900, 720)
        container_preview.setStyleSheet("background-color: white; border: 1px solid #cfd8dc; border-radius: 15px;")

        cp_layout = QVBoxLayout(container_preview)
        cp_layout.setAlignment(Qt.AlignCenter)
        cp_layout.setSpacing(20)

        lbl_desc_prev = QLabel("Video ready. Click Start Detection to begin.")
        lbl_desc_prev.setFont(QFont("Arial", 16))
        lbl_desc_prev.setStyleSheet("color: #455a64; border: none;")
        lbl_desc_prev.setAlignment(Qt.AlignCenter)
        cp_layout.addWidget(lbl_desc_prev)

        self.lbl_thumbnail = QLabel()
        self.lbl_thumbnail.setFixedSize(768, 432)
        self.lbl_thumbnail.setStyleSheet("background-color: #000000; color: white; border: 2px solid #90caf9; border-radius: 8px;")
        self.lbl_thumbnail.setScaledContents(True)
        self.lbl_thumbnail.setAlignment(Qt.AlignCenter)
        cp_layout.addWidget(self.lbl_thumbnail, alignment=Qt.AlignCenter)

        btn_ubah = QPushButton("Change File")
        btn_ubah.setFixedSize(150, 40)
        btn_ubah.setStyleSheet("background-color: #f5f5f5; color: #333333; border-radius: 5px; font-weight: bold; font-size: 14px; border: 1px solid #cccccc;")
        btn_ubah.setCursor(Qt.PointingHandCursor)
        btn_ubah.clicked.connect(lambda: self.stacked_widget.setCurrentIndex(1))
        cp_layout.addWidget(btn_ubah, alignment=Qt.AlignCenter)

        btn_mulai = QPushButton("🚀 Start Detection")
        btn_mulai.setFixedSize(250, 50)
        btn_mulai.setStyleSheet("background-color: #2e7d32; color: white; border-radius: 8px; font-weight: bold; font-size: 18px; border: none;")
        btn_mulai.setCursor(Qt.PointingHandCursor)
        btn_mulai.clicked.connect(self.mulai_deteksi_dari_preview)
        cp_layout.addWidget(btn_mulai, alignment=Qt.AlignCenter)

        body_p_layout.addWidget(container_preview)
        preview_main_layout.addWidget(body_preview)

        # ----------------------------------------------------------------
        # PAGE 4: MONITORING DASHBOARD (Index 3)
        # ----------------------------------------------------------------
        self.page_dash = QWidget()
        dash_layout = QVBoxLayout(self.page_dash)
        dash_layout.setContentsMargins(0, 0, 0, 0)

        header = QFrame()
        header.setFixedHeight(60)
        header.setStyleSheet("background-color: #1a237e;")
        header_layout = QVBoxLayout(header)
        lbl_head = QLabel("MONITORING DASHBOARD")
        lbl_head.setFont(QFont("Arial", 16, QFont.Bold))
        lbl_head.setStyleSheet("color: white;")
        lbl_head.setAlignment(Qt.AlignCenter)
        header_layout.addWidget(lbl_head)
        dash_layout.addWidget(header)

        main_container = QHBoxLayout()
        main_container.setContentsMargins(20, 20, 20, 20)

        left_panel = QGroupBox(" DETECTION FOOTAGE ")
        left_panel.setFont(QFont("Arial", 12, QFont.Bold))
        left_panel.setStyleSheet("QGroupBox { background: white; border: 1px solid #ccc; margin-top: 10px; } QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 3px 0 3px; }")
        left_layout = QVBoxLayout(left_panel)

        self.lbl_video = QLabel()
        self.lbl_video.setStyleSheet("background-color: black;")
        self.lbl_video.setFixedSize(1000, 650)
        self.lbl_video.setScaledContents(True)
        left_layout.addWidget(self.lbl_video)

        video_control = QFrame()
        video_control.setFixedHeight(50)
        video_control.setStyleSheet("background-color: #eeeeee; border: 1px solid #ccc;")
        vc_layout = QHBoxLayout(video_control)
        vc_layout.setContentsMargins(10, 5, 10, 5)

        self.btn_play_pause = QPushButton("⏸ Pause")
        self.btn_play_pause.setFixedSize(90, 30)
        self.btn_play_pause.setStyleSheet("background-color: #ffb300; color: black; font-weight: bold; border: none;")
        self.btn_play_pause.clicked.connect(self.toggle_play_pause)
        vc_layout.addWidget(self.btn_play_pause)

        self.timeline_slider = QSlider(Qt.Horizontal)
        self.timeline_slider.sliderPressed.connect(self.slider_press)
        self.timeline_slider.sliderReleased.connect(self.slider_release)
        self.timeline_slider.valueChanged.connect(self.on_seek)
        vc_layout.addWidget(self.timeline_slider)

        self.lbl_time = QLabel("Ready to process...")
        self.lbl_time.setFont(QFont("Arial", 10, QFont.Bold))
        self.lbl_time.setStyleSheet("color: #333333; border: none;")
        vc_layout.addWidget(self.lbl_time)
        left_layout.addWidget(video_control)

        # ====================================================================
        # RIGHT PANEL: VIOLATION CAPTURES AND COLOR LEGEND
        # ====================================================================
        right_panel = QGroupBox(" VIOLATION CAPTURES ")
        right_panel.setFont(QFont("Arial", 12, QFont.Bold))
        right_panel.setStyleSheet("QGroupBox { background: white; border: 1px solid #ccc; margin-top: 10px; } QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 3px 0 3px; }")

        right_layout = QVBoxLayout(right_panel)
        galeri_layout = QVBoxLayout()

        # Place the two category tabs side by side above the gallery
        tab_layout = QHBoxLayout()
        tab_layout.setSpacing(8)

        self.btn_tab_berlebih = QPushButton("Excess Riders (0)")
        self.btn_tab_helm = QPushButton("No Helmet (0)")

        self.btn_tab_berlebih.setFixedHeight(38)
        self.btn_tab_helm.setFixedHeight(38)
        self.btn_tab_berlebih.setCursor(Qt.PointingHandCursor)
        self.btn_tab_helm.setCursor(Qt.PointingHandCursor)

        self.btn_tab_berlebih.clicked.connect(lambda: self.pilih_tab_galeri("penumpang_berlebih"))
        self.btn_tab_helm.clicked.connect(lambda: self.pilih_tab_galeri("tidak_pakai_helm"))

        tab_layout.addWidget(self.btn_tab_berlebih)
        tab_layout.addWidget(self.btn_tab_helm)
        galeri_layout.addLayout(tab_layout)

        self.update_tab_buttons_ui()

        self.lbl_count = QLabel("0 / 0")
        self.lbl_count.setFont(QFont("Arial", 18, QFont.Bold))
        self.lbl_count.setAlignment(Qt.AlignCenter)
        self.lbl_count.setStyleSheet("border: none;")
        galeri_layout.addWidget(self.lbl_count)

        self.lbl_galeri_img = QLabel("Waiting for violations")
        self.lbl_galeri_img.setFont(QFont("Arial", 12))
        self.lbl_galeri_img.setStyleSheet("background-color: #e0e0e0; border: none;")
        self.lbl_galeri_img.setAlignment(Qt.AlignCenter)
        self.lbl_galeri_img.setMinimumHeight(320)
        galeri_layout.addWidget(self.lbl_galeri_img, 1)

        nav_frame = QHBoxLayout()
        btn_prev = QPushButton("◀ Previous")
        btn_next = QPushButton("Next ▶")
        btn_del = QPushButton("🗑️")

        btn_prev.setFixedSize(120, 40)
        btn_next.setFixedSize(120, 40)
        btn_del.setFixedSize(60, 40)

        for btn in (btn_prev, btn_next):
            btn.setStyleSheet("font-size: 14px; border: 1px solid #ccc;")
        btn_del.setStyleSheet("background-color: #c62828; color: white; font-weight: bold; font-size: 16px;")

        btn_prev.clicked.connect(self.galeri_prev)
        btn_next.clicked.connect(self.galeri_next)
        btn_del.clicked.connect(self.galeri_del)

        nav_frame.addWidget(btn_prev)
        nav_frame.addWidget(btn_next)
        nav_frame.addWidget(btn_del)
        galeri_layout.addLayout(nav_frame)

        right_layout.addLayout(galeri_layout)

        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setFrameShadow(QFrame.Sunken)
        right_layout.addWidget(line)

        legenda_group = QGroupBox(" DETECTION COLOR LEGEND ")
        legenda_group.setFont(QFont("Arial", 11, QFont.Bold))
        legenda_group.setStyleSheet("QGroupBox { border: 1px solid #ddd; margin-top: 15px; } QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 3px 0 3px; }")
        legenda_layout = QVBoxLayout(legenda_group)
        legenda_layout.setSpacing(10)

        def buat_baris_legenda(warna_hex, teks):
            baris = QHBoxLayout()
            kotak_warna = QLabel()
            kotak_warna.setFixedSize(25, 25)
            kotak_warna.setStyleSheet(f"background-color: {warna_hex}; border: 1px solid #000; border-radius: 3px;")

            lbl_teks = QLabel(teks)
            lbl_teks.setFont(QFont("Arial", 11))
            lbl_teks.setStyleSheet("border: none;")

            baris.addWidget(kotak_warna)
            baris.addWidget(lbl_teks)
            baris.addStretch()
            return baris

        legenda_layout.addLayout(buat_baris_legenda("Violation (Excess Riders / No Helmet)", "Pelanggaran (Berlebih / Tanpa Helm)"))
        legenda_layout.addLayout(buat_baris_legenda("Unflagged Motorcycle", "Sepeda Motor Normal"))
        legenda_layout.addLayout(buat_baris_legenda("Helmet", "Memakai Helm"))
        legenda_layout.addLayout(buat_baris_legenda("No Helmet", "Tidak Memakai Helm"))

        right_layout.addWidget(legenda_group)
        # ====================================================================

        main_container.addWidget(left_panel, 2)
        main_container.addWidget(right_panel, 1)
        dash_layout.addLayout(main_container)

        btn_stop = QPushButton("✖ STOP MONITORING ")
        btn_stop.setFixedHeight(50)
        btn_stop.setStyleSheet("background-color: #b71c1c; color: white; font-weight: bold; font-size: 14px; margin-left: 20px; margin-right: 20px; margin-bottom: 20px;")
        btn_stop.clicked.connect(self.stop_monitoring)
        dash_layout.addWidget(btn_stop)

        self.stacked_widget.addWidget(self.page_menu)     # Index 0 (Menu)
        self.stacked_widget.addWidget(self.page_upload)   # Index 1 (Upload)
        self.stacked_widget.addWidget(self.page_preview)  # Index 2 (Preview)
        self.stacked_widget.addWidget(self.page_dash)     # Index 3 (Dashboard)

    def update_tab_buttons_ui(self):
        jml_berlebih = len(self.galeri_state["penumpang_berlebih"]["images"])
        jml_helm = len(self.galeri_state["tidak_pakai_helm"]["images"])
        self.btn_tab_berlebih.setText(f"Excess Riders ({jml_berlebih})")
        self.btn_tab_helm.setText(f"No Helmet ({jml_helm})")

        style_aktif = (
            "background-color: #1a237e; color: white; font-weight: bold; "
            "font-size: 13px; border-radius: 6px; border: none;"
        )
        style_nonaktif = (
            "background-color: #e0e0e0; color: #333333; font-weight: bold; "
            "font-size: 13px; border-radius: 6px; border: 1px solid #bdbdbd;"
        )

        if self.active_galeri_tab == "penumpang_berlebih":
            self.btn_tab_berlebih.setStyleSheet(style_aktif)
            self.btn_tab_helm.setStyleSheet(style_nonaktif)
        else:
            self.btn_tab_berlebih.setStyleSheet(style_nonaktif)
            self.btn_tab_helm.setStyleSheet(style_aktif)

    def pilih_tab_galeri(self, kategori):
        self.active_galeri_tab = kategori
        self.update_tab_buttons_ui()
        self.tampil_gambar_galeri()

    def _set_slider_value_silently(self, value):
        self.timeline_slider.blockSignals(True)
        self.timeline_slider.setValue(value)
        self.timeline_slider.blockSignals(False)

    def stop_monitoring(self):
        if self.worker:
            self.worker.stop()
            self.worker = None
        self.stacked_widget.setCurrentIndex(0)

    def reset_state_sebelum_mulai(self):
        self.engine.reset_state()
        for state in self.galeri_state.values():
            state["images"].clear()
            state["idx"] = 0

        self.active_galeri_tab = "penumpang_berlebih"
        self.update_tab_buttons_ui()

        self.btn_play_pause.setEnabled(True)
        self.btn_play_pause.setText("⏸ Pause")
        self.btn_play_pause.setStyleSheet("background-color: #ffb300; color: black; font-weight: bold; border: none;")

        self.lbl_galeri_img.clear()
        self.lbl_galeri_img.setText("Waiting for violations")
        self.lbl_count.setText("0 / 0")
        self._set_slider_value_silently(0)
        self.lbl_video.clear()

    def buka_halaman_upload(self):
        self.stacked_widget.setCurrentIndex(1)

    def proses_video_upload(self, path):
        self.selected_video_path = path

        cap = cv2.VideoCapture(path)
        ret, frame = cap.read()
        if ret:
            rgb_img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb_img.shape
            q_img = QImage(rgb_img.data, w, h, ch * w, QImage.Format_RGB888)
            self.lbl_thumbnail.setPixmap(QPixmap.fromImage(q_img))
        else:
            self.lbl_thumbnail.clear()
            self.lbl_thumbnail.setText("Could not load the video preview")
            self.lbl_thumbnail.setStyleSheet("background-color: #e0e0e0; color: red; border: 2px solid #555;")
        cap.release()

        self.stacked_widget.setCurrentIndex(2)

    def mulai_deteksi_dari_preview(self):
        if not self.selected_video_path:
            return

        self.reset_state_sebelum_mulai()
        self.stacked_widget.setCurrentIndex(3)

        self.worker = AIWorker(self.selected_video_path, self.engine, is_stream=False)
        self.worker.signal_frame.connect(self.update_video_label)
        self.worker.signal_info.connect(self.lbl_time.setText)
        self.worker.signal_slider.connect(self._set_slider_value_silently)
        self.worker.signal_setup_ui.connect(self.setup_video_ui)
        self.worker.signal_finished.connect(self.on_video_finished)
        self.worker.start()

    def pilih_streaming(self):
        url, ok = QInputDialog.getText(self, "Streaming URL", "Enter the stream URL (YouTube/RTMP):")
        if ok and url:
            self.reset_state_sebelum_mulai()
            self.stacked_widget.setCurrentIndex(3)

            self.worker = AIWorker(url, self.engine, is_stream=True)
            self.worker.signal_frame.connect(self.update_video_label)
            self.worker.signal_info.connect(self.lbl_time.setText)
            self.worker.signal_setup_ui.connect(self.setup_video_ui)
            self.worker.start()

    def setup_video_ui(self, total_frames, enable_controls):
        if enable_controls:
            self.timeline_slider.setEnabled(True)
            self.timeline_slider.setMaximum(total_frames)
            self.btn_play_pause.setEnabled(True)
            self.btn_play_pause.setText("⏸ Pause")
            self.btn_play_pause.setStyleSheet("background-color: #ffb300; color: black; font-weight: bold; border: none;")
        else:
            self.timeline_slider.setEnabled(False)
            self.btn_play_pause.setEnabled(False)
            self.btn_play_pause.setText("🔴 LIVE")
            self.btn_play_pause.setStyleSheet("background-color: #c62828; color: white; font-weight: bold; border: none;")

    def on_video_finished(self):
        self.btn_play_pause.setText("▶ Play")
        self.btn_play_pause.setStyleSheet("background-color: #4CAF50; color: white; font-weight: bold; border: none;")

    def update_video_label(self, qt_img):
        self.lbl_video.setPixmap(QPixmap.fromImage(qt_img))

    def toggle_play_pause(self):
        if isinstance(self.worker, AIWorker) and not self.worker.is_stream:
            if self.worker.is_finished:
                if self.timeline_slider.value() >= max(0, self.timeline_slider.maximum() - 2):
                    self._set_slider_value_silently(0)
                    self.worker.seek_frame = 0
                else:
                    self.worker.seek_frame = self.timeline_slider.value()
                self.worker.is_finished = False
                self.worker.is_paused = False
            else:
                self.worker.is_paused = not self.worker.is_paused

            if self.worker.is_paused:
                self.btn_play_pause.setText("▶ Play")
                self.btn_play_pause.setStyleSheet("background-color: #4CAF50; color: white; font-weight: bold; border: none;")
            else:
                self.btn_play_pause.setText("⏸ Pause")
                self.btn_play_pause.setStyleSheet("background-color: #ffb300; color: black; font-weight: bold; border: none;")

    def slider_press(self):
        if isinstance(self.worker, AIWorker) and not self.worker.is_stream:
            self.worker.user_is_seeking = True

    def slider_release(self):
        if isinstance(self.worker, AIWorker) and not self.worker.is_stream:
            self.worker.user_is_seeking = False
            self.worker.seek_frame = self.timeline_slider.value()

    def on_seek(self, value):
        if isinstance(self.worker, AIWorker) and not self.worker.is_stream and not self.worker.user_is_seeking:
            self.worker.seek_frame = value

    def update_galeri_data(self, kategori, images_list):
        state = self.galeri_state[kategori]
        state["images"] = images_list
        state["idx"] = len(images_list) - 1

        self.update_tab_buttons_ui()

        if self.active_galeri_tab == kategori:
            self.tampil_gambar_galeri()

    def tampil_gambar_galeri(self):
        state = self.galeri_state[self.active_galeri_tab]
        active_list = state["images"]

        if not active_list:
            self.lbl_galeri_img.clear()
            self.lbl_galeri_img.setText("Waiting for violations")
            self.lbl_count.setText("0 / 0")
            return

        if state["idx"] < 0 or state["idx"] >= len(active_list):
            state["idx"] = 0

        img_path = active_list[state["idx"]]

        if os.path.exists(img_path):
            pixmap = QPixmap(img_path)
            if not pixmap.isNull():
                self.lbl_galeri_img.setPixmap(
                    pixmap.scaled(500, 500, Qt.KeepAspectRatio, Qt.SmoothTransformation)
                )

        self.lbl_count.setText(f"{state['idx'] + 1} / {len(active_list)}")

    def galeri_prev(self):
        state = self.galeri_state[self.active_galeri_tab]
        if state["images"]:
            state["idx"] = (state["idx"] - 1) % len(state["images"])
            self.tampil_gambar_galeri()

    def galeri_next(self):
        state = self.galeri_state[self.active_galeri_tab]
        if state["images"]:
            state["idx"] = (state["idx"] + 1) % len(state["images"])
            self.tampil_gambar_galeri()

    def galeri_del(self):
        state = self.galeri_state[self.active_galeri_tab]
        active_list = state["images"]
        if active_list:
            path_to_delete = active_list.pop(state["idx"])
            if os.path.exists(path_to_delete):
                os.remove(path_to_delete)

            engine_list = self.engine.captured_images[self.active_galeri_tab]
            if path_to_delete in engine_list:
                engine_list.remove(path_to_delete)

            state["idx"] = min(state["idx"], len(active_list) - 1) if active_list else 0
            self.update_tab_buttons_ui()
            self.tampil_gambar_galeri()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    jendela = ETLEDashboard()
    jendela.show()
    sys.exit(app.exec_())