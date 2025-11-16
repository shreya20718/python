import cv2
import mediapipe as mp
import numpy as np
import math
import os
from datetime import datetime
from collections import deque

class SpectacleFitter:
    def __init__(self):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            refine_landmarks=True,
            max_num_faces=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.frame_detected = False
        self.last_detection_state = False
        self.save_dir = "captures"
        os.makedirs(self.save_dir, exist_ok=True)
        self.px_per_mm = 3.5
        self.calibration_samples = []
        self.calibration_stable = False
        self.A_MIN = 40.0
        self.A_MAX = 62.0
        self.B_MIN = 25.0
        self.B_MAX = 50.0
        self.DBL_MIN = 14.0
        self.DBL_MAX = 24.0
        self.measurements = {"A": 0, "B": 0, "DBL": 0}
        self.measurement_buffer = {"A": deque(maxlen=40), "B": deque(maxlen=40), "DBL": deque(maxlen=40)}
        self.stable_measurements = {"A": 0, "B": 0, "DBL": 0}
        self.last_stable_measurements = {"A": 0, "B": 0, "DBL": 0}
        self.left_box_offset = {"x": 0, "y": 0}
        self.right_box_offset = {"x": 0, "y": 0}
        self.left_box_size = {"w": 0, "h": 0}
        self.right_box_size = {"w": 0, "h": 0}
        self.box_size_initialized = False
        self.dragging_box = None
        self.dragging_edge = None
        self.drag_start_pos = None
        self.left_lens_rect = None
        self.right_lens_rect = None
        self.left_line_thickness = 3
        self.right_line_thickness = 3
        self._mouse_callback_set = False
        self.detection_sensitivity = 3
        self.edge_drag_threshold = 12
        self.left_pupil_center = None
        self.right_pupil_center = None

    def calculate_ipd_calibration(self, landmarks, frame_width):
        try:
            left_iris = landmarks[468].x * frame_width
            right_iris = landmarks[473].x * frame_width
            ipd_pixels = abs(right_iris - left_iris)
            cal_from_ipd = ipd_pixels / 63.0
            left_outer = landmarks[33].x * frame_width
            right_outer = landmarks[263].x * frame_width
            eye_span_pixels = abs(right_outer - left_outer)
            cal_from_eye_span = eye_span_pixels / 95.0
            new_calibration = (cal_from_ipd * 0.9 + cal_from_eye_span * 0.1)
            if 0.8 < new_calibration < 8.0:
                self.calibration_samples.append(new_calibration)
                if len(self.calibration_samples) > 20:
                    self.calibration_samples.pop(0)
                if len(self.calibration_samples) >= 10:
                    self.px_per_mm = np.median(self.calibration_samples)
                    self.calibration_stable = True
                else:
                    self.px_per_mm = new_calibration
        except Exception as e:
            pass

    def detect_spectacles(self, image, landmarks):
        h, w, _ = image.shape
        try:
            left_outer = landmarks[33]
            right_outer = landmarks[263]
            left_top = landmarks[159]
            right_top = landmarks[386]
            left_bottom = landmarks[145]
            right_bottom = landmarks[374]
            l_x = int(left_outer.x * w)
            r_x = int(right_outer.x * w)
            top_y = int(min(left_top.y, right_top.y) * h)
            bottom_y = int(max(left_bottom.y, right_bottom.y) * h)
            pad = 55
            x_start = max(0, l_x - pad)
            x_end = min(w, r_x + pad)
            y_start = max(0, top_y - pad)
            y_end = min(h, bottom_y + pad)
            roi = image[y_start:y_end, x_start:x_end].copy()
            if roi.size == 0:
                return False
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(gray)
            blurred = cv2.GaussianBlur(enhanced, (5, 5), 0)
            edges = cv2.Canny(blurred, 25, 85)
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
            edges = cv2.dilate(edges, kernel, iterations=1)
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            significant_contours = []
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area > 180:
                    x, y, cw, ch = cv2.boundingRect(cnt)
                    aspect = float(cw) / ch if ch > 0 else 0
                    if 0.4 < aspect < 3.5:
                        significant_contours.append(cnt)
            edge_ratio = cv2.countNonZero(edges) / max(1, edges.size)
            std_dev = np.std(enhanced)
            if self.detection_sensitivity == 3:
                detected = (edge_ratio > 0.007 or len(significant_contours) >= 1 or std_dev > 18)
            elif self.detection_sensitivity == 2:
                detected = (edge_ratio > 0.011 and len(significant_contours) >= 1)
            else:
                detected = (edge_ratio > 0.014 and len(significant_contours) >= 2 and std_dev > 25)
            return detected
        except Exception as e:
            return False

    def calculate_precise_measurements(self, landmarks, frame_shape):
        h, w = frame_shape[:2]
        try:
            left_outer = landmarks[33].x * w
            left_inner = landmarks[133].x * w
            right_inner = landmarks[362].x * w
            right_outer = landmarks[263].x * w
            left_eye_width = abs(left_outer - left_inner)
            right_eye_width = abs(right_outer - right_inner)
            spectacle_scale_factor = 1.6
            A_left_px = left_eye_width * spectacle_scale_factor
            A_right_px = right_eye_width * spectacle_scale_factor
            left_top = landmarks[159].y * h
            left_bottom = landmarks[145].y * h
            right_top = landmarks[386].y * h
            right_bottom = landmarks[374].y * h
            left_eye_height = abs(left_bottom - left_top)
            right_eye_height = abs(right_bottom - right_top)
            spectacle_height_scale = 2.8
            B_left_px = left_eye_height * spectacle_height_scale
            B_right_px = right_eye_height * spectacle_height_scale
            left_inner_primary = landmarks[133].x * w
            right_inner_primary = landmarks[362].x * w
            inner_gap = abs(right_inner_primary - left_inner_primary)
            dbl_scale_factor = 0.5
            DBL_px = inner_gap * dbl_scale_factor
            DBL_px = max(DBL_px, self.DBL_MIN * self.px_per_mm)
            DBL_px = min(DBL_px, self.DBL_MAX * self.px_per_mm)
            A_px = (A_left_px + A_right_px) / 2.0
            B_px = (B_left_px + B_right_px) / 2.0
            self.measurement_buffer["A"].append(A_px)
            self.measurement_buffer["B"].append(B_px)
            self.measurement_buffer["DBL"].append(DBL_px)
            if len(self.measurement_buffer["A"]) >= 10:
                A_px_stable = np.median(self.measurement_buffer["A"])
                B_px_stable = np.median(self.measurement_buffer["B"])
                DBL_px_stable = np.median(self.measurement_buffer["DBL"])
            else:
                A_px_stable = np.mean(self.measurement_buffer["A"])
                B_px_stable = np.mean(self.measurement_buffer["B"])
                DBL_px_stable = np.mean(self.measurement_buffer["DBL"])
            self.measurements["A"] = A_px_stable
            self.measurements["B"] = B_px_stable
            self.measurements["DBL"] = DBL_px_stable
            self.stable_measurements["A"] = A_px_stable
            self.stable_measurements["B"] = B_px_stable
            self.stable_measurements["DBL"] = DBL_px_stable
            left_center_x = int((left_outer + left_inner) / 2)
            left_center_y = int((left_top + left_bottom) / 2)
            right_center_x = int((right_outer + right_inner) / 2)
            right_center_y = int((right_top + right_bottom) / 2)
            self.left_pupil_center = (int(landmarks[468].x * w), int(landmarks[468].y * h))
            self.right_pupil_center = (int(landmarks[473].x * w), int(landmarks[473].y * h))
            display_scale = 1.2
            return {
                "left_lens": (left_center_x, left_center_y, int(A_left_px * display_scale), int(B_left_px * display_scale)),
                "right_lens": (right_center_x, right_center_y, int(A_right_px * display_scale), int(B_right_px * display_scale)),
            }
        except Exception as e:
            return None

    def calculate_pupil_to_box_distance(self, pupil_y, box_top_y):
        distance_px = abs(pupil_y - box_top_y)
        distance_mm = distance_px / self.px_per_mm
        return distance_mm

    def format_measurement(self, value_mm):
        rounded = round(value_mm * 2) / 2
        if rounded == int(rounded):
            return str(int(rounded))
        else:
            return f"{rounded:.1f}"

    def draw_precise_boxes(self, frame, box_data):
        if not box_data:
            return
        A_mm = self.measurements["A"] / self.px_per_mm
        B_mm = self.measurements["B"] / self.px_per_mm
        DBL_mm = self.measurements["DBL"] / self.px_per_mm
        A_valid = self.A_MIN <= A_mm <= self.A_MAX
        B_valid = self.B_MIN <= B_mm <= self.B_MAX
        DBL_valid = self.DBL_MIN <= DBL_mm <= self.DBL_MAX
        box_color = (0, 255, 0) if self.frame_detected else (0, 165, 255)
        text_color = (0, 255, 0) if (A_valid and B_valid and DBL_valid) else (0, 165, 255)
        if not self.box_size_initialized:
            display_scale = 1.2
            self.left_box_size["w"] = int(self.measurements["A"] * display_scale)
            self.left_box_size["h"] = int(self.measurements["B"] * display_scale)
            self.right_box_size["w"] = int(self.measurements["A"] * display_scale)
            self.right_box_size["h"] = int(self.measurements["B"] * display_scale)
            self.box_size_initialized = True
        left_w = self.left_box_size["w"]
        left_h = self.left_box_size["h"]
        right_w = self.right_box_size["w"]
        right_h = self.right_box_size["h"]
        left_x, left_y, _, _ = box_data["left_lens"]
        left_x_display = left_x + self.left_box_offset["x"]
        left_y_display = left_y + self.left_box_offset["y"]
        left_x1 = int(left_x_display - left_w // 2)
        left_y1 = int(left_y_display - left_h // 2)
        left_x2 = int(left_x_display + left_w // 2)
        left_y2 = int(left_y_display + left_h // 2)
        cv2.rectangle(frame, (left_x1, left_y1), (left_x2, left_y2), box_color, self.left_line_thickness)
        self.left_lens_rect = (left_x1, left_y1, left_x2, left_y2)
        right_x, right_y, _, _ = box_data["right_lens"]
        right_x_display = right_x + self.right_box_offset["x"]
        right_y_display = right_y + self.right_box_offset["y"]
        right_x1 = int(right_x_display - right_w // 2)
        right_y1 = int(right_y_display - right_h // 2)
        right_x2 = int(right_x_display + right_w // 2)
        right_y2 = int(right_y_display + right_h // 2)
        cv2.rectangle(frame, (right_x1, right_y1), (right_x2, right_y2), box_color, self.right_line_thickness)
        self.right_lens_rect = (right_x1, right_y1, right_x2, right_y2)
        if self.left_pupil_center and self.right_pupil_center:
            left_pupil_dist_mm = self.calculate_pupil_to_box_distance(self.left_pupil_center[1], left_y1)
            right_pupil_dist_mm = self.calculate_pupil_to_box_distance(self.right_pupil_center[1], right_y1)
            left_dist_str = self.format_measurement(left_pupil_dist_mm)
            right_dist_str = self.format_measurement(right_pupil_dist_mm)
            cv2.circle(frame, self.left_pupil_center, 3, (255, 0, 255), -1)
            cv2.circle(frame, self.right_pupil_center, 3, (255, 0, 255), -1)
            cv2.line(frame, self.left_pupil_center, (self.left_pupil_center[0], left_y1), (255, 0, 255), 2)
            cv2.line(frame, self.right_pupil_center, (self.right_pupil_center[0], right_y1), (255, 0, 255), 2)
            cv2.putText(frame, f"{left_dist_str}mm", (self.left_pupil_center[0] + 10, (self.left_pupil_center[1] + left_y1) // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2)
            cv2.putText(frame, f"{right_dist_str}mm", (self.right_pupil_center[0] + 10, (self.right_pupil_center[1] + right_y1) // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2)
        A_str = self.format_measurement(A_mm)
        B_str = self.format_measurement(B_mm)
        DBL_str = self.format_measurement(DBL_mm)
        cv2.putText(frame, f"A: {A_str}mm", (left_x1, left_y1 - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_color, 2)
        cv2.putText(frame, f"B: {B_str}mm", (left_x1 - 85, left_y_display), cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_color, 2)
        center_x = int((left_x2 + right_x1) / 2)
        center_y = int((left_y1 + right_y1) / 2)
        cv2.putText(frame, f"DBL: {DBL_str}mm", (center_x - 50, center_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_color, 2)
        status_y = frame.shape[0] - 50
        if A_valid and B_valid and DBL_valid and self.frame_detected:
            status_text = f"A: {A_str}mm | B: {B_str}mm | DBL: {DBL_str}mm - VALID"
            cv2.putText(frame, status_text, (20, status_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        else:
            status_text = f"A: {A_str}mm | B: {B_str}mm | DBL: {DBL_str}mm"
            cv2.putText(frame, status_text, (20, status_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_color, 2)
        cv2.putText(frame, "Drag: box center to move, ANY edge to resize | c=frontal | s=side | r=reset | q=quit", (20, frame.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (200, 200, 200), 1)

    def calculate_wrap_angle(self, landmarks):
        try:
            left_temple = np.array([landmarks[454].x, landmarks[454].y, landmarks[454].z])
            right_temple = np.array([landmarks[234].x, landmarks[234].y, landmarks[234].z])
            diff = right_temple - left_temple
            wrap_angle = np.degrees(np.arctan2(abs(diff[2]), abs(diff[0])))
            wrap_angle = wrap_angle / 15.0
            return wrap_angle
        except:
            return 0.0

    def calculate_pantoscopic_tilt(self, landmarks):
        try:
            frame_top_left = landmarks[70]
            frame_top_right = landmarks[300]
            frame_top_y = (frame_top_left.y + frame_top_right.y) / 2
            frame_top_z = (frame_top_left.z + frame_top_right.z) / 2
            frame_bottom_left = landmarks[50]
            frame_bottom_right = landmarks[280]
            frame_bottom_y = (frame_bottom_left.y + frame_bottom_right.y) / 2
            frame_bottom_z = (frame_bottom_left.z + frame_bottom_right.z) / 2
            delta_y = frame_bottom_y - frame_top_y
            delta_z = frame_bottom_z - frame_top_z
            tilt_angle = np.degrees(np.arctan2(delta_z, delta_y))
            tilt_angle = abs(tilt_angle) / 15.0
            return tilt_angle
        except:
            return 0.0

    def save_capture(self, frame, kind, landmarks):
        h, w, _ = frame.shape
        left_eye = (int(landmarks[33].x * w), int(landmarks[33].y * h))
        right_eye = (int(landmarks[263].x * w), int(landmarks[263].y * h))
        pad = 60
        x1 = max(0, left_eye[0] - pad)
        x2 = min(w, right_eye[0] + pad)
        y1 = max(0, min(left_eye[1], right_eye[1]) - pad)
        y2 = min(h, max(left_eye[1], right_eye[1]) + pad)
        crop = frame[y1:y2, x1:x2]
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{self.save_dir}/{kind}_{timestamp}.jpg"
        cv2.imwrite(filename, crop)
        if kind == "frontal":
            A_mm = self.stable_measurements["A"] / self.px_per_mm
            B_mm = self.stable_measurements["B"] / self.px_per_mm
            DBL_mm = self.stable_measurements["DBL"] / self.px_per_mm
            A_valid = self.A_MIN <= A_mm <= self.A_MAX
            B_valid = self.B_MIN <= B_mm <= self.B_MAX
            DBL_valid = self.DBL_MIN <= DBL_mm <= self.DBL_MAX
            A_str = self.format_measurement(A_mm)
            B_str = self.format_measurement(B_mm)
            DBL_str = self.format_measurement(DBL_mm)
            pupil_dist_text = ""
            if self.left_pupil_center and self.left_lens_rect:
                left_dist = self.calculate_pupil_to_box_distance(self.left_pupil_center[1], self.left_lens_rect[1])
                right_dist = self.calculate_pupil_to_box_distance(self.right_pupil_center[1], self.right_lens_rect[1])
                pupil_dist_text = f"\n\nPUPIL TO BOX TOP DISTANCES:\n"
                pupil_dist_text += f"Left Eye:  {self.format_measurement(left_dist)}mm\n"
                pupil_dist_text += f"Right Eye: {self.format_measurement(right_dist)}mm\n"
            with open(f"{self.save_dir}/{kind}_{timestamp}.txt", "w") as f:
                f.write("FRONTAL VIEW - SPECTACLE MEASUREMENTS\n")
                f.write("=" * 40 + "\n\n")
                f.write(f"A (Lens Width):     {A_str}mm  [{'VALID' if A_valid else 'OUT OF RANGE'}]\n")
                f.write(f"B (Lens Height):    {B_str}mm  [{'VALID' if B_valid else 'OUT OF RANGE'}]\n")
                f.write(f"DBL (Bridge Width): {DBL_str}mm  [{'VALID' if DBL_valid else 'OUT OF RANGE'}]\n")
                if pupil_dist_text:
                    f.write(pupil_dist_text)
            print(f"Saved frontal: A={A_str}mm, B={B_str}mm, DBL={DBL_str}mm")
        elif kind == "side":
            wrap = self.calculate_wrap_angle(landmarks)
            tilt = self.calculate_pantoscopic_tilt(landmarks)
            wrap_str = self.format_measurement(wrap)
            tilt_str = self.format_measurement(tilt)
            with open(f"{self.save_dir}/{kind}_{timestamp}.txt", "w") as f:
                f.write("SIDE VIEW - SPECTACLE ANGLES\n")
                f.write("=" * 40 + "\n\n")
                f.write(f"Wrap Angle:        {wrap_str}deg\n")
                f.write(f"Pantoscopic Tilt:  {tilt_str}deg\n")
            print(f"Saved side: Wrap={wrap_str}deg, Tilt={tilt_str}deg")

def mouse_callback(event, x, y, flags, param):
    fitter = param
    tolerance = fitter.edge_drag_threshold
    if event == cv2.EVENT_LBUTTONDOWN:
        fitter.drag_start_pos = (x, y)
        if fitter.left_lens_rect:
            x1, y1, x2, y2 = fitter.left_lens_rect
            if abs(x - x1) < tolerance and abs(y - y1) < tolerance:
                fitter.dragging_edge = "left_topleft"
                return
            elif abs(x - x2) < tolerance and abs(y - y1) < tolerance:
                fitter.dragging_edge = "left_topright"
                return
            elif abs(x - x1) < tolerance and abs(y - y2) < tolerance:
                fitter.dragging_edge = "left_bottomleft"
                return
            elif abs(x - x2) < tolerance and abs(y - y2) < tolerance:
                fitter.dragging_edge = "left_bottomright"
                return
            elif abs(x - x1) < tolerance and y1 <= y <= y2:
                fitter.dragging_edge = "left_left"
                return
            elif abs(x - x2) < tolerance and y1 <= y <= y2:
                fitter.dragging_edge = "left_right"
                return
            elif abs(y - y1) < tolerance and x1 <= x <= x2:
                fitter.dragging_edge = "left_top"
                return
            elif abs(y - y2) < tolerance and x1 <= x <= x2:
                fitter.dragging_edge = "left_bottom"
                return
            elif x1 + 20 <= x <= x2 - 20 and y1 + 20 <= y <= y2 - 20:
                fitter.dragging_box = "left"
                return
        if fitter.right_lens_rect:
            x1, y1, x2, y2 = fitter.right_lens_rect
            if abs(x - x1) < tolerance and abs(y - y1) < tolerance:
                fitter.dragging_edge = "right_topleft"
                return
            elif abs(x - x2) < tolerance and abs(y - y1) < tolerance:
                fitter.dragging_edge = "right_topright"
                return
            elif abs(x - x1) < tolerance and abs(y - y2) < tolerance:
                fitter.dragging_edge = "right_bottomleft"
                return
            elif abs(x - x2) < tolerance and abs(y - y2) < tolerance:
                fitter.dragging_edge = "right_bottomright"
                return
            elif abs(x - x1) < tolerance and y1 <= y <= y2:
                fitter.dragging_edge = "right_left"
                return
            elif abs(x - x2) < tolerance and y1 <= y <= y2:
                fitter.dragging_edge = "right_right"
                return
            elif abs(y - y1) < tolerance and x1 <= x <= x2:
                fitter.dragging_edge = "right_top"
                return
            elif abs(y - y2) < tolerance and x1 <= x <= x2:
                fitter.dragging_edge = "right_bottom"
                return
            elif x1 + 20 <= x <= x2 - 20 and y1 + 20 <= y <= y2 - 20:
                fitter.dragging_box = "right"
                return
    elif event == cv2.EVENT_MOUSEMOVE:
        if fitter.dragging_box and fitter.drag_start_pos:
            dx = x - fitter.drag_start_pos[0]
            dy = y - fitter.drag_start_pos[1]
            if fitter.dragging_box == "left":
                fitter.left_box_offset["x"] += dx
                fitter.left_box_offset["y"] += dy
            elif fitter.dragging_box == "right":
                fitter.right_box_offset["x"] += dx
                fitter.right_box_offset["y"] += dy
            fitter.drag_start_pos = (x, y)
        elif fitter.dragging_edge and fitter.drag_start_pos:
            dx = x - fitter.drag_start_pos[0]
            dy = y - fitter.drag_start_pos[1]
            if "left_" in fitter.dragging_edge:
                if fitter.dragging_edge == "left_left":
                    fitter.left_box_size["w"] = max(30, fitter.left_box_size["w"] - dx)
                    fitter.left_box_offset["x"] -= dx // 2
                elif fitter.dragging_edge == "left_right":
                    fitter.left_box_size["w"] = max(30, fitter.left_box_size["w"] + dx)
                    fitter.left_box_offset["x"] += dx // 2
                elif fitter.dragging_edge == "left_top":
                    fitter.left_box_size["h"] = max(30, fitter.left_box_size["h"] - dy)
                    fitter.left_box_offset["y"] -= dy // 2
                elif fitter.dragging_edge == "left_bottom":
                    fitter.left_box_size["h"] = max(30, fitter.left_box_size["h"] + dy)
                    fitter.left_box_offset["y"] += dy // 2
                elif fitter.dragging_edge == "left_topleft":
                    fitter.left_box_size["w"] = max(30, fitter.left_box_size["w"] - dx)
                    fitter.left_box_size["h"] = max(30, fitter.left_box_size["h"] - dy)
                    fitter.left_box_offset["x"] -= dx // 2
                    fitter.left_box_offset["y"] -= dy // 2
                elif fitter.dragging_edge == "left_topright":
                    fitter.left_box_size["w"] = max(30, fitter.left_box_size["w"] + dx)
                    fitter.left_box_size["h"] = max(30, fitter.left_box_size["h"] - dy)
                    fitter.left_box_offset["x"] += dx // 2
                    fitter.left_box_offset["y"] -= dy // 2
                elif fitter.dragging_edge == "left_bottomleft":
                    fitter.left_box_size["w"] = max(30, fitter.left_box_size["w"] - dx)
                    fitter.left_box_size["h"] = max(30, fitter.left_box_size["h"] + dy)
                    fitter.left_box_offset["x"] -= dx // 2
                    fitter.left_box_offset["y"] += dy // 2
                elif fitter.dragging_edge == "left_bottomright":
                    fitter.left_box_size["w"] = max(30, fitter.left_box_size["w"] + dx)
                    fitter.left_box_size["h"] = max(30, fitter.left_box_size["h"] + dy)
                    fitter.left_box_offset["x"] += dx // 2
                    fitter.left_box_offset["y"] += dy // 2
            elif "right_" in fitter.dragging_edge:
                if fitter.dragging_edge == "right_left":
                    fitter.right_box_size["w"] = max(30, fitter.right_box_size["w"] - dx)
                    fitter.right_box_offset["x"] -= dx // 2
                elif fitter.dragging_edge == "right_right":
                    fitter.right_box_size["w"] = max(30, fitter.right_box_size["w"] + dx)
                    fitter.right_box_offset["x"] += dx // 2
                elif fitter.dragging_edge == "right_top":
                    fitter.right_box_size["h"] = max(30, fitter.right_box_size["h"] - dy)
                    fitter.right_box_offset["y"] -= dy // 2
                elif fitter.dragging_edge == "right_bottom":
                    fitter.right_box_size["h"] = max(30, fitter.right_box_size["h"] + dy)
                    fitter.right_box_offset["y"] += dy // 2
                elif fitter.dragging_edge == "right_topleft":
                    fitter.right_box_size["w"] = max(30, fitter.right_box_size["w"] - dx)
                    fitter.right_box_size["h"] = max(30, fitter.right_box_size["h"] - dy)
                    fitter.right_box_offset["x"] -= dx // 2
                    fitter.right_box_offset["y"] -= dy // 2
                elif fitter.dragging_edge == "right_topright":
                    fitter.right_box_size["w"] = max(30, fitter.right_box_size["w"] + dx)
                    fitter.right_box_size["h"] = max(30, fitter.right_box_size["h"] - dy)
                    fitter.right_box_offset["x"] += dx // 2
                    fitter.right_box_offset["y"] -= dy // 2
                elif fitter.dragging_edge == "right_bottomleft":
                    fitter.right_box_size["w"] = max(30, fitter.right_box_size["w"] - dx)
                    fitter.right_box_size["h"] = max(30, fitter.right_box_size["h"] + dy)
                    fitter.right_box_offset["x"] -= dx // 2
                    fitter.right_box_offset["y"] += dy // 2
                elif fitter.dragging_edge == "right_bottomright":
                    fitter.right_box_size["w"] = max(30, fitter.right_box_size["w"] + dx)
                    fitter.right_box_size["h"] = max(30, fitter.right_box_size["h"] + dy)
                    fitter.right_box_offset["x"] += dx // 2
                    fitter.right_box_offset["y"] += dy // 2
            fitter.drag_start_pos = (x, y)
    elif event == cv2.EVENT_LBUTTONUP:
        fitter.dragging_box = None
        fitter.dragging_edge = None
        fitter.drag_start_pos = None

def main():
    fitter = SpectacleFitter()
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open webcam.")
        return
    print("=" * 70)
    print("SPECTACLE MEASUREMENT SYSTEM - UNIFIED VERSION")
    print("=" * 70)
    print("\nMEASUREMENTS (mm):")
    print("  A (Lens Width):  40-62")
    print("  B (Lens Height): 25-50")
    print("  DBL (Bridge):    14-24")
    print("\nCONTROLS:")
    print("  'c' = Capture FRONTAL (A, B, DBL)")
    print("  's' = Capture SIDE 90 degrees (Wrap Angle, Pantoscopic Tilt)")
    print("  'r' = Reset box positions")
    print("  'q' = Quit")
    print("  Mouse: Drag center to move, drag ANY edge or corner to resize")
    print("\nNEW FEATURE:")
    print("  Purple lines show distance from pupil center to box top edge")
    print("=" * 70 + "\n")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = fitter.face_mesh.process(rgb)
        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0].landmark
            fitter.calculate_ipd_calibration(landmarks, frame.shape[1])
            detected = fitter.detect_spectacles(frame, landmarks)
            if detected != fitter.last_detection_state:
                fitter.frame_detected = detected
                if detected:
                    print("SPECTACLES DETECTED")
                else:
                    print("SPECTACLES NOT DETECTED")
                fitter.last_detection_state = detected
            if fitter.frame_detected:
                box_data = fitter.calculate_precise_measurements(landmarks, frame.shape)
                if box_data:
                    fitter.draw_precise_boxes(frame, box_data)
                cv2.putText(frame, "FRAME DETECTED", (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            else:
                cv2.putText(frame, "NO FRAME DETECTED", (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            cal_status = "Stable" if fitter.calibration_stable else f"{len(fitter.calibration_samples)}/10"
            cv2.putText(frame, f"Calibration: {cal_status}", (frame.shape[1] - 350, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        else:
            if fitter.frame_detected:
                print("FACE LOST")
            fitter.frame_detected = False
            fitter.last_detection_state = False
            cv2.putText(frame, "NO FACE DETECTED", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        cv2.imshow("Spectacle Fitter", frame)
        if not fitter._mouse_callback_set:
            cv2.setMouseCallback("Spectacle Fitter", mouse_callback, fitter)
            fitter._mouse_callback_set = True
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c') and results.multi_face_landmarks:
            if fitter.frame_detected:
                fitter.save_capture(frame, "frontal", landmarks)
            else:
                print("Cannot capture: Frame not detected")
        elif key == ord('s') and results.multi_face_landmarks:
            if fitter.frame_detected:
                fitter.save_capture(frame, "side", landmarks)
            else:
                print("Cannot capture: Frame not detected")
        elif key == ord('r'):
            fitter.left_box_offset = {"x": 0, "y": 0}
            fitter.right_box_offset = {"x": 0, "y": 0}
            fitter.left_box_size = {"w": 0, "h": 0}
            fitter.right_box_size = {"w": 0, "h": 0}
            fitter.box_size_initialized = False
            print("Box positions reset")
    cap.release()
    cv2.destroyAllWindows()
    print("Exiting Spectacle Fitter Tool")

if __name__ == "__main__":
    main()
