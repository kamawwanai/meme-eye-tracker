import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import time
import sys
import os
import subprocess
from PyQt5.QtWidgets import QApplication, QMainWindow, QWidget, QLabel, QVBoxLayout, QPushButton, QFileDialog, QHBoxLayout
from PyQt5.QtCore import QThread, pyqtSignal, Qt, QTimer
from PyQt5.QtGui import QImage, QPixmap


class VideoThread(QThread):
    change_pixmap_signal = pyqtSignal(np.ndarray)
    warning_signal = pyqtSignal(bool, str)
    ready_signal = pyqtSignal()

    def __init__(self):
        super().__init__()
        self._run_flag = True
        self.calibration_started = False

        base_options = python.BaseOptions(model_asset_path='face_landmarker.task')
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.detector = vision.FaceLandmarker.create_from_options(options)

        self.calibration_frames_y = []
        self.calibration_frames_x = []
        self.calibrated = False
        self.frame_count = 0
        self.CALIBRATION_FRAMES = 90

        self.UP_THRESHOLD = 0.43
        self.DOWN_THRESHOLD = 0.53
        self.LEFT_THRESHOLD = 0.35
        self.RIGHT_THRESHOLD = 0.65

        self.distraction_start_time = None
        self.DISTRACTION_TIME_THRESHOLD = 2.5

    def start_calibration(self):
        self.calibration_started = True
        self.calibrated = False
        self.frame_count = 0
        self.calibration_frames_y = []
        self.calibration_frames_x = []

    def run(self):
        cap = cv2.VideoCapture(0)

        if cap.isOpened():
            self.ready_signal.emit()

        while self._run_flag:
            ret, frame = cap.read()
            if not ret:
                continue

            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

            result = self.detector.detect(mp_image)

            if result.face_landmarks:
                landmarks = result.face_landmarks[0]

                left_iris = landmarks[468]
                right_iris = landmarks[473]

                left_eye_indices = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
                right_eye_indices = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]

                left_eye_top = landmarks[159]
                left_eye_bottom = landmarks[145]
                right_eye_top = landmarks[386]
                right_eye_bottom = landmarks[374]

                left_eye_left = landmarks[33]
                left_eye_right = landmarks[133]
                right_eye_left = landmarks[362]
                right_eye_right = landmarks[263]

                left_iris_x = int(left_iris.x * w)
                left_iris_y = int(left_iris.y * h)
                right_iris_x = int(right_iris.x * w)
                right_iris_y = int(right_iris.y * h)

                left_eye_top_y = left_eye_top.y * h
                left_eye_bottom_y = left_eye_bottom.y * h
                right_eye_top_y = right_eye_top.y * h
                right_eye_bottom_y = right_eye_bottom.y * h

                left_eye_left_x = left_eye_left.x * w
                left_eye_right_x = left_eye_right.x * w
                right_eye_left_x = right_eye_left.x * w
                right_eye_right_x = right_eye_right.x * w

                left_eye_height = left_eye_bottom_y - left_eye_top_y
                right_eye_height = right_eye_bottom_y - right_eye_top_y

                left_eye_width = left_eye_right_x - left_eye_left_x
                right_eye_width = right_eye_right_x - right_eye_left_x

                left_iris_ratio_y = (left_iris_y - left_eye_top_y) / left_eye_height if left_eye_height > 0 else 0.5
                right_iris_ratio_y = (right_iris_y - right_eye_top_y) / right_eye_height if right_eye_height > 0 else 0.5
                avg_iris_ratio_y = (left_iris_ratio_y + right_iris_ratio_y) / 2

                left_iris_ratio_x = (left_iris_x - left_eye_left_x) / left_eye_width if left_eye_width > 0 else 0.5
                right_iris_ratio_x = (right_iris_x - right_eye_left_x) / right_eye_width if right_eye_width > 0 else 0.5
                avg_iris_ratio_x = (left_iris_ratio_x + right_iris_ratio_x) / 2

                left_eye_points = [[int(landmarks[i].x * w), int(landmarks[i].y * h)] for i in left_eye_indices]
                left_x_coords = [p[0] for p in left_eye_points]
                left_y_coords = [p[1] for p in left_eye_points]
                left_x_min, left_x_max = min(left_x_coords), max(left_x_coords)
                left_y_min, left_y_max = min(left_y_coords), max(left_y_coords)

                padding = 5
                left_x_min -= padding
                left_x_max += padding
                left_y_min -= padding
                left_y_max += padding

                cv2.rectangle(frame, (left_x_min, left_y_min), (left_x_max, left_y_max), (255, 0, 0), 2)

                right_eye_points = [[int(landmarks[i].x * w), int(landmarks[i].y * h)] for i in right_eye_indices]
                right_x_coords = [p[0] for p in right_eye_points]
                right_y_coords = [p[1] for p in right_eye_points]
                right_x_min, right_x_max = min(right_x_coords), max(right_x_coords)
                right_y_min, right_y_max = min(right_y_coords), max(right_y_coords)

                right_x_min -= padding
                right_x_max += padding
                right_y_min -= padding
                right_y_max += padding

                cv2.rectangle(frame, (right_x_min, right_y_min), (right_x_max, right_y_max), (255, 0, 0), 2)

                if self.calibration_started and not self.calibrated:
                    self.frame_count += 1
                    self.calibration_frames_y.append(avg_iris_ratio_y)
                    self.calibration_frames_x.append(avg_iris_ratio_x)

                    progress_percent = int((self.frame_count / self.CALIBRATION_FRAMES) * 100)

                    overlay = frame.copy()
                    cv2.rectangle(overlay, (0, 0), (w, 120), (0, 0, 0), -1)
                    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

                    cv2.putText(frame, "CALIBRATION", (int(w / 2 - 150), 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
                    cv2.putText(frame, "Look straight at the camera", (int(w / 2 - 200), 80),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

                    bar_x = int(w / 2 - 200)
                    bar_y = 95
                    bar_width = 400
                    bar_height = 15

                    progress_width = int((self.frame_count / self.CALIBRATION_FRAMES) * bar_width)
                    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), (100, 100, 100), 2)
                    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + progress_width, bar_y + bar_height), (0, 255, 255), -1)

                    cv2.putText(frame, f"{progress_percent}%", (bar_x + bar_width + 15, bar_y + 12),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

                    if self.frame_count >= self.CALIBRATION_FRAMES:
                        self.calibrated = True
                elif self.calibrated:
                    looking_center = True
                    direction = ""

                    if avg_iris_ratio_y < self.UP_THRESHOLD:
                        direction = "UP"
                        looking_center = False
                    elif avg_iris_ratio_y > self.DOWN_THRESHOLD:
                        direction = "DOWN"
                        looking_center = False

                    if avg_iris_ratio_x < self.LEFT_THRESHOLD:
                        direction = "LEFT" if not direction else direction + "+LEFT"
                        looking_center = False
                    elif avg_iris_ratio_x > self.RIGHT_THRESHOLD:
                        direction = "RIGHT" if not direction else direction + "+RIGHT"
                        looking_center = False

                    if looking_center:
                        self.distraction_start_time = None
                        self.warning_signal.emit(False, "")
                    else:
                        if self.distraction_start_time is None:
                            self.distraction_start_time = time.time()

                        distraction_duration = time.time() - self.distraction_start_time

                        if distraction_duration >= self.DISTRACTION_TIME_THRESHOLD:
                            self.warning_signal.emit(True, direction)
                        else:
                            self.warning_signal.emit(False, "")

            self.change_pixmap_signal.emit(frame)

        cap.release()

    def stop(self):
        self._run_flag = False
        self.wait()


class VideoWarningWindow(QWidget):
    def __init__(self, video_path, main_window):
        super().__init__()
        self.setWindowTitle("Warning")
        self.main_window = main_window

        temp_cap = cv2.VideoCapture(video_path)
        if temp_cap.isOpened():
            original_width = int(temp_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            original_height = int(temp_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            temp_cap.release()

            self.video_width = original_width // 2
            self.video_height = original_height // 2
        else:
            self.video_width = 540
            self.video_height = 400

        self.setFixedSize(self.video_width, self.video_height)
        self.setWindowFlags(Qt.WindowStaysOnTopHint)

        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)

        self.video_label = QLabel()
        self.video_label.setScaledContents(True)
        self.video_label.setFixedSize(self.video_width, self.video_height)
        layout.addWidget(self.video_label)

        self.setLayout(layout)

        self.video_path = video_path
        self.video_cap = None
        self.is_playing = False
        self.vlc_process = None
        self.should_be_playing = False

        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)

    def update_video_path(self, new_path):
        self.video_path = new_path

    def position_right_of_main(self):
        if self.main_window:
            main_geo = self.main_window.geometry()
            x = main_geo.x() + main_geo.width() + 10
            y = main_geo.y()
            self.move(x, y)

    def play_video(self):
        if self.should_be_playing:
            return

        if os.path.exists(self.video_path):
            self.should_be_playing = True

            if not self.is_playing:
                self.video_cap = cv2.VideoCapture(self.video_path)
                if self.video_cap.isOpened():
                    fps = self.video_cap.get(cv2.CAP_PROP_FPS)
                    if fps == 0:
                        fps = 30
                    self.timer.start(int(1000 / fps))
                    self.is_playing = True

                    self.position_right_of_main()
                    self.show()
                    self.start_audio()
                else:
                    print(f"ERROR: Cannot open video file: {self.video_path}")
        else:
            print(f"ERROR: Video file not found: {self.video_path}")

    def start_audio(self):
        if self.vlc_process is not None and self.vlc_process.poll() is None:
            print("VLC already running, skipping audio start")
            return

        try:
            vlc_paths = [
                r"C:\Program Files\VideoLAN\VLC\vlc.exe",
                r"C:\Program Files (x86)\VideoLAN\VLC\vlc.exe",
                "vlc"
            ]

            vlc_path = None
            for path in vlc_paths:
                if os.path.exists(path) or path == "vlc":
                    vlc_path = path
                    break

            if vlc_path:
                abs_video_path = os.path.abspath(self.video_path)
                self.vlc_process = subprocess.Popen([
                    vlc_path,
                    abs_video_path,
                    "--loop",
                    "--intf", "dummy",
                    "--no-video",
                    "--volume=256",
                    "--file-caching=300"
                ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == 'win32' else 0
                )
                print(f"Audio started via VLC (PID: {self.vlc_process.pid})")
            else:
                print("WARNING: VLC not found. Audio will not play.")
                print("Install VLC from: https://www.videolan.org/vlc/")
        except Exception as e:
            print(f"ERROR starting audio: {e}")

    def update_frame(self):
        if self.video_cap and self.video_cap.isOpened():
            ret, frame = self.video_cap.read()
            if ret:
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                h, w, ch = rgb_frame.shape
                bytes_per_line = ch * w
                qt_image = QImage(rgb_frame.data, w, h, bytes_per_line, QImage.Format_RGB888)
                pixmap = QPixmap.fromImage(qt_image)
                self.video_label.setPixmap(pixmap)
            else:
                self.video_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    def stop_video(self):
        if not self.should_be_playing:
            return

        self.should_be_playing = False

        if self.is_playing:
            self.timer.stop()
            if self.video_cap:
                self.video_cap.release()

            if self.vlc_process is not None and self.vlc_process.poll() is None:
                print(f"Stopping VLC (PID: {self.vlc_process.pid})")
                self.vlc_process.terminate()
                try:
                    self.vlc_process.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    self.vlc_process.kill()
                self.vlc_process = None
                print("Audio stopped")

            self.is_playing = False
            self.hide()

    def closeEvent(self, event):
        self.stop_video()
        event.accept()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Eye Tracker")

        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        layout = QVBoxLayout()
        layout.setContentsMargins(10, 10, 10, 10)

        self.video_label = QLabel()
        layout.addWidget(self.video_label)

        self.video_file_label = QLabel("No video selected")
        self.video_file_label.setStyleSheet("color: gray; font-size: 12px;")
        self.video_file_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.video_file_label)

        button_layout = QHBoxLayout()

        self.choose_video_button = QPushButton("Choose Warning Video")
        self.choose_video_button.setFixedHeight(40)
        self.choose_video_button.setStyleSheet("""
            QPushButton {
                background-color: #2196F3;
                color: white;
                font-size: 14px;
                font-weight: bold;
                border-radius: 5px;
            }
            QPushButton:hover {
                background-color: #1976D2;
            }
            QPushButton:pressed {
                background-color: #0D47A1;
            }
        """)
        self.choose_video_button.clicked.connect(self.choose_video)
        button_layout.addWidget(self.choose_video_button)

        self.calibrate_button = QPushButton("Start Calibration")
        self.calibrate_button.setFixedHeight(40)
        self.calibrate_button.setStyleSheet("""
            QPushButton {
                background-color: #4CAF50;
                color: white;
                font-size: 14px;
                font-weight: bold;
                border-radius: 5px;
            }
            QPushButton:hover {
                background-color: #45a049;
            }
            QPushButton:pressed {
                background-color: #3d8b40;
            }
            QPushButton:disabled {
                background-color: #cccccc;
                color: #666666;
            }
        """)
        self.calibrate_button.clicked.connect(self.on_calibrate_clicked)
        self.calibrate_button.setEnabled(False)
        button_layout.addWidget(self.calibrate_button)

        layout.addLayout(button_layout)

        central_widget.setLayout(layout)

        self.selected_video_path = None
        self.warning_window = None

        self.thread = VideoThread()
        self.thread.change_pixmap_signal.connect(self.update_image)
        self.thread.warning_signal.connect(self.handle_warning)
        self.thread.ready_signal.connect(self.on_camera_ready)
        self.thread.start()

    def choose_video(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Choose Warning Video",
            "",
            "Video Files (*.mp4 *.avi *.mov *.mkv *.flv *.wmv);;All Files (*)"
        )

        if file_path:
            self.selected_video_path = file_path
            file_name = os.path.basename(file_path)
            self.video_file_label.setText(f"Selected: {file_name}")
            self.video_file_label.setStyleSheet("color: green; font-size: 12px;")
            self.calibrate_button.setEnabled(True)

            self.warning_window = VideoWarningWindow(file_path, self)
            print(f"Video selected: {file_path}")

    def on_camera_ready(self):
        self.show()

    def on_calibrate_clicked(self):
        if self.selected_video_path:
            self.thread.start_calibration()
            self.choose_video_button.hide()
            self.calibrate_button.hide()
            self.video_file_label.hide()

    def update_image(self, cv_img):
        qt_img = self.convert_cv_qt(cv_img)
        self.video_label.setPixmap(qt_img)

        if not hasattr(self, '_resized'):
            self.resize(qt_img.width(), qt_img.height() + 100)
            self._resized = True

    def convert_cv_qt(self, cv_img):
        rgb_image = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        convert_to_Qt_format = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
        return QPixmap.fromImage(convert_to_Qt_format)

    def handle_warning(self, show, direction):
        if self.warning_window:
            if show:
                self.warning_window.play_video()
            else:
                self.warning_window.stop_video()

    def closeEvent(self, event):
        self.thread.stop()
        if self.warning_window:
            self.warning_window.close()
        event.accept()


if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = MainWindow()
    sys.exit(app.exec_())