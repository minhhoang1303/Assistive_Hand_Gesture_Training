import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import pickle
import os
import threading
import time
import queue
import csv
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from gtts import gTTS
from playsound import playsound
from PIL import Image, ImageDraw, ImageFont, ImageTk
import customtkinter as ctk
import tkinter as tk

# ================= CONFIGURATION =================
MODEL_FILE = 'gesture_model.p'
DATA_FILE = 'gestures_data.csv'
LANDMARKER_TASK = 'hand_landmarker.task'

# UI Theme
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

# MediaPipe Config
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=LANDMARKER_TASK),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

# Hand Skeleton Connections (Grouped by parts for better styling)
FINGER_PARTS = {
    'thumb': [(0, 1), (1, 2), (2, 3), (3, 4)],
    'index': [(5, 6), (6, 7), (7, 8)],
    'middle': [(9, 10), (10, 11), (11, 12)],
    'ring': [(13, 14), (14, 15), (15, 16)],
    'pinky': [(17, 18), (18, 19), (19, 20)],
    'palm': [(0, 5), (5, 9), (9, 13), (13, 17), (0, 17)]
}

# Colors (BGR)
COLORS = {
    'thumb': (255, 0, 255),   # Magenta
    'index': (0, 255, 255),   # Cyan
    'middle': (0, 255, 0),    # Green
    'ring': (255, 255, 0),    # Yellow
    'pinky': (0, 0, 255),     # Red
    'palm': (200, 200, 200),  # Light Grey
    'points': (255, 255, 255) # White
}

# ================= APP CLASS =================
class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("AI Hand Gesture Recognition System")
        self.geometry("1100x700")

        # Global Logic States
        self.current_mode = "NHẬN DIỆN"
        self.gesture_model = None
        self.is_collecting = False
        self.collect_label = ""
        self.samples_count = 0
        self.SAMPLES_TARGET = 100
        self.speech_queue = queue.Queue()
        self.last_gesture = ""
        self.last_speak_time = 0
        self.prediction_history = []
        
        self.load_model()
        self.setup_gui()
        self.setup_tts()
        
        # Camera Thread Control
        self.stop_thread = False
        self.cap = cv2.VideoCapture(0)
        self.current_tk_image = None
        
        # Luồng xử lý camera
        self.thread = threading.Thread(target=self.camera_loop, daemon=True)
        self.thread.start()
        
        # Bắt đầu vòng lặp cập nhật giao diện (Main Thread)
        self.update_gui_loop()

    def load_model(self):
        if os.path.exists(MODEL_FILE):
            with open(MODEL_FILE, 'rb') as f:
                self.gesture_model = pickle.load(f)
            return True
        return False

    def setup_gui(self):
        # Grid layout 1x2 (Sidebar and Main)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # 1. SIDEBAR
        self.sidebar_frame = ctk.CTkFrame(self, width=200, corner_radius=0)
        self.sidebar_frame.grid(row=0, column=0, sticky="nsew")
        self.sidebar_frame.grid_rowconfigure(5, weight=1)

        self.logo_label = ctk.CTkLabel(self.sidebar_frame, text="AI HAND HUD", font=ctk.CTkFont(size=20, weight="bold"))
        self.logo_label.grid(row=0, column=0, padx=20, pady=(20, 10))

        self.mode_label = ctk.CTkLabel(self.sidebar_frame, text="CHỌN CHẾ ĐỘ:", anchor="w")
        self.mode_label.grid(row=1, column=0, padx=20, pady=(20, 0))

        self.btn_run = ctk.CTkButton(self.sidebar_frame, text="NHẬN DIỆN", command=lambda: self.set_mode("NHẬN DIỆN"))
        self.btn_run.grid(row=2, column=0, padx=20, pady=10)

        self.btn_collect = ctk.CTkButton(self.sidebar_frame, text="THU THẬP MẪU", command=lambda: self.set_mode("THU THẬP"))
        self.btn_collect.grid(row=3, column=0, padx=20, pady=10)

        self.btn_train = ctk.CTkButton(self.sidebar_frame, text="HUẤN LUYỆN AI", command=lambda: self.train_model())
        self.btn_train.grid(row=4, column=0, padx=20, pady=10)

        self.appearance_mode_label = ctk.CTkLabel(self.sidebar_frame, text="Chế độ:", anchor="w")
        self.appearance_mode_label.grid(row=6, column=0, padx=20, pady=(10, 0))
        self.appearance_mode_optionemenu = ctk.CTkOptionMenu(self.sidebar_frame, values=["Dark", "Light"], command=self.change_appearance_mode_event)
        self.appearance_mode_optionemenu.grid(row=7, column=0, padx=20, pady=(10, 20))

        # 2. MAIN AREA (CAMERA & CONTROLS)
        self.main_frame = ctk.CTkFrame(self)
        self.main_frame.grid(row=0, column=1, padx=20, pady=20, sticky="nsew")
        self.main_frame.grid_columnconfigure(0, weight=1)
        self.main_frame.grid_rowconfigure(0, weight=1)

        # Camera Display
        self.video_label = ctk.CTkLabel(self.main_frame, text="")
        self.video_label.grid(row=0, column=0, padx=10, pady=10, sticky="nsew")

        # Info & Controls Panel
        self.info_frame = ctk.CTkFrame(self.main_frame, height=150)
        self.info_frame.grid(row=1, column=0, padx=10, pady=10, sticky="ew")
        self.info_frame.grid_columnconfigure(1, weight=1)

        self.status_label = ctk.CTkLabel(self.info_frame, text="KẾT QUẢ:", font=ctk.CTkFont(size=24, weight="bold"))
        self.status_label.grid(row=0, column=0, padx=20, pady=10, sticky="w")
        
        self.result_value = ctk.CTkLabel(self.info_frame, text="Chưa có", text_color="#00FF00", font=ctk.CTkFont(size=30, weight="bold"))
        self.result_value.grid(row=0, column=1, padx=20, pady=10, sticky="w")

        # Progress bar for collection
        self.progress_bar = ctk.CTkProgressBar(self.info_frame)
        self.progress_bar.grid(row=1, column=0, columnspan=2, padx=20, pady=10, sticky="ew")
        self.progress_bar.set(0)

        # Collection Controls (Visible only in Collect mode)
        self.collect_frame = ctk.CTkFrame(self.info_frame, fg_color="transparent")
        self.collect_frame.grid(row=2, column=0, columnspan=2, padx=10, pady=10, sticky="ew")
        
        self.label_entry = ctk.CTkEntry(self.collect_frame, placeholder_text="Tên cử chỉ mới...", width=200)
        self.label_entry.grid(row=0, column=0, padx=10, pady=5)
        
        self.btn_start_stop = ctk.CTkButton(self.collect_frame, text="BẮT ĐẦU LƯU (S)", fg_color="orange", command=self.toggle_collect)
        self.btn_start_stop.grid(row=0, column=1, padx=10, pady=5)
        
        self.log_text = ctk.CTkLabel(self.info_frame, text="Hệ thống đã sẵn sàng", font=ctk.CTkFont(size=12))
        self.log_text.grid(row=3, column=0, columnspan=2, padx=20, pady=(0, 10), sticky="w")

    def set_mode(self, mode):
        self.current_mode = mode
        self.is_collecting = False
        self.btn_start_stop.configure(text="BẮT ĐẦU LƯU (S)", fg_color="orange")
        self.log_text.configure(text=f"Đã chuyển sang chế độ: {mode}")
        if mode != "THU THẬP":
            self.progress_bar.set(0)

    def toggle_collect(self):
        if not self.is_collecting:
            label = self.label_entry.get().strip()
            if not label:
                self.log_text.configure(text="Lỗi: Vui lòng nhập tên cử chỉ!")
                return
            self.collect_label = label
            self.samples_count = 0
            self.is_collecting = True
            self.btn_start_stop.configure(text="ĐANG LƯU... (S)", fg_color="red")
            self.log_text.configure(text=f"Đang thu thập mẫu cho: {label}")
        else:
            self.is_collecting = False
            self.btn_start_stop.configure(text="BẮT ĐẦU LƯU (S)", fg_color="orange")

    def train_model(self):
        def train_task():
            try:
                self.log_text.configure(text="Đang đọc dữ liệu từ CSV...")
                df = pd.read_csv(DATA_FILE, header=None, encoding='utf-8')
                classes = df[0].unique()
                if len(classes) < 2:
                    self.log_text.configure(text="Lỗi: Cần ít nhất 2 cử chỉ để huấn luyện!")
                    return
                
                X = df.iloc[:, 1:].values
                y = df.iloc[:, 0].values
                X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y)
                
                self.log_text.configure(text="Đang huấn luyện bộ não AI...")
                model = RandomForestClassifier(n_estimators=200, max_depth=20, class_weight='balanced')
                model.fit(X_train, y_train)
                
                with open(MODEL_FILE, 'wb') as f:
                    pickle.dump(model, f)
                
                self.load_model()
                acc = model.score(X_test, y_test) * 100
                self.log_text.configure(text=f"Huấn luyện xong! Độ chính xác: {acc:.1f}%")
            except Exception as e:
                self.log_text.configure(text=f"Lỗi huấn luyện: {str(e)}")

        threading.Thread(target=train_task, daemon=True).start()

    def change_appearance_mode_event(self, new_appearance_mode: str):
        ctk.set_appearance_mode(new_appearance_mode)

    # ================= TTS LOGIC =================
    def setup_tts(self):
        def tts_worker():
            temp_file = "temp_speech.mp3"
            while True:
                text = self.speech_queue.get()
                if text is None: break
                try:
                    tts = gTTS(text=text, lang='vi')
                    if os.path.exists(temp_file):
                        try: os.remove(temp_file)
                        except: pass
                    tts.save(temp_file)
                    playsound(temp_file)
                except: pass
                self.speech_queue.task_done()
        threading.Thread(target=tts_worker, daemon=True).start()

    def speak(self, text):
        if self.speech_queue.qsize() < 2:
            self.speech_queue.put(text)

    def update_gui_loop(self):
        """Cập nhật giao diện từ luồng chính (Main Thread) để tránh nháy hình"""
        if self.current_tk_image:
            self.video_label.configure(image=self.current_tk_image)
        
        if not self.stop_thread:
            self.after(10, self.update_gui_loop)

    # ================= CAMERA LOOP =================
    def camera_loop(self):
        with HandLandmarker.create_from_options(options) as landmarker:
            while not self.stop_thread:
                success, frame = self.cap.read()
                if not success: break
                
                frame = cv2.flip(frame, 1)
                h, w, _ = frame.shape
                
                # Resize bằng OpenCV nhanh hơn PIL
                display_w, display_h = 700, 450
                frame_resized = cv2.resize(frame, (display_w, display_h))
                
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                
                results = landmarker.detect_for_video(mp_image, int(time.time() * 1000))
                
                if results.hand_landmarks:
                    hand_lms = results.hand_landmarks[0]
                    # Vẽ khung xương chuyên nghiệp (Finger-by-finger colors)
                    for part, connections in FINGER_PARTS.items():
                        color = COLORS[part]
                        for conn in connections:
                            p1 = (int(hand_lms[conn[0]].x * display_w), int(hand_lms[conn[0]].y * display_h))
                            p2 = (int(hand_lms[conn[1]].x * display_w), int(hand_lms[conn[1]].y * display_h))
                            cv2.line(frame_resized, p1, p2, color, 3) # Đường dày hơn
                    
                    # Điểm mốc (Landmarks with borders)
                    for i, lm in enumerate(hand_lms):
                        cx, cy = int(lm.x*display_w), int(lm.y*display_h)
                        # Vẽ viền ngoài
                        cv2.circle(frame_resized, (cx, cy), 5, (255, 255, 255), -1)
                        # Vẽ điểm màu bên trong
                        color = (0, 0, 0)
                        if i in [4, 8, 12, 16, 20]: color = (0, 255, 0) # Đầu ngón tay màu xanh
                        else: color = (255, 100, 0) # Các khớp màu cam
                        cv2.circle(frame_resized, (cx, cy), 3, color, -1)

                    # LOGIC NHẬN DIỆN/THU THẬP
                    if self.current_mode == "NHẬN DIỆN" and self.gesture_model:
                        data = self.get_landmarks_normalized(hand_lms)
                        probs = self.gesture_model.predict_proba(data)
                        confidence = np.max(probs)
                        
                        pred = "Chưa xác định"
                        if confidence > 0.8:
                            pred = str(self.gesture_model.predict(data)[0])
                        
                        self.prediction_history.append(pred)
                        if len(self.prediction_history) > 10: self.prediction_history.pop(0)
                        
                        from collections import Counter
                        most_common, count = Counter(self.prediction_history).most_common(1)[0]
                        if count >= 8 and most_common != "Chưa xác định":
                            self.result_value.configure(text=most_common)
                            if most_common != self.last_gesture or (time.time() - self.last_speak_time > 2.0):
                                self.speak(most_common)
                                self.last_gesture = most_common
                                self.last_speak_time = time.time()
                        else:
                            self.result_value.configure(text="Đang phân tích...")
                    
                    elif self.current_mode == "THU THẬP" and self.is_collecting:
                        if self.samples_count < self.SAMPLES_TARGET:
                            data = self.get_landmarks_normalized(hand_lms).flatten().tolist()
                            with open(DATA_FILE, 'a', newline='', encoding='utf-8') as f:
                                csv.writer(f).writerow([self.collect_label] + data)
                            self.samples_count += 1
                            self.progress_bar.set(self.samples_count / self.SAMPLES_TARGET)
                        else:
                            self.is_collecting = False
                            self.btn_start_stop.configure(text="XONG!", fg_color="green")
                            self.log_text.configure(text="Đã thu thập xong mẫu. Hãy huấn luyện AI.")

                # Chuyển đổi frame sang định dạng Tkinter (Lưu vào biến trung gian)
                img = Image.fromarray(cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB))
                self.current_tk_image = ImageTk.PhotoImage(image=img)

    def get_landmarks_normalized(self, hand_landmarks):
        wrist = hand_landmarks[0]
        data = []
        max_dist = 0
        for lm in hand_landmarks:
            dist = np.sqrt((lm.x - wrist.x)**2 + (lm.y - wrist.y)**2)
            if dist > max_dist: max_dist = dist
        if max_dist == 0: max_dist = 1
        for lm in hand_landmarks:
            data.append((lm.x - wrist.x) / max_dist)
            data.append((lm.y - wrist.y) / max_dist)
        return np.array(data).reshape(1, -1)

    def on_closing(self):
        self.stop_thread = True
        self.cap.release()
        self.destroy()

if __name__ == "__main__":
    app = App()
    app.protocol("WM_DELETE_WINDOW", app.on_closing)
    app.mainloop()
