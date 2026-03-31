import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import pickle
import os
import pyttsx3
import threading
import time
import queue
from gtts import gTTS
from playsound import playsound
import os
from PIL import Image, ImageDraw, ImageFont

# Khởi tạo Hàng đợi cho Text-to-Speech
speech_queue = queue.Queue()

def tts_worker():
    """Luồng chuyên trách để phát âm thanh tiếng Việt bằng Google TTS"""
    temp_file = "temp_speech.mp3"
    
    while True:
        text = speech_queue.get()
        if text is None: break
        try:
            # Tạo âm thanh từ Google TTS (ngôn ngữ tiếng Việt 'vi')
            tts = gTTS(text=text, lang='vi')
            
            # Lưu file tạm (vì playsound cần file vật lý)
            if os.path.exists(temp_file):
                try: os.remove(temp_file)
                except: pass # Đôi khi file đang bị khóa
                
            tts.save(temp_file)
            
            # Phát âm thanh (hàm này sẽ chặn luồng cho đến khi phát xong)
            playsound(temp_file)
            
        except Exception as e:
            print(f"Lỗi phát âm Google TTS: {e}")
        speech_queue.task_done()

# Khởi động luồng TTS
threading.Thread(target=tts_worker, daemon=True).start()

def speak(text):
    if speech_queue.qsize() < 3:
        speech_queue.put(text)

# Cấu hình đường dẫn
MODEL_FILE = 'gesture_model.p'
LANDMARKER_TASK = 'hand_landmarker.task'
# Đường dẫn font hỗ trợ tiếng Việt (Windows)
FONT_PATH = "C:/Windows/Fonts/arial.ttf"

# Khởi tạo MediaPipe Tasks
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

# Kết nối xương bàn tay
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (9, 10), (10, 11), (11, 12),
    (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17)
]

# Tải mô hình đã huấn luyện
gesture_model = None
if os.path.exists(MODEL_FILE):
    with open(MODEL_FILE, 'rb') as f:
        gesture_model = pickle.load(f)
    print("Đã tải mô hình nhận diện cử chỉ.")

def get_landmarks_normalized(hand_landmarks):
    wrist = hand_landmarks[0]
    data = []
    
    # Tính toán khoảng cách lớn nhất để chuẩn hóa tỷ lệ (giống collect_data.py)
    max_dist = 0
    for lm in hand_landmarks:
        dist = np.sqrt((lm.x - wrist.x)**2 + (lm.y - wrist.y)**2)
        if dist > max_dist:
            max_dist = dist
    if max_dist == 0: max_dist = 1
    
    for lm in hand_landmarks:
        data.append((lm.x - wrist.x) / max_dist)
        data.append((lm.y - wrist.y) / max_dist)
    return np.array(data).reshape(1, -1)

def put_vietnamese_text(img, text, position, font_size=30, color=(0, 255, 0)):
    """Hàm vẽ chữ tiếng Việt có dấu bằng Pillow"""
    img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    try:
        font = ImageFont.truetype(FONT_PATH, font_size)
    except:
        font = ImageFont.load_default()
    
    draw.text(position, text, font=font, fill=color)
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

def draw_styled_landmarks(frame, hand_landmarks):
    h, w, _ = frame.shape
    for connection in HAND_CONNECTIONS:
        p1 = (int(hand_landmarks[connection[0]].x * w), int(hand_landmarks[connection[0]].y * h))
        p2 = (int(hand_landmarks[connection[1]].x * w), int(hand_landmarks[connection[1]].y * h))
        cv2.line(frame, p1, p2, (200, 255, 200), 2)
    for i, lm in enumerate(hand_landmarks):
        cx, cy = int(lm.x * w), int(lm.y * h)
        color = (0, 255, 255) if i in [4, 8, 12, 16, 20] else (255, 100, 0)
        cv2.circle(frame, (cx, cy), 5, color, -1)

def draw_modern_ui(frame, display_gesture, confidence, fps, status_msg="Sẵn sàng"):
    """Vẽ giao diện HUD hiện đại tích hợp lên khung hình"""
    h, w, _ = frame.shape
    
    # 1. Vẽ Header Bar (Top) - Semi-transparent
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 60), (40, 40, 40), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
    
    # 2. Vẽ Footer Panel (Bottom) - Kết quả nhận diện
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - 100), (w, h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
    
    # 3. Vẽ Confidence Bar (Thanh độ tin cậy)
    bar_width = int(w * 0.4)
    bar_height = 15
    bar_x = (w - bar_width) // 2
    bar_y = h - 30
    
    # Vẽ nền thanh bar
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), (60, 60, 60), -1)
    # Vẽ giá trị thực tế (màu Gradient từ vàng sang xanh)
    current_bar_w = int(bar_width * confidence)
    color = (0, 255, 0) if confidence > 0.8 else (0, 255, 255)
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + current_bar_w, bar_y + bar_height), color, -1)
    
    # 4. Hiển thị Text bằng Pillow (Hỗ trợ tiếng Việt)
    frame = put_vietnamese_text(frame, "HỆ THỐNG PHIÊN DỊCH NGÔN NGỮ KÝ HIỆU", (20, 15), font_size=24, color=(0, 255, 255))
    frame = put_vietnamese_text(frame, f"FPS: {int(fps)}", (w - 120, 15), font_size=20, color=(200, 200, 200))
    
    # Hiển thị kết quả chính ở Footer
    res_text = f"KẾT QUẢ: {display_gesture}"
    frame = put_vietnamese_text(frame, res_text, (bar_x, h - 85), font_size=35, color=(255, 255, 255))
    frame = put_vietnamese_text(frame, f"Độ tin cậy: {int(confidence * 100)}%", (bar_x + bar_width + 10, bar_y - 5), font_size=18, color=(200, 200, 200))
    
    # Hiển thị trạng thái
    status_color = (0, 255, 0) if status_msg == "Đang nói..." else (255, 255, 255)
    frame = put_vietnamese_text(frame, f"Trạng thái: {status_msg}", (20, h - 40), font_size=18, color=status_color)
    
    return frame

def main():
    cap = cv2.VideoCapture(0)
    last_gesture = ""
    cooldown_time = 2.0
    last_speak_time = 0
    
    # FPS calculation
    prev_time = 0
    
    # Bộ lọc ổn định (Stability Filter)
    prediction_history = []
    STABILITY_WINDOW = 10 
    
    with HandLandmarker.create_from_options(options) as landmarker:
        print("Đang chạy... Nhấn 'q' để thoát.")
        while cap.isOpened():
            success, frame = cap.read()
            if not success: break
            
            # Tính toán FPS
            curr_time = time.time()
            fps = 1 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0
            prev_time = curr_time
            
            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            
            timestamp_ms = int(time.time() * 1000)
            results = landmarker.detect_for_video(mp_image, timestamp_ms)
            
            current_detected_gesture = "Chưa xác định"
            display_gesture = "Đang tìm tay..."
            confidence = 0
            status_msg = "Đang quét..."
            
            if results.hand_landmarks:
                hand_lms = results.hand_landmarks[0]
                draw_styled_landmarks(frame, hand_lms)
                status_msg = "Đã thấy bàn tay"
                
                if gesture_model:
                    data_normalized = get_landmarks_normalized(hand_lms)
                    
                    # Lấy xác suất dự đoán
                    prediction_proba = gesture_model.predict_proba(data_normalized)
                    confidence = np.max(prediction_proba)
                    
                    if confidence > 0.8: 
                        prediction = gesture_model.predict(data_normalized)
                        current_detected_gesture = str(prediction[0])
                    
                    # Thêm vào lịch sử để lọc nhiễu
                    prediction_history.append(current_detected_gesture)
                    if len(prediction_history) > STABILITY_WINDOW:
                        prediction_history.pop(0)
                        
                    from collections import Counter
                    most_common, count = Counter(prediction_history).most_common(1)[0]
                    
                    if count >= 8 and most_common != "Chưa xác định": 
                        display_gesture = most_common
                        
                        current_time = time.time()
                        if (display_gesture != last_gesture or (current_time - last_speak_time) > cooldown_time):
                            speak(display_gesture)
                            last_gesture = display_gesture
                            last_speak_time = current_time
                            status_msg = "Đang nói..."
                        else:
                            status_msg = "Nhận diện xong"
                    else:
                        display_gesture = "Đang phân tích..."
                else:
                    display_gesture = "Thiếu mô hình AI"
            
            # Vẽ giao diện Modern UI mới
            frame = draw_modern_ui(frame, display_gesture, confidence, fps, status_msg)
            
            cv2.imshow('Hand Gesture Recognition - AI HUD', frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
