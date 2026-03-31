import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import csv
import os
import time
import numpy as np

# Đường dẫn model
MODEL_PATH = 'hand_landmarker.task'

# Khởi tạo các tùy chọn cho Hand Landmarker
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

# Khởi tạo landmarker cho video
options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

# Cấu hình lưu dữ liệu
DATA_FILE = 'gestures_data.csv'
LABEL = input("Nhập tên cử chỉ muốn thu thập (ví dụ: 'Xin chào', 'Cảm ơn'): ")
SAMPLES_COUNT = 100 # Số lượng mẫu cho mỗi cử chỉ

def get_landmarks_normalized(hand_landmarks):
    # Lấy tọa độ tương đối so với cổ tay (landmark 0)
    wrist = hand_landmarks[0]
    data = []
    
    # Tính toán khoảng cách lớn nhất để chuẩn hóa tỷ lệ (scale invariant)
    max_dist = 0
    for lm in hand_landmarks:
        dist = np.sqrt((lm.x - wrist.x)**2 + (lm.y - wrist.y)**2)
        if dist > max_dist:
            max_dist = dist
            
    if max_dist == 0: max_dist = 1 # Tránh chia cho 0
    
    for lm in hand_landmarks:
        data.append((lm.x - wrist.x) / max_dist)
        data.append((lm.y - wrist.y) / max_dist)
    return data

def main():
    cap = cv2.VideoCapture(0)
    count = 0
    
    print(f"Bắt đầu thu thập dữ liệu cho: {LABEL}")
    print("Nhấn 's' để bắt đầu lưu mẫu, 'q' để thoát.")
    
    start_saving = False
    
    with HandLandmarker.create_from_options(options) as landmarker:
        while count < SAMPLES_COUNT:
            success, frame = cap.read()
            if not success: break
            
            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            
            # Thời gian thực cho Tasks API
            timestamp_ms = int(time.time() * 1000)
            results = landmarker.detect_for_video(mp_image, timestamp_ms)
            
            if results.hand_landmarks:
                hand_lms = results.hand_landmarks[0]
                # Vẽ landmarks để người dùng thấy
                for landmark in hand_lms:
                    x_pos = int(landmark.x * w)
                    y_pos = int(landmark.y * h)
                    cv2.circle(frame, (x_pos, y_pos), 5, (0, 255, 0), -1)
                
                if start_saving:
                    landmarks = get_landmarks_normalized(hand_lms)
                    # Lưu vào CSV với encoding utf-8 để hỗ trợ tiếng Việt
                    with open(DATA_FILE, 'a', newline='', encoding='utf-8') as f:
                        writer = csv.writer(f)
                        writer.writerow([LABEL] + landmarks)
                    count += 1
                    cv2.putText(frame, f"Samples: {count}/{SAMPLES_COUNT}", (10, 100), 
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            cv2.putText(frame, f"Label: {LABEL}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.imshow("Data Collection", frame)
            
            key = cv2.waitKey(1)
            if key == ord('s'):
                start_saving = True
            elif key == ord('q'):
                break
                
    print(f"Đã thu thập xong {count} mẫu cho '{LABEL}'.")
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
