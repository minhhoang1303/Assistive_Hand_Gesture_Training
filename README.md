# Hệ Thống Nhận Diện Cử Chỉ Tay
## Dành Cho Người Khuyết Tật

## Mục Tiêu
Xây dựng hệ thống AI nhận diện cử chỉ tay bằng Camera, giúp người khuyết tật điều khiển máy tính hoặc giao tiếp qua các cử chỉ.

---

## Cấu Trúc Dự Án

```
Huan_luyen_cu_chi_tay_nguoi_khuyet_tat/
├── main.py              # Chương trình chính (GUI + Nhận diện)
├── collect_data.py      # Thu thập mẫu cử chỉ mới
├── train_model.py       # Huấn luyện mô hình
├── download_model.py    # Tải model MediaPipe
│
├── gestures_data.csv    # Dữ liệu cử chỉ (tự tạo)
├── gesture_model.p      # Model đã train (tự tạo)
├── hand_landmarker.task # Model MediaPipe (tự tải)
│
├── requirements.txt     # Thư viện cần cài
└── README.md           # Hướng dẫn sử dụng
```

---

## Cách Hoạt Động

```
┌──────────────────────────────────────────────────────────────┐
│                        CAMERA                                │
│                    (Webcam 0)                                │
└─────────────────────────┬────────────────────────────────────┘
                          ▼
┌──────────────────────────────────────────────────────────────┐
│              MEDIAPIPE HAND LANDMARKER                       │
│           Nhận diện 21 điểm mốc trên bàn tay               │
│                                                              │
│              8 (index tip)                                  │
│              │                                               │
│         ┌────┴────┐                                         │
│         5    9    13   ← Các khớp ngón tay                 │
│         │    │    │                                         │
│         └────┴────┘                                         │
│         0 (cổ tay)                                          │
└─────────────────────────┬────────────────────────────────────┘
                          ▼
┌──────────────────────────────────────────────────────────────┐
│              TRÍCH XUẤT ĐẶC TRƯNG                          │
│                                                              │
│   21 landmarks × 2 (x, y) = 42 features                     │
│   → Chuẩn hóa theo khoảng cách cổ tay                      │
└─────────────────────────┬────────────────────────────────────┘
                          ▼
┌──────────────────────────────────────────────────────────────┐
│           RANDOM FOREST CLASSIFIER                           │
│                                                              │
│   Đầu vào: 42 features                                      │
│   Đầu ra: Tên cử chỉ (ví dụ: "Xin chào", "Cảm ơn")        │
│                                                              │
│   n_estimators=200, max_depth=20                            │
└─────────────────────────┬────────────────────────────────────┘
                          ▼
┌──────────────────────────────────────────────────────────────┐
│                   GIAO DIỆN + TTS                           │
│                                                              │
│   • Hiển thị camera với khung xương bàn tay                 │
│   • Giao diện CustomTkinter                                  │
│   • Đọc lên kết quả bằng tiếng Việt (gTTS)                 │
└──────────────────────────────────────────────────────────────┘
```

---

## Cài Đặt

### 1. Cài Thư Viện

```bash
pip install opencv-python mediapipe numpy scikit-learn pandas pickle customtkinter gtts playsound Pillow
```

### 2. Tải Model MediaPipe

```bash
python download_model.py
```

Hoặc tải thủ công:
1. Vào https://storage.googleapis.com/mediapipe-models/
2. Tìm `hand_landmarker`
3. Tải file `.task`
4. Đặt tên `hand_landmarker.task`

---

## Hướng Dẫn Sử Dụng

### Bước 1: Thu Thập Mẫu Cử Chỉ

Chạy file riêng để thu thập mẫu:

```bash
python collect_data.py
```

**Cách sử dụng:**
1. Nhập tên cử chỉ (ví dụ: "Xin chào")
2. Đưa tay vào camera
3. Nhấn **'s'** để bắt đầu lưu (100 mẫu)
4. Nhấn **'q'** để thoát

**Mẹo:** Nên thu thập nhiều góc độ khác nhau cho mỗi cử chỉ.

---

### Bước 2: Huấn Luyện AI

Sau khi thu thập ít nhất 2 cử chỉ, train model:

```bash
python train_model.py
```

**Kết quả mong đợi:**
```
Danh sách cử chỉ đã học: ['Xin chào', 'Cảm ơn']
Số lượng mẫu của từng cử chỉ:
Xin chào    100
Cảm ơn     100
Đang huấn luyện mô hình...
Độ chính xác mô hình: 98.50%
Đã lưu mô hình tại gesture_model.p
```

---

### Bước 3: Chạy Chương Trình Chính

```bash
python main.py
```

---

## Giao Diện Chính

```
┌────────────────────────────────────────────────────────────┐
│  AI HAND HUD                                               │
│                                                            │
│  CHỌN CHẾ ĐỘ:                                             │
│  ┌─────────────────┐                                      │
│  │  NHẬN DIỆN      │  ← Chế độ nhận diện cử chỉ          │
│  └─────────────────┘                                      │
│  ┌─────────────────┐                                      │
│  │  THU THẬP MẪU  │  ← Chế độ thu thập mẫu mới          │
│  └─────────────────┘                                      │
│  ┌─────────────────┐                                      │
│  │  HUẤN LUYỆN AI │  ← Train lại model                  │
│  └─────────────────┘                                      │
│                                                            │
│  Chế độ: [Dark ▼]                                         │
├────────────────────────────────────────────────────────────┤
│                                                            │
│              ┌─────────────────────────┐                   │
│              │                         │                   │
│              │    HÌNH ẢNH CAMERA     │                   │
│              │    + KHUNG XƯƠNG TAY    │                   │
│              │                         │                   │
│              └─────────────────────────┘                   │
│                                                            │
│  KẾT QUẢ: Xin chào                                        │
│  ═══════════════════════════════════                     │
│                                                            │
│  ┌───────────────────────────────────────────────────┐    │
│  │ Nhập tên cử chỉ: [____________]                    │    │
│  │ [BẮT ĐẦU LƯU (S)]                                 │    │
│  └───────────────────────────────────────────────────┘    │
│                                                            │
│  Hệ thống đã sẵn sàng                                    │
└────────────────────────────────────────────────────────────┘
```

---

## 21 Điểm Mốc Bàn Tay (MediaPipe)

```
                  Ngón cái(4)
                      │
              3───────│
              │       │
              2       │
              │       │
              1───────┘
              │
              │
    ──────────┼────────── Ngón trỏ(8)
      │        │        │
      │   5────│────6   │
      │   │    │    │   │
      │   │    │    │   │
      │   7────│────8   │  ← Đầu ngón (8, 12, 16, 20)
      │        │        │
      │   9────│────10  │
      │   │    │    │   │
      │   │    │    │   │
      │   11───│───12   │
      │        │        │
      │   13───│───14   │
      │   │    │    │   │  Ngón giữa(12)
      │   │    │    │   │
      │   15───│───16   │
      │        │        │
      │   17───│───18   │
      │   │    │    │   │  Ngón áp út(16)
      │   │    │    │   │
      │   19───│───20   │
      │        │        │
      │               Ngón út(20)
      │
      │
      0 (Cổ tay)
```

---

## Các File Chính

### main.py
Chương trình chính với đầy đủ chức năng:
- **NHẬN DIỆN**: Nhận diện cử chỉ real-time
- **THU THẬP MẪU**: Thu thập cử chỉ mới
- **HUẤN LUYỆN AI**: Train lại model

**Tính năng:**
- Vẽ khung xương bàn tay theo màu từng ngón
- Text-to-Speech đọc kết quả bằng tiếng Việt
- Lọc nhiễu bằng prediction history

### collect_data.py
Thu thập mẫu cử chỉ đơn giản (không cần GUI).

### train_model.py
Huấn luyện Random Forest Classifier.

### download_model.py
Tải model MediaPipe Hand Landmarker.

---

## Troubleshooting

| Lỗi | Cách sửa |
|------|----------|
| `ModuleNotFoundError: mediapipe` | `pip install mediapipe` |
| `ModuleNotFoundError: customtkinter` | `pip install customtkinter` |
| `ModuleNotFoundError: gtts` | `pip install gtts playsound` |
| Camera không hoạt động | Kiểm tra webcam, thử `cv2.VideoCapture(1)` |
| Model not found | Chạy `python download_model.py` |
| Không đọc được file CSV | Kiểm tra encoding (UTF-8) |

---

## Nâng Cấp (Tùy Chọn)

1. **Thêm cử chỉ mới:**
   - Chạy `collect_data.py`, nhập tên cử chỉ mới
   - Train lại model

2. **Cải thiện độ chính xác:**
   - Thu thập nhiều mẫu hơn (200-500)
   - Thu thập nhiều góc độ
   - Tăng `n_estimators` trong RandomForest

3. **Thêm ngôn ngữ TTS:**
   - Sửa `lang='vi'` thành `lang='en'` trong gTTS

4. **Xuất kết quả:**
   - Kết nối với các ứng dụng khác qua socket/serial

---

## Yêu Cầu Hệ Thống

- Python 3.8+
- Webcam
- RAM 4GB+
- Windows/Linux/Mac

---

## Tác Giả
Hệ thống được phát triển để hỗ trợ người khuyết tật học tập và giao tiếp.
