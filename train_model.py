import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import pickle
import os

DATA_FILE = 'gestures_data.csv'
MODEL_FILE = 'gesture_model.p'

def main():
    if not os.path.exists(DATA_FILE):
        print(f"Lỗi: Không tìm thấy file dữ liệu {DATA_FILE}.")
        return

    # Đọc dữ liệu từ CSV với encoding utf-8
    try:
        df = pd.read_csv(DATA_FILE, header=None, encoding='utf-8')
    except UnicodeDecodeError:
        # Nếu vẫn lỗi, thử bảng mã Latin-1 (thường gặp khi Windows lưu file không chuẩn)
        df = pd.read_csv(DATA_FILE, header=None, encoding='latin-1')
    # Kiểm tra số lượng cử chỉ
    classes = df[0].unique()
    print(f"Danh sách cử chỉ đã học: {classes}")
    if len(classes) < 2:
        print("⚠️ CẢNH BÁO: Bạn mới chỉ học 1 cử chỉ! Máy sẽ không thể phân biệt được.")
        print("Vui lòng chạy collect_data.py để học thêm ít nhất 1 cử chỉ khác.")
        return

    X = df.iloc[:, 1:].values # Các tọa độ landmarks
    y = df.iloc[:, 0].values  # Nhãn cử chỉ
    
    # Hiển thị số lượng mẫu của từng loại
    print("Số lượng mẫu của từng cử chỉ:")
    print(df[0].value_counts())
    
    # Chia tập dữ liệu
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y)
    
    # Huấn luyện mô hình Random Forest với cấu hình tối ưu hơn
    print("Đang huấn luyện mô hình...")
    model = RandomForestClassifier(n_estimators=200, max_depth=20, class_weight='balanced', random_state=42)
    model.fit(X_train, y_train)
    
    # Đánh giá mô hình
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Độ chính xác mô hình: {accuracy * 100:.2f}%")
    
    # Lưu mô hình
    with open(MODEL_FILE, 'wb') as f:
        pickle.dump(model, f)
    print(f"Đã lưu mô hình tại {MODEL_FILE}")

if __name__ == "__main__":
    main()
