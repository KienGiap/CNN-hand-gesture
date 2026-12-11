import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten, Dropout, Input
from tensorflow.keras.applications import VGG16
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint
from tensorflow.keras.utils import to_categorical
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.utils import class_weight

# ============================================================
# CÀI ĐẶT THAM SỐ (Modun xử lý ảnh)
# ============================================================
IMG_SIZE    = 224       # Kích thước theo yêu cầu sơ đồ 2.2
BATCH_SIZE  = 32
EPOCHS      = 50
image_path  = "dataset"
models_path = "models"

# 6 cử chỉ theo yêu cầu: {B, L, F, E, V, C}
gestures     = ['B', 'L', 'F', 'E', 'V', 'C']
gestures_map = {gesture: idx for idx, gesture in enumerate(gestures)}

os.makedirs(models_path, exist_ok=True)

# ============================================================
# BƯỚC 1: GIAI ĐOẠN TIỀN XỬ LÝ DỮ LIỆU
# ============================================================
def process_image(path):
    """
    Mở hình ảnh -> Resize 224x224 -> Chuyển thành mảng numpy
    """
    img = Image.open(path).convert('RGB')
    img = img.resize((IMG_SIZE, IMG_SIZE)) 
    return np.array(img)

# ============================================================
# BƯỚC 2: XỬ LÝ DỮ LIỆU
# ============================================================
def process_data(X_data, Y_data):
    """
    Chuẩn hóa ảnh về [0, 1] và Mã hóa nhãn One-hot
    """
    X = np.array(X_data, dtype='float32') / 255.0
    Y = to_categorical(Y_data, num_classes=len(gestures))
    return X, Y

# ============================================================
# BƯỚC 3: DUYỆT QUA TẤT CẢ DỮ LIỆU (walk_file_tree)
# ============================================================
def walk_file_tree(image_path):
    """
    Duyệt qua các thư mục cử chỉ, tải ảnh và gán nhãn
    """
    X_data, Y_data = [], []
    print("\n--- Đang quét thư mục dataset ---")
    for gesture_name in gestures:
        gesture_dir = os.path.join(image_path, gesture_name)
        if not os.path.exists(gesture_dir):
            print(f"  [!] Cảnh báo: Thiếu thư mục {gesture_name}")
            continue
        
        label = gestures_map[gesture_name]
        count = 0
        for img_file in os.listdir(gesture_dir):
            if img_file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                try:
                    img_path = os.path.join(gesture_dir, img_file)
                    img_array = process_image(img_path)
                    X_data.append(img_array)
                    Y_data.append(label)
                    count += 1
                except Exception as e:
                    pass
        print(f"  -> Đã tải [{gesture_name}]: {count} ảnh")
    return X_data, Y_data

# ============================================================
# BƯỚC 4: TẢI DỮ LIỆU VÀ PHÂN CHIA (Train/Test)
# ============================================================
# 4.1 Tải dữ liệu thô
X_raw, Y_raw = walk_file_tree(image_path)

# Giúp mô hình công bằng giữa các lớp ít ảnh và nhiều ảnh
weights = class_weight.compute_class_weight(
    class_weight='balanced',
    classes=np.unique(Y_raw),
    y=Y_raw
)
class_weights_dict = dict(enumerate(weights))

# 4.3 Xử lý chuẩn hóa và One-hot
X, Y = process_data(X_raw, Y_raw)

# 4.4 Phân chia tập huấn luyện (80%) và kiểm tra (20%)
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, 
    test_size=0.2, 
    random_state=42, 
    stratify=Y_raw # Quan trọng: Giữ nguyên tỷ lệ các lớp khi phân chia
)

# 4.5 Data Augmentation (Tăng cường dữ liệu để tránh học vẹt)
datagen = ImageDataGenerator(
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

# ============================================================
# BƯỚC 5: XÂY DỰNG MÔ HÌNH TRAINING (Theo sơ đồ 2.2)
# ============================================================
print("\n--- Đang xây dựng mô hình theo sơ đồ Hình 2.2 ---")

# Sử dụng VGG16 làm nền (đóng băng các lớp trích xuất đặc trưng)
base_model = VGG16(weights='imagenet', include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
base_model.trainable = False 

model = Sequential([
    base_model,
    Flatten(), # Chuyển đổi sang vector 1 chiều
    
    # Thiết lập 6 lớp Fully Connected theo mô tả:
    Dense(128, activation='relu'), # Lớp 1
    Dense(128, activation='relu'), # Lớp 2
    Dense(128, activation='relu'), # Lớp 3
    Dense(128, activation='relu'), # Lớp 4
    
    Dropout(0.5),                  # Lớp Dropout chống học vẹt
    
    Dense(64, activation='relu'),  # Lớp 5
    
    Dense(len(gestures), activation='softmax') # Lớp 6 (Output 6 cử chỉ)
])

# Thuật toán Adam theo yêu cầu tài liệu
model.compile(
    optimizer=Adam(learning_rate=0.0001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ============================================================
# BƯỚC 6: HUẤN LUYỆN MÔ HÌNH
# ============================================================
checkpoint = ModelCheckpoint(
    os.path.join(models_path, 'best_model.h5'),
    monitor='val_accuracy',
    save_best_only=True,
    verbose=1
)

print("\n--- Bắt đầu huấn luyện mô hình ---")
history = model.fit(
    datagen.flow(X_train, Y_train, batch_size=BATCH_SIZE),
    validation_data=(X_test, Y_test),
    epochs=EPOCHS,
    class_weight=class_weights_dict, # Xử lý chênh lệch số lượng ảnh
    callbacks=[checkpoint]
)

# ============================================================
# BƯỚC 7: LƯU MÔ HÌNH ĐÃ HUẤN LUYỆN
# ============================================================
model.save(os.path.join(models_path, "mymodel.h5"))
print("\n" + "="*50)
print("HOÀN TẤT!")
print(f"Mô hình cuối cùng lưu tại: {models_path}/mymodel.h5")
print(f"Mô hình tốt nhất lưu tại:  {models_path}/best_model.h5")
print("="*50)