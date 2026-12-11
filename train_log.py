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
# CÀI ĐẶT THAM SỐ
# ============================================================
IMG_SIZE    = 224       
BATCH_SIZE  = 32
EPOCHS      = 50
image_path  = "dataset" # Thư mục chứa ảnh
models_path = "models"

gestures     = ['B', 'L', 'F', 'E', 'V', 'C']
gestures_map = {gesture: idx for idx, gesture in enumerate(gestures)}

os.makedirs(models_path, exist_ok=True)

# ============================================================
# CÁC HÀM TIỀN XỬ LÝ
# ============================================================
def process_image(path):
    img = Image.open(path).convert('RGB')
    img = img.resize((IMG_SIZE, IMG_SIZE)) 
    return np.array(img)

def process_data(X_data, Y_data):
    X = np.array(X_data, dtype='float32') / 255.0
    Y = to_categorical(Y_data, num_classes=len(gestures))
    return X, Y

def walk_file_tree(image_path):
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
# CHUẨN BỊ DỮ LIỆU
# ============================================================
X_raw, Y_raw = walk_file_tree(image_path)

if len(X_raw) == 0:
    print("LỖI: Không tìm thấy ảnh trong thư mục dataset!")
    exit()

# Tính toán trọng số lớp
weights = class_weight.compute_class_weight(
    class_weight='balanced',
    classes=np.unique(Y_raw),
    y=Y_raw
)
class_weights_dict = dict(enumerate(weights))

X, Y = process_data(X_raw, Y_raw)
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42, stratify=Y_raw
)

datagen = ImageDataGenerator(
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

# ============================================================
# XÂY DỰNG VÀ HIỂN THỊ CẤU TRÚC MÔ HÌNH
# ============================================================
print("\n" + "="*60)
print("KHỞI TẠO CẤU TRÚC MẠNG NƠ-RON VGG16 + FULLY CONNECTED")
print("="*60)

# 1. Tải base model VGG16 (Feature Extractor)
base_model = VGG16(weights='imagenet', include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
base_model.trainable = False  # Đóng băng các lớp Convolution

# HIỂN THỊ CHI TIẾT CÁC LỚP TRONG VGG16
print("\n[PHẦN 1: CHI TIẾT CẤU TRÚC VGG16 - FEATURE EXTRACTOR]")
base_model.summary()

# 2. Xây dựng mô hình tổng hợp theo sơ đồ 2.2
model = Sequential([
    base_model,
    Flatten(), # Chuyển đổi feature map thành vector
    
    # Các lớp Fully Connected (Dense) theo yêu cầu
    Dense(128, activation='relu', name="Dense_Layer_1"), 
    Dense(128, activation='relu', name="Dense_Layer_2"), 
    Dense(128, activation='relu', name="Dense_Layer_3"), 
    Dense(128, activation='relu', name="Dense_Layer_4"), 
    
    Dropout(0.5, name="Dropout_Layer"),                  
    
    Dense(64, activation='relu', name="Dense_Layer_5"),  
    
    Dense(len(gestures), activation='softmax', name="Output_Layer") # Lớp 6 (6 cử chỉ)
])

# HIỂN THỊ CẤU TRÚC TỔNG THỂ CUỐI CÙNG
print("\n[PHẦN 2: CẤU TRÚC MÔ HÌNH TỔNG HỢP (THEO SƠ ĐỒ 2.2)]")
model.summary()

# Compile model
# model.compile(
#     optimizer=Adam(learning_rate=0.0001),
#     loss='categorical_crossentropy',
#     metrics=['accuracy']
# )

# ============================================================
# HUẤN LUYỆN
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
    class_weight=class_weights_dict,
    callbacks=[checkpoint]
)

# Lưu mô hình cuối cùng
model.save(os.path.join(models_path, "mymodel.h5"))
print("\nHOÀN TẤT! Mô hình đã được lưu.")