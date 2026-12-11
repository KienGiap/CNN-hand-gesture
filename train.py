import os
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten, Dropout
from tensorflow.keras.applications import VGG16
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam

IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 50  # Increased from 20 for better convergence with small dataset

train_dir = "dataset"

os.makedirs("models", exist_ok=True)

datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=30,        # Increased from 20
    width_shift_range=0.3,    # Increased from 0.2
    height_shift_range=0.3,   # Increased from 0.2
    shear_range=0.3,          # Increased from 0.2
    zoom_range=0.3,           # Increased from 0.2
    horizontal_flip=True,
    fill_mode='nearest',
    validation_split=0.2
)

train_data = datagen.flow_from_directory(
    train_dir,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training'
)

val_data = datagen.flow_from_directory(
    train_dir,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation'
)

base_model = VGG16(
    weights='imagenet',
    include_top=False,
    input_shape=(224,224,3)
)

base_model.trainable = False

model = Sequential([
    base_model,
    Flatten(),
    Dense(64, activation='relu'),
    Dropout(0.5),
    Dense(128, activation='relu'),
    Dense(128, activation='relu'),
    Dense(128, activation='relu'),
    Dense(128, activation='relu'),
    Dense(train_data.num_classes, activation='softmax')
])

model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Calculate class weights to handle imbalanced dataset
# Classes: B, C, E, F, L, V
class_weights = {
    0: 1.6,  # B (19 images) - underrepresented
    1: 1.7,  # C (18 images) - underrepresented  
    2: 1.6,  # E (19 images) - underrepresented
    3: 1.5,  # F (20 images) - underrepresented
    4: 1.4,  # L (22 images) - slightly underrepresented
    5: 1.0   # V (31 images) - reference class
}

print("\n" + "="*50)
print("Training with class weights to handle imbalance:")
print("="*50)
print(class_weights)
print("="*50 + "\n")

model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS,
    class_weight=class_weights  # Apply class weights
)

model.save("models/mymodel.h5")

# Print class indices for reference
print("\n=== Class Indices ===")
print(train_data.class_indices)
print("\n" + "="*30)
print("Model saved as models/mymodel.h5")
print("="*30)