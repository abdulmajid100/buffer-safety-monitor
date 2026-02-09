import numpy as np
import cv2
import os
from tensorflow.keras import layers, models

# ============================================
# STEP 1: LOAD ONLY EMPTY FLOOR IMAGES
# ============================================

def load_images_from_folder(folder_path, target_size=(224, 224)):
    images = []
    for filename in os.listdir(folder_path):
        if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
            img_path = os.path.join(folder_path, filename)
            img = cv2.imread(img_path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, target_size)
            images.append(img)
    return np.array(images)

# Load your training images (CHANGE THIS PATH TO YOUR FOLDER)
print("Loading images...")
empty_floor_images = load_images_from_folder('snapshots')
print(f"Loaded {len(empty_floor_images)} empty floor images")

# Normalize to [0, 1]
normal_images = empty_floor_images.astype('float32') / 255.0

# ============================================
# STEP 2: BUILD AUTOENCODER
# ============================================

print("Building autoencoder...")

encoder = models.Sequential([
    layers.Input(shape=(224, 224, 3)),
    layers.Conv2D(32, 3, activation='relu', padding='same'),
    layers.MaxPooling2D(2),
    layers.Conv2D(64, 3, activation='relu', padding='same'),
    layers.MaxPooling2D(2),
    layers.Conv2D(128, 3, activation='relu', padding='same'),
    layers.MaxPooling2D(2)
])

decoder = models.Sequential([
    layers.Conv2D(128, 3, activation='relu', padding='same'),
    layers.UpSampling2D(2),
    layers.Conv2D(64, 3, activation='relu', padding='same'),
    layers.UpSampling2D(2),
    layers.Conv2D(32, 3, activation='relu', padding='same'),
    layers.UpSampling2D(2),
    layers.Conv2D(3, 3, activation='sigmoid', padding='same')
])

autoencoder = models.Sequential([encoder, decoder])
autoencoder.compile(optimizer='adam', loss='mse')

# ============================================
# STEP 3: TRAIN
# ============================================

print("Training...")
autoencoder.fit(
    normal_images,
    normal_images,
    epochs=50,
    batch_size=16,
    validation_split=0.2
)

print("Training complete!")

# ============================================
# STEP 4: CALCULATE THRESHOLD
# ============================================

print("Calculating threshold...")

reconstructions = autoencoder.predict(normal_images)
errors = np.mean(np.square(normal_images - reconstructions), axis=(1,2,3))

# Set threshold (95th percentile)
threshold_floor = np.percentile(errors, 95)
print(f"Threshold floor: {threshold_floor:.6f}")

# ============================================
# STEP 5: DETECTION FUNCTION
# ============================================

def detect_anomaly(image_path):
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (224, 224))
    img = img.astype('float32') / 255.0
    img = np.expand_dims(img, axis=0)
    reconstruction = autoencoder.predict(img, verbose=0)
    reconstruction_error = np.mean(np.square(img - reconstruction))
    if reconstruction_error < threshold_floor:
        return "empty_floor", reconstruction_error
    else:
        return "not_empty", reconstruction_error

# ============================================
# STEP 6: TEST IT
# ============================================

test_image_path = 'test2/snapshot_20260113_150109.jpg'
if os.path.exists(test_image_path):
    state, error = detect_anomaly(test_image_path)
    print(f"\nTest result: {state}")
    print(f"Reconstruction error: {error:.6f}")
else:
    print(f"\nTest image not found at {test_image_path}")
    print("Create a 'test_images' folder and add test images to try detection")

print("\n✅ Done! Model is ready to use.")
