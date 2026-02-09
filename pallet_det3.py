import numpy as np
import cv2
import os
from pathlib import Path
from tensorflow.keras import layers, models


# ============================================
# STEP 1: LOAD YOUR IMAGES
# ============================================

def load_images_from_folder(folder_path, target_size=(224, 224)):
    """Load all images from a folder"""
    images = []
    for filename in os.listdir(folder_path):
        if filename.endswith(('.jpg', '.jpeg', '.png')):
            img_path = os.path.join(folder_path, filename)
            img = cv2.imread(img_path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, target_size)
            images.append(img)
    return np.array(images)


# Load your training images (CHANGE THESE PATHS TO YOUR FOLDERS)
print("Loading images...")
empty_floor_images = load_images_from_folder('data/empty_floor')
empty_pallet_images = load_images_from_folder('data/empty_pallet')

# Combine all normal images
normal_images = np.concatenate([empty_floor_images, empty_pallet_images], axis=0)
print(f"Loaded {len(normal_images)} images")

# Normalize to [0, 1]
normal_images = normal_images.astype('float32') / 255.0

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
# STEP 4: CALCULATE THRESHOLDS
# ============================================

print("Calculating thresholds...")

# Get reconstruction errors for empty floor
empty_floor_normalized = empty_floor_images.astype('float32') / 255.0
reconstructions_floor = autoencoder.predict(empty_floor_normalized)
errors_floor = np.mean(np.square(empty_floor_normalized - reconstructions_floor), axis=(1, 2, 3))

# Get reconstruction errors for empty pallet
empty_pallet_normalized = empty_pallet_images.astype('float32') / 255.0
reconstructions_pallet = autoencoder.predict(empty_pallet_normalized)
errors_pallet = np.mean(np.square(empty_pallet_normalized - reconstructions_pallet), axis=(1, 2, 3))

# Set thresholds (95th percentile)
threshold_floor = np.percentile(errors_floor, 95)
threshold_pallet = np.percentile(errors_pallet, 95)

print(f"Threshold floor: {threshold_floor:.6f}")
print(f"Threshold pallet: {threshold_pallet:.6f}")

# ============================================
# STEP 5: SAVE MODEL AND THRESHOLDS
# ============================================

autoencoder.save('autoencoder_model.h5')
np.save('thresholds.npy', [threshold_floor, threshold_pallet])
print("Model and thresholds saved!")


# ============================================
# STEP 6: DETECTION FUNCTION
# ============================================

def detect_anomaly(image_path):
    """Detect pallet state from image file"""
    # Load image
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (224, 224))

    # Normalize
    img = img.astype('float32') / 255.0

    # Add batch dimension
    img = np.expand_dims(img, axis=0)

    # Reconstruct
    reconstruction = autoencoder.predict(img, verbose=0)

    # Calculate error
    reconstruction_error = np.mean(np.square(img - reconstruction))

    # Classify
    if reconstruction_error < threshold_floor:
        return "empty_slot", reconstruction_error
    elif reconstruction_error < threshold_pallet:
        return "pallet_only", reconstruction_error
    else:
        return "pallet_with_product", reconstruction_error


# ============================================
# STEP 7: TEST IT
# ============================================

# Test on a sample image (CHANGE THIS PATH)
test_image_path = 'test_images/test1.jpg'
if os.path.exists(test_image_path):
    state, error = detect_anomaly(test_image_path)
    print(f"\nTest result: {state}")
    print(f"Reconstruction error: {error:.6f}")
else:
    print(f"\nTest image not found at {test_image_path}")
    print("Create a 'test_images' folder and add test images to try detection")

print("\n✅ Done! Model is ready to use.")
