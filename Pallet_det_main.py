import numpy as np
import cv2
import os
from pathlib import Path
import matplotlib.pyplot as plt
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import json


# ============================================
# 1. DATA PREPARATION
# ============================================

def load_and_preprocess_images(image_folder, target_size=(224, 224)):
    """Load images from folder and normalize to [0, 1]"""
    images = []

    for img_path in Path(image_folder).glob('*.jpg'):
        img = cv2.imread(str(img_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, target_size)
        img = img.astype('float32') / 255.0  # Normalize to [0, 1]
        images.append(img)

    return np.array(images)


# Load your training data (ONLY normal images)
print("Loading training images...")
empty_floor_images = load_and_preprocess_images('data/empty_floor')
empty_pallet_images = load_and_preprocess_images('data/empty_pallet')

# Combine all normal images
normal_images = np.concatenate([empty_floor_images, empty_pallet_images], axis=0)
print(f"Loaded {len(normal_images)} normal images")


# ============================================
# 2. BUILD AUTOENCODER
# ============================================

def build_autoencoder(input_shape=(224, 224, 3)):
    """Build convolutional autoencoder"""

    # Encoder
    encoder = models.Sequential([
        layers.Input(shape=input_shape),
        layers.Conv2D(32, 3, activation='relu', padding='same'),
        layers.MaxPooling2D(2),
        layers.Conv2D(64, 3, activation='relu', padding='same'),
        layers.MaxPooling2D(2),
        layers.Conv2D(128, 3, activation='relu', padding='same'),
        layers.MaxPooling2D(2)
    ], name='encoder')

    # Decoder
    decoder = models.Sequential([
        layers.Conv2D(128, 3, activation='relu', padding='same'),
        layers.UpSampling2D(2),
        layers.Conv2D(64, 3, activation='relu', padding='same'),
        layers.UpSampling2D(2),
        layers.Conv2D(32, 3, activation='relu', padding='same'),
        layers.UpSampling2D(2),
        layers.Conv2D(3, 3, activation='sigmoid', padding='same')
    ], name='decoder')

    # Complete autoencoder
    autoencoder = models.Sequential([encoder, decoder], name='autoencoder')

    return autoencoder


# Build model
autoencoder = build_autoencoder()
autoencoder.compile(optimizer='adam', loss='mse')
autoencoder.summary()

# ============================================
# 3. TRAIN AUTOENCODER
# ============================================

print("\nTraining autoencoder...")

# Callbacks
callbacks = [
    EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True,
        verbose=1
    ),
    ModelCheckpoint(
        'models/autoencoder_best.h5',
        monitor='val_loss',
        save_best_only=True,
        verbose=1
    )
]

# Train (input = output for autoencoders)
history = autoencoder.fit(
    normal_images,
    normal_images,
    epochs=50,
    batch_size=16,
    validation_split=0.2,
    callbacks=callbacks,
    verbose=1
)

# Save final model
autoencoder.save('models/autoencoder_final.h5')
print("Model saved!")


# ============================================
# 4. CALCULATE THRESHOLDS
# ============================================

def calculate_reconstruction_error(model, images):
    """Calculate reconstruction error for images"""
    reconstructions = model.predict(images, verbose=0)
    errors = np.mean(np.square(images - reconstructions), axis=(1, 2, 3))
    return errors


print("\nCalculating thresholds...")

# Calculate errors for training data
errors_floor = calculate_reconstruction_error(autoencoder, empty_floor_images)
errors_pallet = calculate_reconstruction_error(autoencoder, empty_pallet_images)

# Set thresholds (mean + 2*std for robustness)
threshold_floor = np.mean(errors_floor) + 2 * np.std(errors_floor)
threshold_pallet = np.mean(errors_pallet) + 2 * np.std(errors_pallet)

print(f"Empty floor errors: mean={np.mean(errors_floor):.6f}, std={np.std(errors_floor):.6f}")
print(f"Empty pallet errors: mean={np.mean(errors_pallet):.6f}, std={np.std(errors_pallet):.6f}")
print(f"Threshold floor: {threshold_floor:.6f}")
print(f"Threshold pallet: {threshold_pallet:.6f}")

# Save thresholds
thresholds = {
    'threshold_floor': float(threshold_floor),
    'threshold_pallet': float(threshold_pallet)
}
with open('models/thresholds.json', 'w') as f:
    json.dump(thresholds, f)


# ============================================
# 5. DETECTION FUNCTION
# ============================================

def detect_anomaly(image, model, threshold_floor, threshold_pallet):
    """
    Detect pallet state from image

    Returns: 'empty_slot', 'pallet_only', or 'pallet_with_product'
    """
    # Preprocess
    if image.dtype == np.uint8:
        image = image.astype('float32') / 255.0

    # Ensure correct shape
    if len(image.shape) == 3:
        image = np.expand_dims(image, axis=0)

    # Reconstruct
    reconstruction = model.predict(image, verbose=0)

    # Calculate error
    reconstruction_error = np.mean(np.square(image - reconstruction))

    # Classify based on thresholds
    if reconstruction_error < threshold_floor:
        return 'empty_slot', reconstruction_error
    elif reconstruction_error < threshold_pallet:
        return 'pallet_only', reconstruction_error
    else:
        return 'pallet_with_product', reconstruction_error


# ============================================
# 6. VISUALIZATION (OPTIONAL)
# ============================================

def visualize_reconstruction(image, model):
    """Visualize original vs reconstructed image"""
    if image.dtype == np.uint8:
        image = image.astype('float32') / 255.0

    image_batch = np.expand_dims(image, axis=0)
    reconstruction = model.predict(image_batch, verbose=0)[0]

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(image)
    axes[0].set_title('Original')
    axes[0].axis('off')

    axes[1].imshow(reconstruction)
    axes[1].set_title('Reconstructed')
    axes[1].axis('off')

    plt.tight_layout()
    plt.savefig('reconstruction_example.png')
    plt.close()


# ============================================
# 7. INFERENCE PIPELINE
# ============================================

class PalletDetector:
    """Complete pallet detection system"""

    def __init__(self, model_path='models/autoencoder_final.h5',
                 thresholds_path='models/thresholds.json'):
        self.model = models.load_model(model_path)

        with open(thresholds_path, 'r') as f:
            thresholds = json.load(f)

        self.threshold_floor = thresholds['threshold_floor']
        self.threshold_pallet = thresholds['threshold_pallet']

    def capture_image_from_camera(self, camera_ip, username, password):
        """Capture image from Hikvision camera"""
        import requests
        from requests.auth import HTTPDigestAuth

        url = f"http://{camera_ip}/ISAPI/Streaming/channels/101/picture"
        response = requests.get(url, auth=HTTPDigestAuth(username, password))

        if response.status_code == 200:
            img_array = np.frombuffer(response.content, np.uint8)
            image = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = cv2.resize(image, (224, 224))
            return image
        return None

    def detect(self, image):
        """Detect pallet state"""
        state, error = detect_anomaly(
            image,
            self.model,
            self.threshold_floor,
            self.threshold_pallet
        )
        return {
            'state': state,
            'reconstruction_error': float(error),
            'confidence': self._calculate_confidence(error, state)
        }

    def _calculate_confidence(self, error, state):
        """Calculate confidence score"""
        if state == 'empty_slot':
            confidence = max(0, 1 - (error / self.threshold_floor))
        elif state == 'pallet_only':
            confidence = max(0, 1 - (error / self.threshold_pallet))
        else:
            confidence = min(1, (error - self.threshold_pallet) / self.threshold_pallet)

        return float(confidence)


# ============================================
# 8. USAGE EXAMPLE
# ============================================

if __name__ == "__main__":
    # Initialize detector
    detector = PalletDetector()

    # Test on a single image
    test_image = cv2.imread('test_images/test1.jpg')
    test_image = cv2.cvtColor(test_image, cv2.COLOR_BGR2RGB)
    test_image = cv2.resize(test_image, (224, 224))

    result = detector.detect(test_image)
    print(f"\nDetection result: {result['state']}")
    print(f"Reconstruction error: {result['reconstruction_error']:.6f}")
    print(f"Confidence: {result['confidence']:.2%}")

    # Real-time monitoring example
    print("\nStarting real-time monitoring...")
    import time

    while True:
        # Capture from camera
        image = detector.capture_image_from_camera(
            camera_ip="192.168.1.100",
            username="admin",
            password="your_password"
        )

        if image is not None:
            result = detector.detect(image)
            print(f"[{time.strftime('%H:%M:%S')}] State: {result['state']} "
                  f"(confidence: {result['confidence']:.2%})")

        time.sleep(5)  # Check every 5 seconds
