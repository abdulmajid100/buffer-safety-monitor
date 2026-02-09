import numpy as np
from tensorflow.keras import layers, models

# ============================================
# STEP 1: BUILD AUTOENCODER
# ============================================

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

# ============================================
# STEP 2: COMPILE
# ============================================

autoencoder.compile(optimizer='adam', loss='mse')

# ============================================
# STEP 3: TRAIN (you need to prepare normal_images first)
# ============================================

# Normalize images to [0, 1]
normal_images = normal_images.astype('float32') / 255.0

# Train
autoencoder.fit(normal_images, normal_images, epochs=50, batch_size=16, validation_split=0.2)


# ============================================
# STEP 4: DETECTION FUNCTION
# ============================================

def detect_anomaly(image, threshold_floor, threshold_pallet):
    # Normalize
    image = image.astype('float32') / 255.0

    # Add batch dimension
    image = np.expand_dims(image, axis=0)

    # Reconstruct
    reconstruction = autoencoder.predict(image, verbose=0)

    # Calculate error
    reconstruction_error = np.mean(np.square(image - reconstruction))

    # Classify
    if reconstruction_error < threshold_floor:
        return "empty_slot"
    elif reconstruction_error < threshold_pallet:
        return "pallet_only"
    else:
        return "pallet_with_product"
