from tensorflow.keras import layers, models

# Build autoencoder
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

# Train ONLY on empty floor + empty pallet images
autoencoder.compile(optimizer='adam', loss='mse')
autoencoder.fit(normal_images, normal_images, epochs=50)


# Detection
def detect_anomaly(image):
    reconstruction = autoencoder.predict(image)
    reconstruction_error = np.mean(np.square(image - reconstruction))

    if reconstruction_error < threshold_floor:
        return "empty_slot"
    elif reconstruction_error < threshold_pallet:
        return "pallet_only"
    else:
        return "pallet_with_product"  # Anomaly detected!
