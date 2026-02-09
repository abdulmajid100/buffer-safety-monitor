import numpy as np
import cv2
from tensorflow.keras.models import load_model

# Load the saved model
autoencoder = load_model('autoencoder_model.keras')

# Load thresholds (you can save them as a .npy or .json file)
threshold_floor = 0.005  # Replace with your actual threshold_floor value


def detect_anomaly(image_path):
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (224, 224))
    img = img.astype('float32') / 255.0
    img = np.expand_dims(img, axis=0)

    reconstruction = autoencoder.predict(img, verbose=0)
    reconstruction_error = np.mean(np.square(img - reconstruction))

    if reconstruction_error < threshold_floor:
        return "empty_slot", reconstruction_error
    else:
        return "full_slot", reconstruction_error


# Test on an image
test_image_path = 'test2/captured_image14.jpg'
state, error = detect_anomaly(test_image_path)
print(f"Detection result: {state}")
print(f"Reconstruction error: {error:.6f}")
