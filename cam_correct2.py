import numpy as np
import cv2


def load_calibration_and_undistort(image_path, npz_path):
    """
    Load calibration parameters from .npz file and undistort an image.
    """
    # Load the image
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not load image: {image_path}")

    # Load calibration data from .npz file
    data = np.load(npz_path)

    print("Keys in .npz file:", data.files)

    # Use YOUR specific key names
    camera_matrix = data['Camera_matrix']
    dist_coeffs = data['distCoeff']

    print("Camera Matrix:\n", camera_matrix)
    print("Distortion Coefficients:\n", dist_coeffs)

    # Get image dimensions
    h, w = img.shape[:2]

    # Option 1: Simple undistort
    undistorted = cv2.undistort(img, camera_matrix, dist_coeffs)

    # Option 2: Optimal undistort (preserves more of the image)
    new_camera_matrix, roi = cv2.getOptimalNewCameraMatrix(
        camera_matrix, dist_coeffs, (w, h), 1, (w, h)
    )
    undistorted_optimal = cv2.undistort(img, camera_matrix, dist_coeffs, None, new_camera_matrix)

    # Crop to the valid region of interest
    x, y, w_roi, h_roi = roi
    if w_roi > 0 and h_roi > 0:
        undistorted_cropped = undistorted_optimal[y:y + h_roi, x:x + w_roi]
    else:
        undistorted_cropped = undistorted_optimal

    return img, undistorted, undistorted_optimal, undistorted_cropped


def resize_for_display(image, max_width=1280, max_height=720):
    """
    Resize image to fit within max dimensions while maintaining aspect ratio.
    """
    h, w = image.shape[:2]

    # Calculate scaling factor
    scale_w = max_width / w
    scale_h = max_height / h
    scale = min(scale_w, scale_h, 1.0)  # Don't upscale, only downscale

    if scale < 1.0:
        new_w = int(w * scale)
        new_h = int(h * scale)
        return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return image


# Example usage
if __name__ == "__main__":
    image_path = "C:/Pelsan/captured_images_2026-02-05/capture_20260205_163220.jpg"  # Replace with your image path
    npz_path = "manual_calibration.npz"  # Replace with your .npz path

    # Load and undistort
    original, undist, undist_opt, undist_crop = load_calibration_and_undistort(image_path, npz_path)

    # Save full-resolution results
    cv2.imwrite("undistorted_simple.jpg", undist)
    cv2.imwrite("undistorted_optimal.jpg", undist_opt)
    cv2.imwrite("undistorted_cropped.jpg", undist_crop)

    # === METHOD 1: Resize for display ===
    display_original = resize_for_display(original, max_width=800, max_height=600)
    display_undist = resize_for_display(undist_opt, max_width=800, max_height=600)

    cv2.imshow("Original (Resized)", display_original)
    cv2.imshow("Undistorted (Resized)", display_undist)

    # === METHOD 2: Use resizable windows ===
    # cv2.namedWindow("Original", cv2.WINDOW_NORMAL)
    # cv2.namedWindow("Undistorted", cv2.WINDOW_NORMAL)
    # cv2.resizeWindow("Original", 800, 600)
    # cv2.resizeWindow("Undistorted", 800, 600)
    # cv2.imshow("Original", original)
    # cv2.imshow("Undistorted", undist_opt)

    cv2.waitKey(0)
    cv2.destroyAllWindows()

    print("Done! Full-resolution images saved.")
