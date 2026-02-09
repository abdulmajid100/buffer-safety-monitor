import numpy as np
import cv2


def correct_barrel_distortion(image_path, k1, k2, focal_length):
    """
    Correct barrel distortion with your fine-tuned parameters.
    """
    src = cv2.imread(image_path)
    if src is None:
        raise ValueError(f"Could not load image: {image_path}")

    height, width = src.shape[:2]

    # Set up distortion coefficients
    distCoeff = np.zeros((4, 1), np.float64)
    distCoeff[0, 0] = k1
    distCoeff[1, 0] = k2
    distCoeff[2, 0] = 0.0  # p1
    distCoeff[3, 0] = 0.0  # p2

    # Create camera matrix
    cam = np.eye(3, dtype=np.float32)
    cam[0, 2] = width / 2.0
    cam[1, 2] = height / 2.0
    cam[0, 0] = focal_length
    cam[1, 1] = focal_length

    # Undistort the image
    dst = cv2.undistort(src, cam, distCoeff)

    return dst


if __name__ == "__main__":
    image_path = "C:/Pelsan/captured_images_2026-02-05/capture_20260205_171814.jpg"

    # ========================================
    # PUT YOUR FINE-TUNED PARAMETERS HERE!
    # ========================================
    k1 = -70e-5  # Example: replace with your value
    k2 = -70e-8  # Example: replace with your value
    focal = 100  # Example: replace with your value

    # Apply correction
    corrected = correct_barrel_distortion(image_path, k1, k2, focal)

    # Save and display
    cv2.imwrite("corrected_image.jpg", corrected)

    cv2.namedWindow("Corrected", cv2.WINDOW_NORMAL)
    cv2.imshow("Corrected", corrected)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    print("Done!")
