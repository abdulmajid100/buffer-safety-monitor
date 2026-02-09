import numpy as np
import cv2


def correct_barrel_distortion(image_path, k1=-1.0e-5, k2=0.0, p1=0.0, p2=0.0, focal_length=10.0):
    """
    Correct barrel distortion by tuning parameters manually.

    Parameters:
    - image_path: Path to the distorted image
    - k1: Radial distortion coefficient (negative to remove barrel distortion)
    - k2: Radial distortion coefficient
    - p1: Tangential distortion coefficient
    - p2: Tangential distortion coefficient
    - focal_length: Focal length parameter for camera matrix
    """
    # Load the image
    src = cv2.imread(image_path)
    if src is None:
        raise ValueError(f"Could not load image: {image_path}")

    height, width = src.shape[:2]

    # Set up distortion coefficients
    distCoeff = np.zeros((4, 1), np.float64)
    distCoeff[0, 0] = k1  # Negative to remove barrel distortion
    distCoeff[1, 0] = k2
    distCoeff[2, 0] = p1
    distCoeff[3, 0] = p2

    # Create camera matrix (assuming unit matrix base)
    cam = np.eye(3, dtype=np.float32)
    cam[0, 2] = width / 2.0  # Center x
    cam[1, 2] = height / 2.0  # Center y
    cam[0, 0] = focal_length  # Focal length x
    cam[1, 1] = focal_length  # Focal length y

    # Undistort the image
    dst = cv2.undistort(src, cam, distCoeff)

    return dst


def interactive_tuning(image_path):
    """
    Interactive tuning with trackbars to find optimal parameters.
    """
    src = cv2.imread(image_path)
    if src is None:
        raise ValueError(f"Could not load image: {image_path}")

    height, width = src.shape[:2]

    cv2.namedWindow('Barrel Distortion Correction', cv2.WINDOW_NORMAL)

    # Create trackbars (scaled values for finer control)
    cv2.createTrackbar('k1 (x1e-5)', 'Barrel Distortion Correction', 500, 1000, lambda x: None)
    cv2.createTrackbar('k2 (x1e-8)', 'Barrel Distortion Correction', 500, 1000, lambda x: None)
    cv2.createTrackbar('focal', 'Barrel Distortion Correction', 10, 100, lambda x: None)

    while True:
        # Get trackbar values
        k1_val = (cv2.getTrackbarPos('k1 (x1e-5)', 'Barrel Distortion Correction') - 500) * 1e-5
        k2_val = (cv2.getTrackbarPos('k2 (x1e-8)', 'Barrel Distortion Correction') - 500) * 1e-8
        focal = max(1, cv2.getTrackbarPos('focal', 'Barrel Distortion Correction'))

        # Set up distortion coefficients
        distCoeff = np.zeros((4, 1), np.float64)
        distCoeff[0, 0] = k1_val
        distCoeff[1, 0] = k2_val

        # Camera matrix
        cam = np.eye(3, dtype=np.float32)
        cam[0, 2] = width / 2.0
        cam[1, 2] = height / 2.0
        cam[0, 0] = focal
        cam[1, 1] = focal

        # Undistort
        dst = cv2.undistort(src, cam, distCoeff)

        # Display
        cv2.imshow('Barrel Distortion Correction', dst)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            cv2.imwrite('corrected_image.jpg', dst)
            print(f"Saved! Parameters: k1={k1_val}, k2={k2_val}, focal={focal}")

    cv2.destroyAllWindows()
    return dst


# Example usage
if __name__ == "__main__":
    image_path = "C:/Pelsan/captured_images_2026-02-05/capture_20260205_171814.jpg"  # Replace with your image path

    # Option 1: Direct correction with known parameters
    # corrected = correct_barrel_distortion(image_path, k1=-1.0e-5, k2=0.0)

    # Option 2: Interactive tuning
    interactive_tuning(image_path)
