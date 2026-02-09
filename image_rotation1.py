import cv2
import numpy as np


def interactive_rotation(image_path):
    """
    Interactive tuning to find the optimal rotation angle.
    """
    src = cv2.imread(image_path)
    if src is None:
        raise ValueError(f"Could not load image: {image_path}")

    height, width = src.shape[:2]
    center = (width // 2, height // 2)

    cv2.namedWindow('Rotation Tuning', cv2.WINDOW_NORMAL)

    # Trackbar: 0-3600 represents -180.0 to +180.0 degrees (0.1 degree precision)
    cv2.createTrackbar('Angle (x0.1)', 'Rotation Tuning', 1800, 3600, lambda x: None)

    print("=== Rotation Tuning ===")
    print("Use the trackbar to adjust rotation angle")
    print("Press 's' to save and print the angle")
    print("Press 'r' to reset to 0 degrees")
    print("Press 'q' to quit")
    print("=======================")

    while True:
        # Get trackbar value and convert to angle (-180 to +180)
        trackbar_val = cv2.getTrackbarPos('Angle (x0.1)', 'Rotation Tuning')
        angle = (trackbar_val - 1800) / 10.0  # Convert to degrees with 0.1 precision

        # Get rotation matrix
        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)

        # Calculate new image size to fit rotated image (optional)
        cos = np.abs(rotation_matrix[0, 0])
        sin = np.abs(rotation_matrix[0, 1])
        new_width = int((height * sin) + (width * cos))
        new_height = int((height * cos) + (width * sin))

        # Adjust rotation matrix for new size
        rotation_matrix[0, 2] += (new_width / 2) - center[0]
        rotation_matrix[1, 2] += (new_height / 2) - center[1]

        # Apply rotation
        rotated = cv2.warpAffine(src, rotation_matrix, (new_width, new_height))

        # Add text showing current angle
        display = rotated.copy()
        cv2.putText(display, f"Angle: {angle:.1f} degrees", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow('Rotation Tuning', display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            cv2.imwrite('rotated_image.jpg', rotated)
            print(f"\n>>> Saved! Rotation angle: {angle} degrees <<<\n")
        elif key == ord('r'):
            cv2.setTrackbarPos('Angle (x0.1)', 'Rotation Tuning', 1800)
            print("Reset to 0 degrees")

    cv2.destroyAllWindows()
    return angle


if __name__ == "__main__":
    image_path = "C:/Pelsan/corrected_images/capture_20260205_141239_corrected.jpg"  # Replace with your image

    final_angle = interactive_rotation(image_path)
    print(f"Final selected angle: {final_angle} degrees")
