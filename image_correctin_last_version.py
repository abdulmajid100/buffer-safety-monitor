import numpy as np
import cv2
import os
import glob


def correct_barrel_distortion(image, k1, k2, focal_length):
    """
    Correct barrel distortion with your fine-tuned parameters.
    """
    height, width = image.shape[:2]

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
    dst = cv2.undistort(image, cam, distCoeff)

    return dst


def rotate_image(image, angle, keep_size=True):
    """
    Rotate image by specified angle in degrees.

    Parameters:
    - image: Input image
    - angle: Rotation angle in degrees (negative = clockwise)
    - keep_size: If True, output size matches input. If False, expands to fit rotated image.
    """
    height, width = image.shape[:2]
    center = (width // 2, height // 2)

    # Get rotation matrix
    rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)

    if keep_size:
        # Keep original size
        rotated = cv2.warpAffine(image, rotation_matrix, (width, height))
    else:
        # Expand to fit entire rotated image
        cos = np.abs(rotation_matrix[0, 0])
        sin = np.abs(rotation_matrix[0, 1])
        new_width = int((height * sin) + (width * cos))
        new_height = int((height * cos) + (width * sin))

        # Adjust rotation matrix for new size
        rotation_matrix[0, 2] += (new_width / 2) - center[0]
        rotation_matrix[1, 2] += (new_height / 2) - center[1]

        rotated = cv2.warpAffine(image, rotation_matrix, (new_width, new_height))

    return rotated


def process_image(image_path, k1, k2, focal_length, rotation_angle):
    """
    Apply distortion correction and rotation to an image.
    """
    # Load image
    src = cv2.imread(image_path)
    if src is None:
        raise ValueError(f"Could not load image: {image_path}")

    # Step 1: Correct barrel distortion
    corrected = correct_barrel_distortion(src, k1, k2, focal_length)

    # Step 2: Rotate image
    rotated = rotate_image(corrected, rotation_angle, keep_size=True)

    return rotated


def batch_correct_images(input_folder, output_folder, k1, k2, focal_length, rotation_angle,
                         extensions=["jpg", "jpeg", "png", "bmp"]):
    """
    Correct all images in a folder and save to output folder.

    Parameters:
    - input_folder: Path to folder containing distorted images
    - output_folder: Path to save corrected images
    - k1, k2, focal_length: Your fine-tuned distortion parameters
    - rotation_angle: Rotation angle in degrees
    - extensions: List of image file extensions to process
    """
    # Create output folder if it doesn't exist
    os.makedirs(output_folder, exist_ok=True)

    # Gather all image files
    image_files = []
    for ext in extensions:
        image_files.extend(glob.glob(os.path.join(input_folder, f"*.{ext}")))
        image_files.extend(glob.glob(os.path.join(input_folder, f"*.{ext.upper()}")))

    if len(image_files) == 0:
        print(f"No images found in {input_folder}")
        return

    print(f"Found {len(image_files)} images to process")
    print(f"Distortion params: k1={k1}, k2={k2}, focal={focal_length}")
    print(f"Rotation angle: {rotation_angle} degrees")
    print("-" * 50)

    # Process each image
    for i, image_path in enumerate(image_files):
        try:
            # Get filename
            filename = os.path.basename(image_path)
            name, ext = os.path.splitext(filename)

            # Process the image (distortion + rotation)
            processed = process_image(image_path, k1, k2, focal_length, rotation_angle)

            # Save processed image
            output_path = os.path.join(output_folder, f"{name}_corrected{ext}")
            cv2.imwrite(output_path, processed)

            print(f"[{i + 1}/{len(image_files)}] Processed: {filename}")

        except Exception as e:
            print(f"[{i + 1}/{len(image_files)}] Error processing {filename}: {e}")

    print("-" * 50)
    print(f"Done! Corrected images saved to: {output_folder}")


if __name__ == "__main__":
    # ========================================
    # CONFIGURATION - EDIT THESE VALUES
    # ========================================

    # Input folder containing distorted images
    input_folder = "C:/Pelsan/captured_images"

    # Output folder for corrected images
    output_folder = "C:/Pelsan/corrected_images_2"

    # Distortion parameters
    k1 = -80e-5
    k2 = -10e-8
    focal = 100

    # Rotation angle (negative = clockwise)
    rotation_angle = -1.9

    # ========================================
    # RUN BATCH CORRECTION
    # ========================================
    batch_correct_images(input_folder, output_folder, k1, k2, focal, rotation_angle)
