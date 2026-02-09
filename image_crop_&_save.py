import cv2
import numpy as np
import os
import glob


def crop_grid_regions(image_path, output_folder, base_name):
    """
    Crop a 2x5 grid of 312x312 squares with 100px gaps from the image.

    Grid parameters:
    - start_x: 200
    - start_y: 280
    - square_size: 312
    - gap: 100
    - cols: 5
    - rows: 2
    """
    # Load image
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not load image: {image_path}")

    # Grid parameters (matching your specifications)
    start_x = 200
    start_y = 280
    square_size = 312
    gap = 100
    cols = 5
    rows = 2

    # Crop each region
    for row in range(rows):
        for col in range(cols):
            # Calculate top-left corner
            x1 = start_x + col * (square_size + gap)
            y1 = start_y + row * (square_size + gap)

            # Calculate bottom-right corner
            x2 = x1 + square_size
            y2 = y1 + square_size

            # Crop the region using numpy slicing [y1:y2, x1:x2]
            cropped = img[y1:y2, x1:x2]

            # Region number (1-10)
            region_num = row * cols + col + 1

            # Save cropped image
            output_path = os.path.join(output_folder, f"{base_name}_region_{region_num}.jpg")
            cv2.imwrite(output_path, cropped)


def batch_crop_images(input_folder, output_folder, extensions=["jpg", "jpeg", "png", "bmp"]):
    """
    Crop all images in input folder into grid regions.

    Parameters:
    - input_folder: Path to folder containing images
    - output_folder: Path to save cropped regions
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
    print(f"Each image will be cropped into 10 regions (2x5 grid)")
    print(f"Region size: 312x312 pixels")
    print(f"Gap between regions: 100 pixels")
    print("-" * 50)

    total_crops = 0

    # Process each image
    for i, image_path in enumerate(image_files):
        try:
            # Get filename without extension
            filename = os.path.basename(image_path)
            name, ext = os.path.splitext(filename)

            # Crop the image into regions
            crop_grid_regions(image_path, output_folder, name)

            total_crops += 10
            print(f"[{i + 1}/{len(image_files)}] Processed: {filename} → 10 regions")

        except Exception as e:
            print(f"[{i + 1}/{len(image_files)}] Error processing {filename}: {e}")

    print("-" * 50)
    print(f"Done! Total cropped images: {total_crops}")
    print(f"Saved to: {output_folder}")


if __name__ == "__main__":
    # ========================================
    # CONFIGURATION
    # ========================================

    # Input folder containing images to crop
    input_folder = "C:/Pelsan/corrected_images_2"

    # Output folder for cropped regions
    output_folder = "C:/Pelsan/cropped_dataset"

    # ========================================
    # RUN BATCH CROPPING
    # ========================================
    batch_crop_images(input_folder, output_folder)
