import cv2
import numpy as np


def draw_grid_squares(image_path, output_path=None):
    """
    Draw a 2x5 grid of 400x400 squares with 30px gaps on the image.
    """
    # Load image
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not load image: {image_path}")

    # Grid parameters
    start_x = 200
    start_y = 280
    square_size = 312  # 370x370 squares
    gap = 100  # 30 pixel gap between squares
    cols = 5  # 5 squares horizontally
    rows = 2  # 2 squares vertically

    # Color and thickness for the grid lines
    color = (0, 255, 0)  # Green (BGR format)
    thickness = 2

    # Draw the grid
    for row in range(rows):
        for col in range(cols):
            # Calculate top-left corner (including gaps)
            x1 = start_x + col * (square_size + gap)
            y1 = start_y + row * (square_size + gap)

            # Calculate bottom-right corner
            x2 = x1 + square_size
            y2 = y1 + square_size

            # Draw rectangle
            cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)

            # Optional: Add label to each square
            label = f"{row * cols + col + 1}"
            cv2.putText(img, label, (x1 + 10, y1 + 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

    # Save if output path provided
    if output_path:
        cv2.imwrite(output_path, img)
        print(f"Saved: {output_path}")

    # Display
    cv2.namedWindow("Grid Squares", cv2.WINDOW_NORMAL)
    cv2.imshow("Grid Squares", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    return img


if __name__ == "__main__":
    image_path = "C:/Pelsan/corrected_images_2/capture_20260205_160148_corrected.jpg"  # Replace with your image
    output_path = "image_with_grid.jpg"

    draw_grid_squares(image_path, output_path)
