import json
import os

def convert_json_to_yolo(json_file, output_dir, image_width, image_height):
    with open(json_file, 'r') as f:
        data = json.load(f)

    os.makedirs(output_dir, exist_ok=True)

    for i, region in enumerate(data):
        points = region["points"]
        # Calculate bounding box from points
        x_coords = [p[0] for p in points]
        y_coords = [p[1] for p in points]
        x_min, x_max = min(x_coords), max(x_coords)
        y_min, y_max = min(y_coords), max(y_coords)

        # Convert to YOLO format
        x_center = ((x_min + x_max) / 2) / image_width
        y_center = ((y_min + y_max) / 2) / image_height
        width = (x_max - x_min) / image_width
        height = (y_max - y_min) / image_height

        # Save to YOLO annotation file
        yolo_annotation = f"0 {x_center} {y_center} {width} {height}\n"
        with open(os.path.join(output_dir, f"{i}.txt"), 'w') as out_file:
            out_file.write(yolo_annotation)

# Example usage
convert_json_to_yolo(
    json_file="bounding_boxes.json",
    output_dir="annotations",
    image_width=2560,  # Replace with your image width
    image_height=1440   # Replace with your image height
)

import json
import os

def convert_polygons_to_yolo(json_file, output_dir, image_width, image_height):
    # Load the JSON file
    with open(json_file, 'r') as f:
        data = json.load(f)

    # Ensure the output directory exists
    os.makedirs(output_dir, exist_ok=True)

    # Iterate through each polygon in the JSON file
    for i, region in enumerate(data):
        points = region["points"]
        # Extract x and y coordinates
        x_coords = [p[0] for p in points]
        y_coords = [p[1] for p in points]

        # Calculate bounding box
        x_min, x_max = min(x_coords), max(x_coords)
        y_min, y_max = min(y_coords), max(y_coords)
        x_center = (x_min + x_max) / 2
        y_center = (y_min + y_max) / 2
        width = x_max - x_min
        height = y_max - y_min

        # Normalize the bounding box
        x_center /= image_width
        y_center /= image_height
        width /= image_width
        height /= image_height

        # YOLO format: <class_id> <x_center> <y_center> <width> <height>
        yolo_annotation = f"0 {x_center} {y_center} {width} {height}\n"

        # Save the annotation to a text file
        with open(os.path.join(output_dir, f"{i}.txt"), 'w') as out_file:
            out_file.write(yolo_annotation)

# Example usage
convert_polygons_to_yolo(
    json_file="bounding_boxes.json",  # Path to your JSON file
    output_dir="annotations",         # Directory to save YOLO annotations
    image_width=1920,                 # Replace with your image width
    image_height=1080                 # Replace with your image height
)
