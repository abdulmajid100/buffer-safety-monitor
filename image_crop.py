import cv2
import numpy as np
import json


class CropRegionSelector:
    def __init__(self, image_path):
        self.image_path = image_path
        self.original = cv2.imread(image_path)
        if self.original is None:
            raise ValueError(f"Could not load image: {image_path}")

        self.image = self.original.copy()
        self.points = []  # Current 4 points being selected
        self.regions = []  # All completed regions
        self.current_region = 0  # Region counter

    def mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            # Add point
            self.points.append((x, y))

            # Draw point
            cv2.circle(self.image, (x, y), 5, (0, 255, 0), -1)
            cv2.putText(self.image, str(len(self.points)), (x + 10, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            # If we have 4 points, complete the region
            if len(self.points) == 4:
                # Draw the rectangle
                pts = np.array(self.points, np.int32)
                cv2.polylines(self.image, [pts], True, (0, 0, 255), 2)

                # Calculate bounding box from 4 points
                x_coords = [p[0] for p in self.points]
                y_coords = [p[1] for p in self.points]
                x_min, x_max = min(x_coords), max(x_coords)
                y_min, y_max = min(y_coords), max(y_coords)

                # Save region
                region = {
                    'points': self.points.copy(),
                    'bbox': {'x_min': x_min, 'y_min': y_min, 'x_max': x_max, 'y_max': y_max}
                }
                self.regions.append(region)

                print(f"Region {len(self.regions)} saved: {region['bbox']}")

                # Reset points for next region
                self.points = []

    def run(self):
        cv2.namedWindow('Select Crop Regions', cv2.WINDOW_NORMAL)
        cv2.setMouseCallback('Select Crop Regions', self.mouse_callback)

        print("=== Crop Region Selector ===")
        print("Click 4 points to define each crop region")
        print("Press 's' to save regions to JSON")
        print("Press 'r' to reset current selection")
        print("Press 'c' to clear all regions")
        print("Press 'q' to quit")
        print("============================")

        while True:
            cv2.imshow('Select Crop Regions', self.image)
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                break
            elif key == ord('s'):
                self.save_regions('crop_regions.json')
            elif key == ord('r'):
                # Reset current points
                self.points = []
                self.image = self.original.copy()
                # Redraw existing regions
                self.redraw_regions()
                print("Current selection reset")
            elif key == ord('c'):
                # Clear all
                self.points = []
                self.regions = []
                self.image = self.original.copy()
                print("All regions cleared")

        cv2.destroyAllWindows()
        return self.regions

    def redraw_regions(self):
        """Redraw all saved regions on the image."""
        for i, region in enumerate(self.regions):
            pts = np.array(region['points'], np.int32)
            cv2.polylines(self.image, [pts], True, (0, 0, 255), 2)
            for j, pt in enumerate(region['points']):
                cv2.circle(self.image, pt, 5, (0, 255, 0), -1)

    def save_regions(self, output_path):
        """Save regions to JSON file."""
        data = {
            'image_width': self.original.shape[1],
            'image_height': self.original.shape[0],
            'regions': self.regions
        }
        with open(output_path, 'w') as f:
            json.dump(data, f, indent=2)
        print(f"Saved {len(self.regions)} regions to {output_path}")


def apply_crop_regions(image_path, json_path, output_folder="cropped"):
    """
    Apply saved crop regions to a new image.
    """
    import os
    os.makedirs(output_folder, exist_ok=True)

    # Load image
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not load image: {image_path}")

    # Load regions
    with open(json_path, 'r') as f:
        data = json.load(f)

    # Get base filename
    base_name = os.path.splitext(os.path.basename(image_path))[0]

    # Crop each region
    for i, region in enumerate(data['regions']):
        bbox = region['bbox']
        x_min = bbox['x_min']
        y_min = bbox['y_min']
        x_max = bbox['x_max']
        y_max = bbox['y_max']

        # Crop
        cropped = img[y_min:y_max, x_min:x_max]

        # Save
        output_path = os.path.join(output_folder, f"{base_name}_region_{i + 1}.jpg")
        cv2.imwrite(output_path, cropped)
        print(f"Saved: {output_path}")


# Example usage
if __name__ == "__main__":
    # Step 1: Select regions on one image
    selector = CropRegionSelector("C:/Pelsan/corrected_images_2/capture_20260205_121653_corrected.jpg")  # Replace with your image
    regions = selector.run()

    # Step 2: Apply to other images (after saving with 's')
    # apply_crop_regions("another_image.jpg", "crop_regions.json", "cropped_output")
