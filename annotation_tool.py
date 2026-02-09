import tkinter as tk
from tkinter import filedialog, messagebox
import cv2
import os
import numpy as np

class MultiRegionYOLOAnnotationTool:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("YOLO Multi-Region Annotation Tool")
        self.image = None
        self.image_path = None
        self.output_dir = "annotations"
        self.points = []
        self.regions = []
        self.image_display = None

        # Create GUI elements
        self.canvas = tk.Canvas(self.root, width=800, height=600, bg="white")
        self.canvas.pack()

        button_frame = tk.Frame(self.root)
        button_frame.pack()

        tk.Button(button_frame, text="Load Image", command=self.load_image).pack(side=tk.LEFT)
        tk.Button(button_frame, text="Save Annotations", command=self.save_annotations).pack(side=tk.LEFT)
        tk.Button(button_frame, text="Clear Last Region", command=self.clear_last_region).pack(side=tk.LEFT)
        tk.Button(button_frame, text="Clear All Regions", command=self.clear_all_regions).pack(side=tk.LEFT)

        self.canvas.bind("<Button-1>", self.on_click)

        # Ensure output directory exists
        os.makedirs(self.output_dir, exist_ok=True)

        self.root.mainloop()

    def load_image(self):
        """Load an image and display it on the canvas."""
        file_path = filedialog.askopenfilename(filetypes=[("Image Files", "*.jpg *.jpeg *.png")])
        if not file_path:
            return

        self.image_path = file_path
        self.image = cv2.imread(file_path)
        self.points = []
        self.regions = []

        # Resize image for display
        self.display_image = cv2.resize(self.image, (800, 600))
        self.display_image_rgb = cv2.cvtColor(self.display_image, cv2.COLOR_BGR2RGB)
        self.photo = self.convert_to_photoimage(self.display_image_rgb)

        self.canvas.create_image(0, 0, anchor=tk.NW, image=self.photo)

    def on_click(self, event):
        """Handle mouse clicks to select points."""
        if len(self.points) < 4:
            x, y = event.x, event.y
            self.points.append((x, y))
            self.canvas.create_oval(x - 3, y - 3, x + 3, y + 3, fill="red")
        if len(self.points) == 4:
            self.regions.append(self.points.copy())
            self.draw_polygon(self.points)
            self.points = []

    def draw_polygon(self, points):
        """Draw a polygon connecting the 4 selected points."""
        for i in range(4):
            x1, y1 = points[i]
            x2, y2 = points[(i + 1) % 4]
            self.canvas.create_line(x1, y1, x2, y2, fill="blue", width=2)

    def save_annotations(self):
        """Save all annotations as an image and YOLO text file."""
        if not self.regions:
            messagebox.showerror("Error", "No regions to save.")
            return

        # Save YOLO annotations
        base_name = os.path.splitext(os.path.basename(self.image_path))[0]
        annotation_path = os.path.join(self.output_dir, f"{base_name}.txt")
        image_height, image_width, _ = self.image.shape

        with open(annotation_path, "w") as f:
            for region in self.regions:
                # Convert points to bounding box
                x_coords = [p[0] for p in region]
                y_coords = [p[1] for p in region]
                x_min, x_max = min(x_coords), max(x_coords)
                y_min, y_max = min(y_coords), max(y_coords)

                # Calculate YOLO format
                x_center = ((x_min + x_max) / 2) / 800  # Normalize by display width
                y_center = ((y_min + y_max) / 2) / 600  # Normalize by display height
                width = (x_max - x_min) / 800
                height = (y_max - y_min) / 600

                # Write to YOLO file
                f.write(f"0 {x_center} {y_center} {width} {height}\n")

        # Save annotated image
        annotated_image = self.image.copy()
        for region in self.regions:
            x_coords = [p[0] for p in region]
            y_coords = [p[1] for p in region]
            x_min, x_max = min(x_coords), max(x_coords)
            y_min, y_max = min(y_coords), max(y_coords)
            cv2.rectangle(annotated_image, (int(x_min * image_width / 800), int(y_min * image_height / 600)),
                          (int(x_max * image_width / 800), int(y_max * image_height / 600)), (0, 255, 0), 2)

        annotated_image_path = os.path.join(self.output_dir, f"{base_name}_annotated.jpg")
        cv2.imwrite(annotated_image_path, annotated_image)

        messagebox.showinfo("Success", f"Annotations saved:\n{annotation_path}\n{annotated_image_path}")

    def clear_last_region(self):
        """Clear the last annotated region."""
        if self.regions:
            self.regions.pop()
            self.redraw_canvas()

    def clear_all_regions(self):
        """Clear all annotated regions."""
        self.regions = []
        self.redraw_canvas()

    def redraw_canvas(self):
        """Redraw the canvas with the image and all regions."""
        self.canvas.delete("all")
        if self.image is not None:
            self.photo = self.convert_to_photoimage(self.display_image_rgb)
            self.canvas.create_image(0, 0, anchor=tk.NW, image=self.photo)
            for region in self.regions:
                self.draw_polygon(region)

    @staticmethod
    def convert_to_photoimage(image):
        """Convert a NumPy image to a PhotoImage for Tkinter."""
        from PIL import Image, ImageTk
        return ImageTk.PhotoImage(Image.fromarray(image))


# Run the tool
MultiRegionYOLOAnnotationTool()
