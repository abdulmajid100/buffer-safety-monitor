from ultralytics import YOLO

# Load a COCO-pretrained YOLO26n model
model = YOLO("yolo26s.pt")

results = model("capture_20260205_141239.jpg")  # Perform inference on an image file

results[0].show()  # Display the image with bounding boxes drawn
