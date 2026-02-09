import cv2
import ult

# Video capture
cap = cv2.VideoCapture("110x155.jpeg")
assert cap.isOpened(), "Error reading video file"

# Initialize parking management object
parkingmanager = ult.ParkingManagement(
    model="yolo11n.pt",  # path to model file
    json_file="bounding_boxes.json",  # path to parking annotations file
)

# Read the image from the video capture
ret, im0 = cap.read()
if not ret:
    print("Error: Could not read image.")
else:
    # Process the image
    results = parkingmanager(im0)
    print(results)  # access the output
    print(parkingmanager.model.names)

    # Save the processed image
    cv2.imwrite("parking_management.png", results.plot_im)  # Save as PNG

cap.release()
cv2.destroyAllWindows()  # Destroy all opened windows
