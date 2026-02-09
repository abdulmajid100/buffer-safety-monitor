import cv2

rtsp_url = "rtsp://admin:Modoya2025@192.168.0.130:554/Streaming/Channels/101"
cap = cv2.VideoCapture(rtsp_url)

cv2.namedWindow('Raw Stream Test', cv2.WINDOW_NORMAL)

print("Testing RAW stream (no calibration)...")
print("If you see artifacts here, it's a STREAM issue, not calibration")

while True:
    ret, frame = cap.read()
    if ret:
        cv2.imshow('Raw Stream Test', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
