import cv2
import numpy as np

camera = cv2.VideoCapture(1, cv2.CAP_AVFOUNDATION)

if not camera.isOpened():
    print("Could not open camera.")
    exit()

print("Brightness analysis started! Press Q to quit.")

while True:
    success, frame = camera.read()

    if not success:
        print("Could not read frame.")
        break

    # Convert to grayscale
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Calculate average brightness
    brightness = np.mean(gray_frame)

    # Display brightness in terminal
    print(f"Average brightness: {brightness:.2f}")

    # Display camera feed
    cv2.imshow("Visual Synthesizer - Brightness", gray_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()

print("Brightness analysis stopped.")