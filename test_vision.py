import cv2

# Connect to the working camera
camera = cv2.VideoCapture(1, cv2.CAP_AVFOUNDATION)

if not camera.isOpened():
    print("Could not open camera.")
    exit()

print("Live camera feed started! Press Q to quit.")

while True:
    success, frame = camera.read()

    if not success:
        print("Could not read frame.")
        break

    # Display the camera feed
    cv2.imshow("Visual Synthesizer - Camera", frame)

    # Press Q to close the window
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Clean up
camera.release()
cv2.destroyAllWindows()

print("Camera feed stopped.")