
import cv2
import numpy as np

camera = cv2.VideoCapture(1, cv2.CAP_AVFOUNDATION)

if not camera.isOpened():
    print("Could not open camera.")
    exit()

previous_frame = None

print("Motion intensity analysis started! Press Q to quit.")

while True:
    success, frame = camera.read()

    if not success:
        print("Could not read frame.")
        break

    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    if previous_frame is not None:

        # Compare consecutive frames
        difference = cv2.absdiff(previous_frame, gray_frame)

        # Filter small changes
        _, threshold = cv2.threshold(
            difference, 25, 255, cv2.THRESH_BINARY
        )

        # Count pixels that changed
        motion_pixels = cv2.countNonZero(threshold)

        # Calculate percentage of the image that changed
        total_pixels = threshold.shape[0] * threshold.shape[1]
        motion_percentage = (motion_pixels / total_pixels) * 100

        print(f"Motion intensity: {motion_percentage:.2f}%")

        # Display the motion percentage
        cv2.putText(
            frame,
            f"Motion: {motion_percentage:.2f}%",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.imshow("Visual Synthesizer - Motion Intensity", frame)

    previous_frame = gray_frame.copy()

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()

print("Motion analysis stopped.")
