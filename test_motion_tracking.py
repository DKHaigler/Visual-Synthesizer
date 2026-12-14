
import cv2

camera = cv2.VideoCapture(1, cv2.CAP_AVFOUNDATION)

if not camera.isOpened():
    print("Could not open camera.")
    exit()

previous_frame = None

print("Motion tracking started! Press Q to quit.")

while True:
    success, frame = camera.read()

    if not success:
        print("Could not read frame.")
        break

    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    if previous_frame is not None:

        # Compare consecutive frames
        difference = cv2.absdiff(previous_frame, gray_frame)

        # Remove small brightness changes
        _, threshold = cv2.threshold(
            difference, 25, 255, cv2.THRESH_BINARY
        )

        # Find connected areas of movement
        contours, _ = cv2.findContours(
            threshold,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        # Draw rectangles around movement
        for contour in contours:
            area = cv2.contourArea(contour)

            if area > 500:
                x, y, w, h = cv2.boundingRect(contour)

                cv2.rectangle(
                    frame,
                    (x, y),
                    (x + w, y + h),
                    (0, 255, 0),
                    2
                )

        cv2.imshow("Visual Synthesizer - Motion Tracking", frame)

    previous_frame = gray_frame.copy()

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()

print("Motion tracking stopped.")
