
import cv2

camera = cv2.VideoCapture(1, cv2.CAP_AVFOUNDATION)

if not camera.isOpened():
    print("Could not open camera.")
    exit()

previous_frame = None

print("Motion detection started! Press Q to quit.")

while True:
    success, frame = camera.read()

    if not success:
        print("Could not read frame.")
        break

    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    if previous_frame is not None:

        # Compare the previous and current frames
        difference = cv2.absdiff(previous_frame, gray_frame)

        # Display the difference
        cv2.imshow("Motion Detection", difference)

    # Save the current frame for the next comparison
    previous_frame = gray_frame.copy()

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()

print("Motion detection stopped.")
