
import cv2

camera = cv2.VideoCapture(1, cv2.CAP_AVFOUNDATION)

if not camera.isOpened():
    print("Could not open camera.")
    exit()

previous_frame = None

print("Regional motion detection started! Press Q to quit.")

while True:
    success, frame = camera.read()

    if not success:
        print("Could not read frame.")
        break

    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    height, width = gray_frame.shape
    region_width = width // 3

    display_frame = frame.copy()

    if previous_frame is not None:
        difference = cv2.absdiff(previous_frame, gray_frame)

        _, threshold = cv2.threshold(
            difference, 25, 255, cv2.THRESH_BINARY
        )

        left_region = threshold[:, :region_width]
        center_region = threshold[:, region_width:region_width * 2]
        right_region = threshold[:, region_width * 2:]

        left_motion = (
            cv2.countNonZero(left_region) / left_region.size
        ) * 100

        center_motion = (
            cv2.countNonZero(center_region) / center_region.size
        ) * 100

        right_motion = (
            cv2.countNonZero(right_region) / right_region.size
        ) * 100

        cv2.putText(
            display_frame,
            f"Left: {left_motion:.1f}%",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.putText(
            display_frame,
            f"Center: {center_motion:.1f}%",
            (region_width + 20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.putText(
            display_frame,
            f"Right: {right_motion:.1f}%",
            (region_width * 2 + 20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

    cv2.line(
        display_frame,
        (region_width, 0),
        (region_width, height),
        (0, 255, 0),
        2
    )

    cv2.line(
        display_frame,
        (region_width * 2, 0),
        (region_width * 2, height),
        (0, 255, 0),
        2
    )

    cv2.imshow("Visual Synthesizer - Regional Motion", display_frame)

    previous_frame = gray_frame.copy()

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()

print("Regional motion detection stopped.")
