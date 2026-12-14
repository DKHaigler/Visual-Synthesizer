
import cv2
import numpy as np

camera = cv2.VideoCapture(1, cv2.CAP_AVFOUNDATION)

if not camera.isOpened():
    print("Could not open camera.")
    exit()

previous_center = None

smoothing = 0.25

object_detected = False

print("Direction tracking started! Press Q to quit.")

while True:
    success, frame = camera.read()

    if not success:
        print("Could not read frame.")
        break

    object_detected = False

    hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    lower_red_1 = np.array([0, 150, 100])
    upper_red_1 = np.array([10, 255, 255])

    lower_red_2 = np.array([170, 150, 100])
    upper_red_2 = np.array([180, 255, 255])

    mask_1 = cv2.inRange(hsv_frame, lower_red_1, upper_red_1)
    mask_2 = cv2.inRange(hsv_frame, lower_red_2, upper_red_2)

    red_mask = cv2.bitwise_or(mask_1, mask_2)

    contours, _ = cv2.findContours(
        red_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    display_frame = frame.copy()

    for contour in contours:
        area = cv2.contourArea(contour)

        if area > 500:
            object_detected = True
            x, y, w, h = cv2.boundingRect(contour)

            center_x = x + w // 2
            center_y = y + h // 2

            if previous_center is None:
                previous_center = (center_x, center_y)

            smoothed_x = int(
                smoothing * center_x +
                (1 - smoothing) * previous_center[0]
            )

            smoothed_y = int(
                smoothing * center_y +
                (1 - smoothing) * previous_center[1]
            )

            current_center = (smoothed_x, smoothed_y)

            cv2.rectangle(
                display_frame,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

            cv2.circle(
                display_frame,
                current_center,
                5,
                (255, 0, 0),
                -1
            )

            cv2.putText(
                display_frame,
                f"X: {center_x}, Y: {center_y}",
                (x, y - 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

            if previous_center is not None:
                delta_x = smoothed_x - previous_center[0]
                delta_y = smoothed_y - previous_center[1]

                direction_x = ""
                direction_y = ""

                if delta_x > 5:
                    direction_x = "Right"
                elif delta_x < -5:
                    direction_x = "Left"

                if delta_y > 5:
                    direction_y = "Down"
                elif delta_y < -5:
                    direction_y = "Up"

                if direction_x and direction_y:
                    direction = f"{direction_y}-{direction_x}"
                elif direction_x:
                    direction = direction_x
                elif direction_y:
                    direction = direction_y
                else:
                    direction = "Still"

                cv2.putText(
                    display_frame,
                    f"Direction: {direction}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 255),
                    2
                )

            previous_center = current_center

    if not object_detected:
        cv2.putText(
            display_frame,
            "Object Lost",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )
    
        previous_center = None

    cv2.imshow("Red Cup Direction Tracking", display_frame)
    cv2.imshow("Red Mask", red_mask)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()

print("Direction tracking stopped.")
