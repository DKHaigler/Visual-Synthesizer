
import cv2
import numpy as np

camera = cv2.VideoCapture(1, cv2.CAP_AVFOUNDATION)

if not camera.isOpened():
    print("Could not open camera.")
    exit()

print("Visual detection started! Press Q to quit.")

while True:
    success, frame = camera.read()

    if not success:
        print("Could not read frame.")
        break

    hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    lower_red_1 = np.array([0, 150, 100])
    upper_red_1 = np.array([10, 255, 255])

    lower_red_2 = np.array([170, 150, 100])
    upper_red_2 = np.array([180, 255, 255])

    mask_1 = cv2.inRange(hsv_frame, lower_red_1, upper_red_1)
    mask_2 = cv2.inRange(hsv_frame, lower_red_2, upper_red_2)

    red_mask = cv2.bitwise_or(mask_1, mask_2)

    red_pixels = cv2.countNonZero(red_mask)
    total_pixels = red_mask.size
    red_coverage = (red_pixels / total_pixels) * 100

    height, width = red_mask.shape

    third = width // 3

    left_region = red_mask[:, :third]
    center_region = red_mask[:, third:third * 2]
    right_region = red_mask[:, third * 2:]

    left_coverage = (cv2.countNonZero(left_region) / left_region.size) * 100

    center_coverage = (cv2.countNonZero(center_region) / center_region.size) * 100
    
    right_coverage = (cv2.countNonZero(right_region) / right_region.size) * 100

    contours, _ = cv2.findContours(
        red_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    display_frame = frame.copy()

    detected_objects = []

    for contour in contours:
        area = cv2.contourArea(contour)

        if area > 500:
            x, y, w, h = cv2.boundingRect(contour)

            detected_objects.append({
                "area": area,
                "box": (x, y, w, h)
            })

    for object_data in detected_objects:
        x, y, w, h = object_data["box"]

        cv2.rectangle(
            display_frame,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

    object_count = len(detected_objects)

    cv2.putText(
        display_frame,
        f"Objects: {object_count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2
    )

    cv2.putText(
        display_frame,
        f"Red Coverage: {red_coverage:.2f}%",
        (20, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2
    )

    cv2.putText(
        display_frame,
        f"Left: {left_coverage:.2f}%",
        (20, 110),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2
    )
    
    cv2.putText(
        display_frame,
        f"Center: {center_coverage:.2f}%",
        (20, 145),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2
    )
    
    cv2.putText(
        display_frame,
        f"Right: {right_coverage:.2f}%",
        (20, 180),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2
    )

    cv2.imshow("Visual Detection", display_frame)
    cv2.imshow("Red Mask", red_mask)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()

print("Visual detection stopped.")
