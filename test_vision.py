import cv2
import numpy as np

camera = cv2.VideoCapture(1, cv2.CAP_AVFOUNDATION)

if not camera.isOpened():
    print("Could not open camera.")
    exit()

print("Brightness visualization started! Press Q to quit.")

while True:
    success, frame = camera.read()

    if not success:
        print("Could not read frame.")
        break

    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    height, width = gray_frame.shape
    region_width = width // 3

    # Divide image into three regions
    left_region = gray_frame[:, :region_width]
    center_region = gray_frame[:, region_width:region_width * 2]
    right_region = gray_frame[:, region_width * 2:]

    # Calculate regional brightness
    brightness_values = [
        np.mean(left_region),
        np.mean(center_region),
        np.mean(right_region)
    ]

    # Create a color version for drawing
    display_frame = cv2.cvtColor(gray_frame, cv2.COLOR_GRAY2BGR)

    # Draw region boundaries
    cv2.line(display_frame, (region_width, 0),
             (region_width, height), (255, 255, 255), 2)

    cv2.line(display_frame, (region_width * 2, 0),
             (region_width * 2, height), (255, 255, 255), 2)

    # Draw brightness bars
    bar_height = 20
    bar_y = height - 50

    for i, brightness in enumerate(brightness_values):
        bar_x = i * region_width + 20

        bar_width = int((brightness / 255) * (region_width - 40))

        cv2.rectangle(
            display_frame,
            (bar_x, bar_y),
            (bar_x + bar_width, bar_y + bar_height),
            (0, 255, 0),
            -1
        )

        cv2.putText(
            display_frame,
            f"{brightness:.1f}",
            (bar_x, bar_y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

    cv2.imshow("Visual Synthesizer - Brightness Visualization", display_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()

print("Visualization stopped.")