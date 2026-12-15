from vision import VisionSystem
import cv2

vision = VisionSystem()
vision.start()

try:
    while True:
        visual_data, frame = vision.get_visual_data()

        print(visual_data)

        cv2.imshow("Integration Test", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    vision.stop()