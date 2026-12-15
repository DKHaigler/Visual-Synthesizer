
import cv2
import numpy as np


class VisionSystem:
    def __init__(self):
        self.camera = None
        self.previous_frame = None

    def start(self):
        self.camera = cv2.VideoCapture(1, cv2.CAP_AVFOUNDATION)

        if not self.camera.isOpened():
            raise RuntimeError("Could not open camera.")

        print("Visual Synthesizer vision system started!")

    def get_visual_data(self):
        success, frame = self.camera.read()

        if not success:
            raise RuntimeError("Could not read camera frame.")

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        brightness = np.mean(gray)

        height, width = gray.shape
        third = width // 3

        regional_brightness = {
            "left": np.mean(gray[:, :third]),
            "center": np.mean(gray[:, third:third * 2]),
            "right": np.mean(gray[:, third * 2:])
        }

        if self.previous_frame is None:
            motion = 0
            regional_motion = {
                "left": 0,
                "center": 0,
                "right": 0
            }
        else:
            difference = cv2.absdiff(self.previous_frame, gray)

            _, threshold = cv2.threshold(
                difference, 25, 255, cv2.THRESH_BINARY
            )

            height, width = threshold.shape
            third = width // 3

            left_region = threshold[:, :third]
            center_region = threshold[:, third:third * 2]
            right_region = threshold[:, third * 2:]

            motion = (
                cv2.countNonZero(threshold) / threshold.size
            ) * 100

            regional_motion = {
                "left": (cv2.countNonZero(left_region) / left_region.size) * 100,
                "center": (cv2.countNonZero(center_region) / center_region.size) * 100,
                "right": (cv2.countNonZero(right_region) / right_region.size) * 100
            }

        self.previous_frame = gray.copy()

        hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        lower_red_1 = np.array([0, 150, 100])
        upper_red_1 = np.array([10, 255, 255])

        lower_red_2 = np.array([170, 150, 100])
        upper_red_2 = np.array([180, 255, 255])

        mask_1 = cv2.inRange(hsv_frame, lower_red_1, upper_red_1)
        mask_2 = cv2.inRange(hsv_frame, lower_red_2, upper_red_2)

        red_mask = cv2.bitwise_or(mask_1, mask_2)

        height, width = red_mask.shape
        third = width // 3

        left_region = red_mask[:, :third]
        center_region = red_mask[:, third:third * 2]
        right_region = red_mask[:, third * 2:]

        color_coverage = {
            "overall": (cv2.countNonZero(red_mask) / red_mask.size) * 100,
            "left": (cv2.countNonZero(left_region) / left_region.size) * 100,
            "center": (cv2.countNonZero(center_region) / center_region.size) * 100,
            "right": (cv2.countNonZero(right_region) / right_region.size) * 100
        }

        visual_data = {
            "brightness": brightness,
            "regional_brightness": regional_brightness,
            "motion": motion,
            "regional_motion": regional_motion,
            "color_coverage": color_coverage
        }

        return visual_data, frame

    def stop(self):
        if self.camera is not None:
            self.camera.release()
            self.camera = None

        cv2.destroyAllWindows()


if __name__ == "__main__":
    vision = VisionSystem()
    vision.start()

    try:
        while True:
            visual_data, frame = vision.get_visual_data()

            print(visual_data)

            cv2.imshow("Visual Synthesizer", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        vision.stop()
