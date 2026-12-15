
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

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        red_channel = rgb_frame[:, :, 0]
        green_channel = rgb_frame[:, :, 1]
        blue_channel = rgb_frame[:, :, 2]

        rgb_intensity = {
            "red": np.mean(red_channel),
            "green": np.mean(green_channel),
            "blue": np.mean(blue_channel)
        }

        height, width = rgb_frame.shape[:2]
        third = width // 3
        
        regions = {
            "left": rgb_frame[:, :third],
            "center": rgb_frame[:, third:third * 2],
            "right": rgb_frame[:, third * 2:]
        }
        
        regional_rgb = {}
        
        for name, region in regions.items():
            regional_rgb[name] = {
                "red": np.mean(region[:, :, 0]),
                "green": np.mean(region[:, :, 1]),
                "blue": np.mean(region[:, :, 2])
            }

        hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        saturation_channel = hsv_frame[:, :, 1]
        
        saturation = float(np.mean(saturation_channel))
        
        regional_saturation = {}
        
        for name, region in regions.items():
            hsv_region = cv2.cvtColor(region, cv2.COLOR_RGB2HSV)
            regional_saturation[name] = float(np.mean(hsv_region[:, :, 1]))

        def calculate_hue_distribution(hsv_region):
            hue = hsv_region[:, :, 0]
            saturation = hsv_region[:, :, 1]
        
            # Ignore pixels with very little color saturation.
            valid_hue = hue[saturation > 30]
        
            if valid_hue.size == 0:
                return [0.0] * 12
        
            histogram, _ = np.histogram(
                valid_hue,
                bins=12,
                range=(0, 180)
            )
        
            percentages = histogram / histogram.sum() * 100
        
            return [float(value) for value in percentages]
        
        
        hue_distribution = calculate_hue_distribution(hsv_frame)
        
        hsv_regions = {
            "left": hsv_frame[:, :third],
            "center": hsv_frame[:, third:third * 2],
            "right": hsv_frame[:, third * 2:]
        }
        
        regional_hue = {}
        
        for name, region in hsv_regions.items():
            regional_hue[name] = calculate_hue_distribution(region)

        visual_data = {
            "brightness": brightness,
            "regional_brightness": regional_brightness,
            "motion": motion,
            "regional_motion": regional_motion,
            "rgb_intensity": rgb_intensity,
            "regional_rgb": regional_rgb,
            "saturation": saturation,
            "regional_saturation": regional_saturation,
            "hue_distribution": hue_distribution,
            "regional_hue": regional_hue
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
