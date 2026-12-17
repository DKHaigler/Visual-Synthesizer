
import numpy as np


class VisualAudioMapper:

    def __init__(self):
        self.min_frequency = 110
        self.max_frequency = 880

        self.min_volume = 0.05
        self.max_volume = 0.8

    def process(self, visual_data):

        hue_distribution = visual_data["hue_distribution"]
        saturation = visual_data["saturation"]
        rgb = visual_data["rgb_intensity"]

        # Hue controls frequency
        if sum(hue_distribution) > 0:
            dominant_hue = int(np.argmax(hue_distribution))

            frequency = np.interp(
                dominant_hue,
                [0, 11],
                [self.min_frequency, self.max_frequency]
            )
        else:
            frequency = 440.0

        # Saturation controls volume
        volume = np.interp(
            saturation,
            [0, 255],
            [self.min_volume, self.max_volume]
        )

        # Red/blue balance controls stereo position
        pan = np.clip(
            (rgb["red"] - rgb["blue"]) / 255,
            -1,
            1
        )

        return {
            "frequency": float(frequency),
            "volume": float(volume),
            "pan": float(pan)
        }
