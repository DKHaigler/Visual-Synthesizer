
import cv2
import numpy as np

from vision import VisionSystem
from sound_engine.first_sound import SoundEngine


vision = VisionSystem()
engine = SoundEngine()


try:
    vision.start()
    engine.start()

    print("Visual Synthesizer is running!")
    print("Press Q to quit.")

    while True:

        visual_data, frame = vision.get_visual_data()

        # Get color measurements
        hue_distribution = visual_data["hue_distribution"]
        saturation = visual_data["saturation"]
        rgb = visual_data["rgb_intensity"]

        # Find the dominant hue
        if sum(hue_distribution) > 0:
            dominant_hue = int(np.argmax(hue_distribution))

            frequency = np.interp(
                dominant_hue,
                [0, 11],
                [110, 880]
            )
        else:
            frequency = 440

        # Saturation controls volume
        volume = np.interp(
            saturation,
            [0, 255],
            [0.05, 0.8]
        )

        # Red and blue intensity control stereo position
        pan = np.clip(
            (rgb["red"] - rgb["blue"]) / 255,
            -1,
            1
        )

        # Update sound engine
        engine.set_frequency(frequency)
        engine.set_volume(volume)
        engine.set_pan(pan)

        # Display current sound settings
        cv2.putText(
            frame,
            f"Frequency: {frequency:.1f} Hz",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Volume: {volume:.2f}",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Pan: {pan:.2f}",
            (20, 105),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        cv2.imshow("Visual Synthesizer", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    engine.stop()
    vision.stop()