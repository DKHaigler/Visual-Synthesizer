
import cv2

from vision import VisionSystem
from sound_engine.first_sound import SoundEngine
from visual_audio_mapper import VisualAudioMapper


vision = VisionSystem()
engine = SoundEngine()
mapper = VisualAudioMapper()


try:
    vision.start()
    engine.start()

    print("Visual Synthesizer is running!")
    print("Press Q to quit.")

    while True:

        # Get visual information
        visual_data, frame = vision.get_visual_data()

        # Translate visual information into audio parameters
        audio_parameters = mapper.process(visual_data)

        # Send parameters to the sound engine
        engine.set_frequency(audio_parameters["frequency"])
        engine.set_volume(audio_parameters["volume"])
        engine.set_pan(audio_parameters["pan"])
        engine.set_waveform(audio_parameters["waveform"])

        # Display current audio parameters
        cv2.putText(
            frame,
            f"Frequency: {audio_parameters['frequency']:.1f} Hz",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Volume: {audio_parameters['volume']:.2f}",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Pan: {audio_parameters['pan']:.2f}",
            (20, 105),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Waveform: {audio_parameters['waveform']}",
            (20, 140),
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
