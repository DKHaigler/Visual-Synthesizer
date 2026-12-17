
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

        voices = audio_parameters["voices"]

        for region, voice in voices.items():
            print(
                f"{region.upper()} | "
                f"Frequency: {voice['frequency']:.1f} Hz | "
                f"Volume: {voice['volume']:.2f} | "
                f"Gate: {voice['gate']}"
            )

        # Send parameters to the sound engine
        engine.set_voices(audio_parameters["voices"])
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

        cv2.putText(
            frame,
            f"Gate: {'ON' if audio_parameters['gate'] else 'OFF'}",
            (20, 175),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        scale_name = mapper.current_scale.capitalize()
        root_name = mapper.note_names[mapper.root_note]

        cv2.putText(
            frame,
            f"Key: {root_name} {scale_name}",
            (20, 210),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        cv2.imshow("Visual Synthesizer", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        
        elif key == ord("1"):
            mapper.set_scale("chromatic")
            print("Scale: Chromatic")
        
        elif key == ord("2"):
            mapper.set_scale("major")
            print("Scale: C Major")
        
        elif key == ord("3"):
            mapper.set_scale("minor")
            print("Scale: A Minor")

        elif key == ord("z"):
            mapper.set_root_note(mapper.root_note - 1)

        elif key == ord("x"):
            mapper.set_root_note(mapper.root_note + 1)

finally:
    engine.stop()
    vision.stop()
