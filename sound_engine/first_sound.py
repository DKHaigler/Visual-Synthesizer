
import numpy as np
import sounddevice as sd


class SoundEngine:

    def __init__(self, sample_rate=44100):
        self.sample_rate = sample_rate

        self.frequency = 440.0
        self.volume = 0.5
        self.pan = 0.0

        self.phase = 0.0
        self.sample_position = 0
        self.fade_samples = sample_rate

        self.stream = None

    def start(self):
        if self.stream is not None:
            return

        self.phase = 0.0
        self.sample_position = 0

        self.stream = sd.OutputStream(
            samplerate=self.sample_rate,
            channels=2,
            dtype="float32",
            callback=self._audio_callback
        )

        self.stream.start()
        print("Sound engine started.")

    def set_frequency(self, frequency):
        if not 0 < frequency <= self.sample_rate / 2:
            raise ValueError("Invalid frequency.")

        self.frequency = float(frequency)

    def set_volume(self, volume):
        if not 0 <= volume <= 1:
            raise ValueError("Volume must be between 0 and 1.")

        self.volume = float(volume)

    def set_pan(self, pan):
        if not -1 <= pan <= 1:
            raise ValueError("Pan must be between -1 and 1.")

        self.pan = float(pan)

    def _audio_callback(self, outdata, frames, time_info, status):

        positions = np.arange(frames)

        phase_steps = (
            2 * np.pi * self.frequency / self.sample_rate
        )

        audio = self.volume * np.sin(
            self.phase + phase_steps * positions
        )

        # Initial fade-in
        if self.sample_position < self.fade_samples:
            envelope = np.clip(
                (self.sample_position + positions) / self.fade_samples,
                0,
                1
            )
            audio *= envelope

        # Stereo panning
        left_gain = np.sqrt((1 - self.pan) / 2)
        right_gain = np.sqrt((1 + self.pan) / 2)

        outdata[:, 0] = audio * left_gain
        outdata[:, 1] = audio * right_gain

        # Preserve waveform phase between chunks
        self.phase = (
            self.phase + phase_steps * frames
        ) % (2 * np.pi)

        self.sample_position += frames

    def stop(self):
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None

        print("Sound engine stopped.")


if __name__ == "__main__":

    import time

    engine = SoundEngine()

    try:
        engine.start()

        time.sleep(2)
        engine.set_pan(-1)

        time.sleep(2)
        engine.set_pan(1)

        time.sleep(2)
        engine.set_frequency(880)

        time.sleep(2)

    finally:
        engine.stop()
