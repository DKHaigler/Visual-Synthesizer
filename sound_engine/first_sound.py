
import numpy as np
import sounddevice as sd
import time


class SoundEngine:

    def __init__(self, sample_rate=44100):
        self.sample_rate = sample_rate

        self.frequency = 440.0
        self.volume = 0.5
        self.pan = 0.0
        self.waveform = "sine"

        self.target_frequency = 440.0
        self.target_volume = 0.5
        self.target_pan = 0.0

        self.phase = 0.0
        self.sample_position = 0
        self.fade_samples = sample_rate

        self.smoothing = 0.002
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
        if 0 < frequency <= self.sample_rate / 2:
            self.target_frequency = float(frequency)

    def set_volume(self, volume):
        if 0 <= volume <= 1:
            self.target_volume = float(volume)

    def set_pan(self, pan):
        if -1 <= pan <= 1:
            self.target_pan = float(pan)

    def set_waveform(self, waveform):
        available = ["sine", "square", "sawtooth", "triangle"]

        if waveform not in available:
            raise ValueError(
                f"Unknown waveform. Choose from: {available}"
            )

        self.waveform = waveform

    def _audio_callback(self, outdata, frames, time_info, status):

        # Smooth parameter transitions
        smoothing_curve = 1 - np.exp(
            -np.arange(1, frames + 1) * self.smoothing
        )

        frequency = self.frequency + (
            self.target_frequency - self.frequency
        ) * smoothing_curve

        volume = self.volume + (
            self.target_volume - self.volume
        ) * smoothing_curve

        pan = self.pan + (
            self.target_pan - self.pan
        ) * smoothing_curve

        # Generate phase positions
        phase_steps = 2 * np.pi * frequency / self.sample_rate

        phases = (
            self.phase + np.cumsum(phase_steps) - phase_steps
        )

        sine_wave = np.sin(phases)

        # Select waveform
        if self.waveform == "sine":
            audio = sine_wave

        elif self.waveform == "square":
            audio = np.where(sine_wave >= 0, 1.0, -1.0)

        elif self.waveform == "sawtooth":
            cycle = np.mod(phases, 2 * np.pi) / (2 * np.pi)
            audio = 2 * cycle - 1

        elif self.waveform == "triangle":
            cycle = np.mod(phases, 2 * np.pi) / (2 * np.pi)
            audio = 1 - 4 * np.abs(cycle - 0.5)

        # Apply volume
        audio = audio * volume

        # Initial fade-in
        if self.sample_position < self.fade_samples:
            envelope = np.clip(
                (self.sample_position + np.arange(frames))
                / self.fade_samples,
                0,
                1
            )

            audio *= envelope

        # Stereo panning
        left_gain = np.sqrt((1 - pan) / 2)
        right_gain = np.sqrt((1 + pan) / 2)

        outdata[:, 0] = audio * left_gain
        outdata[:, 1] = audio * right_gain

        # Preserve phase and parameter states
        self.phase = (
            self.phase + np.sum(phase_steps)
        ) % (2 * np.pi)

        self.frequency = frequency[-1]
        self.volume = volume[-1]
        self.pan = pan[-1]

        self.sample_position += frames

    def stop(self):
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None

        print("Sound engine stopped.")


# Test waveform selection
if __name__ == "__main__":

    engine = SoundEngine()

    try:
        engine.start()

        waveforms = ["sine", "square", "sawtooth", "triangle"]

        for waveform in waveforms:
            print(f"Playing {waveform} waveform")
            engine.set_waveform(waveform)
            time.sleep(3)

    finally:
        engine.stop()
