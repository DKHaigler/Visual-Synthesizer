
import numpy as np
import sounddevice as sd


class SoundEngine:

    def __init__(self, sample_rate=44100):
        self.sample_rate = sample_rate

        self.waveform = "sine"
        self.previous_waveform = "sine"

        self.smoothing = 0.002
        self.transition_samples = int(sample_rate * 0.1)
        self.transition_position = self.transition_samples

        self.fade_samples = sample_rate
        self.sample_position = 0

        self.attack_samples = int(sample_rate * 0.025)
        self.release_samples = int(sample_rate * 0.25)

        self.mix_gain = 0.65

        self.regions = ["left", "center", "right"]

        self.voices = {
            region: {
                "frequency": 440.0,
                "target_frequency": 440.0,
                "volume": 0.0,
                "target_volume": 0.0,
                "pan": pan,
                "target_pan": pan,
                "cutoff": 9000.0,
                "target_cutoff": 9000.0,
                "filter_state": 0.0,
                "gate": False,
                "gate_level": 0.0,
                "phase": 0.0
            }
            for region, pan in {
                "left": -0.8,
                "center": 0.0,
                "right": 0.8
            }.items()
        }

        self.stream = None

    def start(self):
        if self.stream is not None:
            return

        self.sample_position = 0

        for voice in self.voices.values():
            voice["phase"] = 0.0
            voice["gate_level"] = 0.0
            voice["filter_state"] = 0.0

        self.stream = sd.OutputStream(
            samplerate=self.sample_rate,
            channels=2,
            dtype="float32",
            callback=self._audio_callback
        )

        self.stream.start()
        print("Polyphonic sound engine started.")

    def set_voices(self, voices):
        for region, parameters in voices.items():

            if region not in self.voices:
                continue

            voice = self.voices[region]

            frequency = parameters["frequency"]
            volume = parameters["volume"]
            pan = parameters["pan"]
            gate = parameters["gate"]
            cutoff = parameters["cutoff"]

            if 0 < frequency <= self.sample_rate / 2:
                voice["target_frequency"] = float(frequency)

            if 0 <= volume <= 1:
                voice["target_volume"] = float(volume)

            if -1 <= pan <= 1:
                voice["target_pan"] = float(pan)

            if 20 <= cutoff <= self.sample_rate / 2:
                voice["target_cutoff"] = float(cutoff)

            voice["gate"] = bool(gate)

    def set_waveform(self, waveform):
        available = ["sine", "square", "sawtooth", "triangle"]

        if waveform not in available:
            raise ValueError(
                f"Unknown waveform. Choose from: {available}"
            )

        if waveform != self.waveform:
            self.previous_waveform = self.waveform
            self.waveform = waveform
            self.transition_position = 0

    def _generate_waveform(self, phases, waveform):

        sine_wave = np.sin(phases)

        if waveform == "sine":
            return sine_wave

        elif waveform == "square":
            return np.where(sine_wave >= 0, 1.0, -1.0)

        elif waveform == "sawtooth":
            cycle = np.mod(phases, 2 * np.pi) / (2 * np.pi)
            return 2 * cycle - 1

        elif waveform == "triangle":
            cycle = np.mod(phases, 2 * np.pi) / (2 * np.pi)
            return 1 - 4 * np.abs(cycle - 0.5)

    def _apply_low_pass_filter(self, audio, cutoff, voice):
        """
        Apply a smoothed one-pole low-pass filter.
        Each voice maintains its own filter state.
        """

        filtered_audio = np.empty_like(audio)

        filter_state = voice["filter_state"]

        for i in range(len(audio)):
            coefficient = 1 - np.exp(
                -2 * np.pi * cutoff[i] / self.sample_rate
            )

            filter_state += coefficient * (
                audio[i] - filter_state
            )

            filtered_audio[i] = filter_state

        voice["filter_state"] = filter_state

        return filtered_audio

    def _audio_callback(self, outdata, frames, time_info, status):

        smoothing_curve = 1 - np.exp(
            -np.arange(1, frames + 1) * self.smoothing
        )

        stereo_mix = np.zeros((frames, 2), dtype=np.float64)

        for voice in self.voices.values():

            # Smooth individual voice parameters
            frequency = voice["frequency"] + (
                voice["target_frequency"] - voice["frequency"]
            ) * smoothing_curve

            volume = voice["volume"] + (
                voice["target_volume"] - voice["volume"]
            ) * smoothing_curve

            pan = voice["pan"] + (
                voice["target_pan"] - voice["pan"]
            ) * smoothing_curve

            cutoff = voice["cutoff"] + (
                voice["target_cutoff"] - voice["cutoff"]
            ) * smoothing_curve

            # Generate oscillator
            phase_steps = (
                2 * np.pi * frequency / self.sample_rate
            )

            phases = (
                voice["phase"]
                + np.cumsum(phase_steps)
                - phase_steps
            )

            new_audio = self._generate_waveform(
                phases,
                self.waveform
            )

            # Crossfade waveform changes
            if self.transition_position < self.transition_samples:

                old_audio = self._generate_waveform(
                    phases,
                    self.previous_waveform
                )

                transition_curve = np.clip(
                    (
                        self.transition_position
                        + np.arange(frames)
                    ) / self.transition_samples,
                    0,
                    1
                )

                audio = (
                    old_audio * (1 - transition_curve)
                    + new_audio * transition_curve
                )

            else:
                audio = new_audio

            # Independent attack and release envelope
            target_gate = 1.0 if voice["gate"] else 0.0

            if target_gate > voice["gate_level"]:
                envelope_samples = self.attack_samples
            else:
                envelope_samples = self.release_samples

            envelope_curve = 1 - np.exp(
                -np.arange(1, frames + 1) / envelope_samples
            )

            gate_envelope = voice["gate_level"] + (
                target_gate - voice["gate_level"]
            ) * envelope_curve

            voice["gate_level"] = gate_envelope[-1]

            audio *= gate_envelope

            # Apply independent low-pass filter
            audio = self._apply_low_pass_filter(
                audio,
                cutoff,
                voice
            )

            audio *= volume

            # Independent stereo positioning
            left_gain = np.sqrt((1 - pan) / 2)
            right_gain = np.sqrt((1 + pan) / 2)

            stereo_mix[:, 0] += audio * left_gain
            stereo_mix[:, 1] += audio * right_gain

            # Preserve individual voice states
            voice["phase"] = (
                voice["phase"] + np.sum(phase_steps)
            ) % (2 * np.pi)

            voice["frequency"] = frequency[-1]
            voice["volume"] = volume[-1]
            voice["pan"] = pan[-1]
            voice["cutoff"] = cutoff[-1]

        # Advance shared waveform transition
        self.transition_position = min(
            self.transition_position + frames,
            self.transition_samples
        )

        # Overall startup fade
        if self.sample_position < self.fade_samples:

            startup_envelope = np.clip(
                (
                    self.sample_position + np.arange(frames)
                ) / self.fade_samples,
                0,
                1
            )

            stereo_mix *= startup_envelope[:, np.newaxis]

        # Mix headroom and clipping protection
        stereo_mix *= self.mix_gain
        stereo_mix = np.clip(stereo_mix, -1.0, 1.0)

        outdata[:] = stereo_mix.astype(np.float32)

        self.sample_position += frames

    def stop(self):
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None
