
import numpy as np


class VisualAudioMapper:

    def __init__(self):
        self.min_frequency = 110
        self.max_frequency = 880

        self.min_volume = 0.05
        self.max_volume = 0.8

        self.waveforms = ["sine", "triangle", "square", "sawtooth"]

        self.current_waveform = "sine"
        self.pending_waveform = None
        self.waveform_stability_count = 0
        self.waveform_stability_threshold = 8

        self.motion_gate = False
        self.gate_on_threshold = 3.0
        self.gate_off_threshold = 1.5

        self.scales = {
            "chromatic": list(range(12)),
            "major": [0, 2, 4, 5, 7, 9, 11],
            "minor": [0, 2, 3, 5, 7, 8, 10]
        }

        self.current_scale = "chromatic"
        self.root_note = 0

        self.note_names = [
            "C", "C#", "D", "D#", "E", "F",
            "F#", "G", "G#", "A", "A#", "B"
        ]

        self.regions = ["left", "center", "right"]

        self.region_gates = {
            "left": False,
            "center": False,
            "right": False
        }

    def quantize_frequency(self, frequency):

        midi_note = 69 + 12 * np.log2(frequency / 440)

        allowed_notes = self.scales[self.current_scale]

        candidates = range(
            int(np.floor(midi_note)) - 12,
            int(np.floor(midi_note)) + 14
        )

        valid_notes = [
            note for note in candidates
            if (note - self.root_note) % 12 in allowed_notes
        ]

        closest_note = min(
            valid_notes,
            key=lambda note: abs(note - midi_note)
        )

        return float(
            440 * (2 ** ((closest_note - 69) / 12))
        )

    def process_region(self, region, visual_data):

        # Get this region's visual measurements
        brightness = visual_data["regional_brightness"][region]
        motion = visual_data["regional_motion"][region]
        saturation = visual_data["regional_saturation"][region]
        hue_distribution = visual_data["regional_hue"][region]

        # FREQUENCY: Regional hue and brightness
        if sum(hue_distribution) > 0:
            hue_index = int(np.argmax(hue_distribution))
        else:
            hue_index = 0

        hue_frequency = np.interp(
            hue_index,
            [0, 11],
            [self.min_frequency, self.max_frequency]
        )

        brightness_frequency = np.interp(
            brightness,
            [0, 255],
            [110, 880]
        )

        frequency = (
            hue_frequency * 0.8 +
            brightness_frequency * 0.2
        )

        frequency = float(np.clip(
            frequency,
            self.min_frequency,
            self.max_frequency
        ))

        frequency = self.quantize_frequency(frequency)

        # VOLUME: Regional saturation and motion
        normalized_saturation = np.clip(saturation / 255, 0, 1)
        normalized_motion = np.clip(motion / 15, 0, 1)

        combined_volume = (
            normalized_saturation * 0.65 +
            normalized_motion * 0.35
        )

        volume = np.interp(
            combined_volume,
            [0, 1],
            [self.min_volume, self.max_volume]
        )

        # GATE: Independent motion detection
        if not self.region_gates[region] and motion >= self.gate_on_threshold:
            self.region_gates[region] = True

        elif self.region_gates[region] and motion <= self.gate_off_threshold:
            self.region_gates[region] = False

        # PAN: Give each region a stereo position
        pan_positions = {
            "left": -0.8,
            "center": 0.0,
            "right": 0.8
        }

        # FILTER: Independent regional brightness and saturation
        normalized_brightness = np.clip(brightness / 255, 0, 1)

        filter_position = (
            normalized_brightness * 0.8 +
            normalized_saturation * 0.2
        )

        cutoff = np.interp(
            filter_position,
            [0, 1],
            [300, 9000]
        )

        return {
            "frequency": frequency,
            "volume": float(volume),
            "pan": pan_positions[region],
            "gate": self.region_gates[region],
            "cutoff": float(cutoff)
        }

    def set_scale(self, scale):

        if scale not in self.scales:
            raise ValueError(
                f"Unknown scale. Choose from: {list(self.scales)}"
            )

        self.current_scale = scale

    def set_root_note(self, root_note):

        self.root_note = root_note % 12

    def process(self, visual_data):

        brightness = visual_data["brightness"]
        motion = visual_data["motion"]
        saturation = visual_data["saturation"]

        rgb = visual_data["rgb_intensity"]
        hue_distribution = visual_data["hue_distribution"]

        regional_brightness = visual_data["regional_brightness"]
        regional_motion = visual_data["regional_motion"]
        regional_rgb = visual_data["regional_rgb"]
        regional_saturation = visual_data["regional_saturation"]
        regional_hue = visual_data["regional_hue"]

        # PROCESS THREE INDEPENDENT REGIONAL VOICES
        voices = {
            region: self.process_region(region, visual_data)
            for region in self.regions
        }

        # FREQUENCY: Overall and regional hue
        if sum(hue_distribution) > 0:
            global_hue = int(np.argmax(hue_distribution))
        else:
            global_hue = 0

        dominant_region = max(
            regional_saturation,
            key=regional_saturation.get
        )

        region_hue_distribution = regional_hue[dominant_region]

        if sum(region_hue_distribution) > 0:
            regional_hue_index = int(np.argmax(region_hue_distribution))
        else:
            regional_hue_index = global_hue

        combined_hue = (
            global_hue * 0.7 +
            regional_hue_index * 0.3
        )

        hue_frequency = np.interp(
            combined_hue,
            [0, 11],
            [self.min_frequency, self.max_frequency]
        )

        brightness_frequency = np.interp(
            brightness,
            [0, 255],
            [110, 880]
        )

        frequency = (
            hue_frequency * 0.8 +
            brightness_frequency * 0.2
        )

        brightness_position = (
            regional_brightness["right"] -
            regional_brightness["left"]
        ) / 255

        frequency += brightness_position * 60

        frequency = float(np.clip(
            frequency,
            self.min_frequency,
            self.max_frequency
        ))

        frequency = self.quantize_frequency(frequency)

        # VOLUME: Overall saturation and motion
        normalized_saturation = np.clip(saturation / 255, 0, 1)
        normalized_motion = np.clip(motion / 15, 0, 1)

        combined_volume = (
            normalized_saturation * 0.65 +
            normalized_motion * 0.35
        )

        volume = np.interp(
            combined_volume,
            [0, 1],
            [self.min_volume, self.max_volume]
        )

        # PAN: Color and regional activity
        global_color_balance = (rgb["red"] - rgb["blue"]) / 255

        regional_color_balance = (
            (regional_rgb["right"]["red"] -
             regional_rgb["right"]["blue"])
            -
            (regional_rgb["left"]["red"] -
             regional_rgb["left"]["blue"])
        ) / 510

        regional_motion_balance = (
            regional_motion["right"] -
            regional_motion["left"]
        ) / 15

        regional_brightness_balance = (
            regional_brightness["right"] -
            regional_brightness["left"]
        ) / 255

        pan = (
            global_color_balance * 0.35 +
            regional_color_balance * 0.25 +
            regional_motion_balance * 0.25 +
            regional_brightness_balance * 0.15
        )

        pan = float(np.clip(pan, -1, 1))

        # WAVEFORM: Hue selects base waveform
        hue_group = min(global_hue // 3, 3)

        if motion >= 15:
            motion_shift = 2
        elif motion >= 5:
            motion_shift = 1
        else:
            motion_shift = 0

        waveform_index = min(hue_group + motion_shift, 3)
        candidate_waveform = self.waveforms[waveform_index]

        # GLOBAL MOTION GATE
        if not self.motion_gate and motion >= self.gate_on_threshold:
            self.motion_gate = True

        elif self.motion_gate and motion <= self.gate_off_threshold:
            self.motion_gate = False

        gate = self.motion_gate

        # WAVEFORM STABILITY
        if candidate_waveform == self.current_waveform:
            self.pending_waveform = None
            self.waveform_stability_count = 0

        elif candidate_waveform == self.pending_waveform:
            self.waveform_stability_count += 1

        else:
            self.pending_waveform = candidate_waveform
            self.waveform_stability_count = 1

        if self.waveform_stability_count >= self.waveform_stability_threshold:
            self.current_waveform = candidate_waveform
            self.pending_waveform = None
            self.waveform_stability_count = 0

        waveform = self.current_waveform

        # GLOBAL FILTER: Preserve existing overall cutoff output
        normalized_brightness = np.clip(brightness / 255, 0, 1)
        normalized_saturation = np.clip(saturation / 255, 0, 1)

        filter_position = (
            normalized_brightness * 0.8 +
            normalized_saturation * 0.2
        )

        cutoff = np.interp(
            filter_position,
            [0, 1],
            [300, 9000]
        )

        return {
            "frequency": frequency,
            "volume": float(volume),
            "pan": pan,
            "waveform": waveform,
            "gate": gate,
            "voices": voices,
            "cutoff": float(cutoff)
        }
