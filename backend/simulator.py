import numpy as np
import h5py
import io
import time
from dataclasses import dataclass, field
from typing import List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


@dataclass
class EventConfig:
    event_type: str
    fiber_position_m: float
    start_time_s: float
    duration_s: float
    amplitude: float
    frequency_hz: float = 200.0
    event_id: int = field(default_factory=lambda: np.random.randint(0, 100000))


EVENT_PRESETS = {
    "mechanical_knock": {
        "event_type": "机械敲击",
        "amplitude": 3.0,
        "duration_s": 0.15,
        "frequency_hz": 350.0,
    },
    "gas_leak": {
        "event_type": "气体泄漏",
        "amplitude": 1.5,
        "duration_s": 2.0,
        "frequency_hz": 800.0,
    },
    "liquid_leak": {
        "event_type": "液体泄漏",
        "amplitude": 1.0,
        "duration_s": 3.0,
        "frequency_hz": 150.0,
    },
    "background_noise": {
        "event_type": "背景环境噪声",
        "amplitude": 0.15,
        "duration_s": 0.0,
        "frequency_hz": 50.0,
    },
}


class DASSimulator:
    """DAS数据模拟器，生成含多种声纹事件的合成相位数据流。

    模拟深海油气输送管线上的机械敲击、气液体泄漏等微观声纹异动。
    """

    def __init__(self,
                 n_fiber_points: int = 10000,
                 n_time_points_per_frame: int = 512,
                 spatial_sampling_m: float = 1.0,
                 temporal_sampling_hz: float = 4000.0,
                 pipeline_length_m: Optional[float] = None,
                 noise_level: float = 0.2,
                 seed: Optional[int] = None):

        self.n_fiber = n_fiber_points
        self.n_time_per_frame = n_time_points_per_frame
        self.spatial_sampling_m = spatial_sampling_m
        self.temporal_sampling_hz = temporal_sampling_hz
        self.dt = 1.0 / temporal_sampling_hz
        self.pipeline_length_m = pipeline_length_m or (n_fiber_points * spatial_sampling_m)
        self.noise_level = noise_level

        if seed is not None:
            np.random.seed(seed)

        self.fiber_index = np.arange(n_fiber_points) * spatial_sampling_m
        self._global_time_offset = 0.0
        self._frame_count = 0
        self._events: List[EventConfig] = []
        self._scheduled_events: List[EventConfig] = []

    def _get_current_time_range(self) -> Tuple[float, float]:
        t_start = self._global_time_offset
        t_end = t_start + self.n_time_per_frame * self.dt
        return t_start, t_end

    def schedule_event(self,
                       event_type: str,
                       fiber_position_m: Optional[float] = None,
                       start_delay_s: float = 0.0,
                       **overrides):
        """调度一个事件在未来某一时刻触发。"""
        preset = EVENT_PRESETS.get(event_type, EVENT_PRESETS["mechanical_knock"]).copy()
        preset.update(overrides)

        if fiber_position_m is None:
            fiber_position_m = np.random.uniform(
                self.pipeline_length_m * 0.1,
                self.pipeline_length_m * 0.9,
            )

        t_start, _ = self._get_current_time_range()
        event = EventConfig(
            event_type=preset["event_type"],
            fiber_position_m=fiber_position_m,
            start_time_s=t_start + start_delay_s,
            duration_s=preset["duration_s"],
            amplitude=preset["amplitude"],
            frequency_hz=preset["frequency_hz"],
        )
        self._scheduled_events.append(event)
        logger.info(f"Scheduled event: {event.event_type} at "
                     f"{event.fiber_position_m:.1f}m, start={event.start_time_s:.3f}s")
        return event

    def _spatial_envelope(self, center_m: float, sigma_m: float = 3.0) -> np.ndarray:
        """沿光纤轴生成高斯空间包络。"""
        dist = self.fiber_index - center_m
        return np.exp(-0.5 * (dist / sigma_m) ** 2)

    def _temporal_waveform(self, times: np.ndarray, event: EventConfig) -> np.ndarray:
        """生成事件的时间波形。"""
        if event.duration_s <= 0:
            env = np.ones_like(times)
        else:
            rel_time = times - event.start_time_s
            env = np.exp(-0.5 * ((rel_time - event.duration_s / 2) / (event.duration_s / 4)) ** 2)
            env *= (rel_time >= 0) & (rel_time <= event.duration_s * 1.5)

        phase = 2 * np.pi * event.frequency_hz * (times - event.start_time_s)
        chirp = 1.0 + 0.3 * np.sin(2 * np.pi * 0.5 * (times - event.start_time_s))
        waveform = event.amplitude * env * np.sin(phase * chirp)

        return waveform

    def _generate_background_noise(self, times: np.ndarray) -> np.ndarray:
        """生成有色背景噪声（低频流动噪声 + 高频随机噪声）。"""
        n_fiber = self.n_fiber
        n_time = len(times)

        low_freq_noise = np.random.normal(0, self.noise_level * 0.6, (n_fiber, n_time))
        kernel_len = min(32, n_time)
        kernel = np.exp(-np.arange(kernel_len) / 8.0)
        kernel /= kernel.sum()
        for i in range(n_fiber):
            low_freq_noise[i, :] = np.convolve(low_freq_noise[i, :], kernel, mode="same")

        high_freq_noise = np.random.normal(0, self.noise_level * 0.4, (n_fiber, n_time))

        flow_variation = 0.1 * np.sin(2 * np.pi * 0.02 * times)[np.newaxis, :]
        spatial_mod = 1.0 + 0.05 * np.sin(2 * np.pi * self.fiber_index / 500.0)[:, np.newaxis]

        return (low_freq_noise + high_freq_noise) * spatial_mod + flow_variation

    def generate_frame(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """生成一帧合成相位数据。

        Returns:
            (phase_data, fiber_index, time_index)
        """
        t_start, t_end = self._get_current_time_range()
        time_index = np.arange(self.n_time_per_frame) * self.dt + t_start

        phase = self._generate_background_noise(time_index)

        t_start, t_end = self._get_current_time_range()
        active_events = [e for e in self._scheduled_events
                         if e.start_time_s <= t_end and
                         (e.start_time_s + max(e.duration_s, 0.5) * 2) >= t_start]

        for event in active_events:
            spatial_env = self._spatial_envelope(event.fiber_position_m)
            temporal_wave = self._temporal_waveform(time_index, event)
            phase += spatial_env[:, np.newaxis] * temporal_wave[np.newaxis, :]

        self._global_time_offset = t_end
        self._frame_count += 1

        self._scheduled_events = [e for e in self._scheduled_events
                                   if (e.start_time_s + max(e.duration_s, 0.5) * 3) >= t_end]

        return phase, self.fiber_index.copy(), time_index

    def generate_hdf5_frame(self) -> bytes:
        """生成HDF5格式的二进制帧，模拟解调仪下发的数据流。"""
        phase, _, _ = self.generate_frame()

        buf = io.BytesIO()
        with h5py.File(buf, "w") as f:
            f.create_dataset("/phase", data=phase.astype(np.float32))
            f.attrs["frame_index"] = self._frame_count
            f.attrs["timestamp"] = time.time()
            f.attrs["spatial_sampling_m"] = self.spatial_sampling_m
            f.attrs["temporal_sampling_hz"] = self.temporal_sampling_hz

        return buf.getvalue()

    def save_demo_dataset(self, filepath: str, n_frames: int = 10,
                          inject_events: bool = True):
        """保存一个演示用的多帧HDF5数据集。"""
        phases = []
        for i in range(n_frames):
            if inject_events and i == n_frames // 2:
                self.schedule_event("mechanical_knock", fiber_position_m=2000.0, start_delay_s=0.0)
                self.schedule_event("gas_leak", fiber_position_m=5000.0, start_delay_s=0.0)
                self.schedule_event("liquid_leak", fiber_position_m=8000.0, start_delay_s=0.0)
            phase, fi, ti = self.generate_frame()
            phases.append(phase)

        with h5py.File(filepath, "w") as f:
            f.create_dataset("/phase", data=np.stack(phases, axis=0).astype(np.float32))
            f.create_dataset("/fiber_index", data=self.fiber_index)
            f.create_dataset("/time_index_per_frame",
                             data=np.arange(self.n_time_per_frame) * self.dt)
            f.attrs["n_frames"] = n_frames
            f.attrs["n_fiber"] = self.n_fiber
            f.attrs["n_time_per_frame"] = self.n_time_per_frame

        logger.info(f"Saved demo dataset to {filepath}, shape={np.stack(phases).shape}")

    def reset(self):
        self._global_time_offset = 0.0
        self._frame_count = 0
        self._scheduled_events.clear()
