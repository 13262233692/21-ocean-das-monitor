import numpy as np
import xarray as xr
import h5py
import io
from dataclasses import dataclass, field
from typing import Optional, Tuple
import logging

logger = logging.getLogger(__name__)


@dataclass
class DASFrame:
    fiber_index: np.ndarray
    time_index: np.ndarray
    phase_data: np.ndarray
    strain_rate: Optional[np.ndarray] = None
    timestamp: float = field(default_factory=lambda: __import__('time').time())

    @property
    def shape(self) -> Tuple[int, int]:
        return self.phase_data.shape


class HDF5StreamParser:
    """HDF5二进制连续矩阵流解析器。

    解析高速解调仪下发的HDF5数据流，单帧包含上万个光纤散射点
    在时间轴上的相位变动。
    """

    def __init__(self,
                 dataset_path: str = "/phase",
                 fiber_axis: int = 0,
                 time_axis: int = 1,
                 spatial_sampling_m: float = 1.0,
                 temporal_sampling_hz: float = 1000.0):
        self.dataset_path = dataset_path
        self.fiber_axis = fiber_axis
        self.time_axis = time_axis
        self.spatial_sampling_m = spatial_sampling_m
        self.temporal_sampling_hz = temporal_sampling_hz
        self._prev_frame: Optional[DASFrame] = None

    def parse_bytes(self, raw_bytes: bytes) -> DASFrame:
        """从原始HDF5字节流解析一帧DAS数据。"""
        try:
            buf = io.BytesIO(raw_bytes)
            with h5py.File(buf, 'r') as f:
                if self.dataset_path not in f:
                    raise KeyError(f"Dataset {self.dataset_path} not found in HDF5 stream")
                phase_data = f[self.dataset_path][:]

            phase_data = np.asarray(phase_data, dtype=np.float64)

            if self.fiber_axis != 0 or self.time_axis != 1:
                phase_data = np.moveaxis(phase_data,
                                         [self.fiber_axis, self.time_axis],
                                         [0, 1])

            n_fiber, n_time = phase_data.shape
            fiber_index = np.arange(n_fiber) * self.spatial_sampling_m
            time_index = np.arange(n_time) / self.temporal_sampling_hz

            return DASFrame(
                fiber_index=fiber_index,
                time_index=time_index,
                phase_data=phase_data,
            )

        except Exception as e:
            logger.error(f"Failed to parse HDF5 stream: {e}")
            raise

    def parse_from_file(self, filepath: str, frame_idx: int = 0) -> DASFrame:
        """从HDF5文件中读取指定帧用于离线测试。"""
        with h5py.File(filepath, 'r') as f:
            if self.dataset_path not in f:
                raise KeyError(f"Dataset {self.dataset_path} not found in {filepath}")
            ds = f[self.dataset_path]
            phase_data = ds[frame_idx] if ds.ndim == 3 else ds[:]

        phase_data = np.asarray(phase_data, dtype=np.float64)
        if phase_data.ndim == 2 and self.fiber_axis != 0:
            phase_data = np.moveaxis(phase_data,
                                     [self.fiber_axis, self.time_axis],
                                     [0, 1])

        n_fiber, n_time = phase_data.shape
        fiber_index = np.arange(n_fiber) * self.spatial_sampling_m
        time_index = np.arange(n_time) / self.temporal_sampling_hz

        return DASFrame(
            fiber_index=fiber_index,
            time_index=time_index,
            phase_data=phase_data,
        )


class StrainRateCalculator:
    """在时间轴上进行严格的一阶差分求得瞬时应变率（Strain Rate）。

    strain_rate[i, t] = (phase[i, t] - phase[i, t-1]) / dt
    """

    def __init__(self, temporal_sampling_hz: float = 1000.0):
        self.dt = 1.0 / temporal_sampling_hz

    def compute(self, frame: DASFrame) -> DASFrame:
        """对单帧数据在时间轴上计算一阶差分得到应变率。

        若存在上一帧缓存，则利用上一帧的最后一列进行跨帧差分，
        以避免帧边界处的时间连续性断裂。
        """
        phase = frame.phase_data

        if self._prev_phase is not None and self._prev_phase.shape[0] == phase.shape[0]:
            prev_last_col = self._prev_phase[:, -1:]
            extended = np.hstack([prev_last_col, phase])
            strain_rate = np.diff(extended, axis=1) / self.dt
        else:
            strain_rate = np.diff(phase, axis=1, prepend=phase[:, :1]) / self.dt

        self._prev_phase = phase.copy()

        frame.strain_rate = strain_rate
        return frame

    def compute_continuous(self, phase: np.ndarray) -> np.ndarray:
        """直接对二维相位矩阵计算应变率。"""
        return np.diff(phase, axis=1, prepend=phase[:, :1]) / self.dt

    _prev_phase: Optional[np.ndarray] = None

    def reset(self):
        self._prev_phase = None


def frame_to_xarray(frame: DASFrame, use_strain_rate: bool = True) -> xr.DataArray:
    """将DASFrame封装为Xarray DataArray，便于后续Dask分块处理。"""
    data = frame.strain_rate if (use_strain_rate and frame.strain_rate is not None) else frame.phase_data
    n_time = data.shape[1]
    time_idx = frame.time_index[:n_time] if n_time <= len(frame.time_index) else frame.time_index

    return xr.DataArray(
        data,
        dims=["fiber", "time"],
        coords={
            "fiber": frame.fiber_index,
            "time": time_idx,
        },
        attrs={
            "timestamp": frame.timestamp,
            "units": "rad/s" if use_strain_rate else "rad",
        },
    )
