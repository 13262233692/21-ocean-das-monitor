import numpy as np
import xarray as xr
import dask.array as da
from dataclasses import dataclass
from typing import Optional, Tuple, List
import logging

from hdf5_reader import read_hdf5_slice_safe

logger = logging.getLogger(__name__)


@dataclass
class ResampleConfig:
    """重采样配置参数。"""
    target_time_points: int = 256
    target_fiber_points: Optional[int] = None
    fiber_chunk_size: int = 512
    time_chunk_size: int = 256
    aggregation: str = "abs_max"
    percentile_clip: float = 99.5


class DaskResampler:
    """Dask并行重采样分块处理引擎。

    将高维DAS应变率矩阵按光纤轴和时间轴分块，
    并行重采样至适合前端渲染的分辨率。
    """

    def __init__(self, config: ResampleConfig = None):
        self.config = config or ResampleConfig()

    @staticmethod
    def _abs_max_1d(arr: np.ndarray) -> np.ndarray:
        return np.max(np.abs(arr), axis=-1)

    @staticmethod
    def _rms_1d(arr: np.ndarray) -> np.ndarray:
        return np.sqrt(np.mean(arr ** 2, axis=-1))

    @staticmethod
    def _percentile_clip(arr: np.ndarray, percentile: float) -> np.ndarray:
        if percentile <= 0 or percentile >= 100:
            return arr
        flat = np.abs(arr)
        if flat.size == 0:
            return arr
        threshold = np.percentile(flat, percentile)
        return np.clip(arr, -threshold, threshold)

    def _aggregate_block(self, block: np.ndarray, target_size: int, axis: int) -> np.ndarray:
        """对单个块沿指定轴进行聚合降采样。"""
        if block.shape[axis] <= target_size:
            return block

        n = block.shape[axis]
        segment_size = n // target_size
        remainder = n - segment_size * target_size

        if axis == 1:
            main = block[:, :segment_size * target_size]
            main = main.reshape(block.shape[0], target_size, segment_size)
            if self.config.aggregation == "rms":
                result = np.sqrt(np.mean(main ** 2, axis=2))
            else:
                result = np.max(np.abs(main), axis=2)

            if remainder > 0:
                tail = block[:, segment_size * target_size:]
                if self.config.aggregation == "rms":
                    tail_agg = np.sqrt(np.mean(tail ** 2, axis=1, keepdims=True))
                else:
                    tail_agg = np.max(np.abs(tail), axis=1, keepdims=True)
                result[:, -1] = np.maximum(result[:, -1], tail_agg[:, 0])
            return result
        else:
            main = block[:segment_size * target_size, :]
            main = main.reshape(target_size, segment_size, block.shape[1])
            if self.config.aggregation == "rms":
                result = np.sqrt(np.mean(main ** 2, axis=1))
            else:
                result = np.max(np.abs(main), axis=1)

            if remainder > 0:
                tail = block[segment_size * target_size:, :]
                if self.config.aggregation == "rms":
                    tail_agg = np.sqrt(np.mean(tail ** 2, axis=0, keepdims=True))
                else:
                    tail_agg = np.max(np.abs(tail), axis=0, keepdims=True)
                result[-1, :] = np.maximum(result[-1, :], tail_agg[0, :])
            return result

    def resample_numpy(self, data: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """直接对numpy数组进行重采样（不使用Dask，适用于小数据）。

        Returns:
            (resampled_data, fiber_coords, time_coords)
        """
        n_fiber, n_time = data.shape

        data = self._percentile_clip(data, self.config.percentile_clip)

        target_time = min(self.config.target_time_points, n_time)
        target_fiber = self.config.target_fiber_points or min(n_fiber, 2048)
        target_fiber = min(target_fiber, n_fiber)

        resampled = self._aggregate_block(data, target_time, axis=1)
        resampled = self._aggregate_block(resampled, target_fiber, axis=0)

        fiber_idx = np.linspace(0, n_fiber - 1, target_fiber, dtype=np.int32)
        time_idx = np.linspace(0, n_time - 1, target_time, dtype=np.int32)

        return resampled, fiber_idx, time_idx

    def resample_dask(self, data: xr.DataArray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """使用Dask对Xarray DataArray进行并行分块重采样。

        Args:
            data: Xarray DataArray, dims=[fiber, time]

        Returns:
            (resampled_data, fiber_coords, time_coords)
        """
        n_fiber, n_time = data.shape

        chunks = {
            "fiber": self.config.fiber_chunk_size,
            "time": self.config.time_chunk_size,
        }
        dask_da = data.chunk(chunks).data

        clipped = dask_da.map_blocks(
            self._percentile_clip,
            percentile=self.config.percentile_clip,
            dtype=dask_da.dtype,
        )

        target_time = min(self.config.target_time_points, n_time)
        target_fiber = self.config.target_fiber_points or min(n_fiber, 2048)
        target_fiber = min(target_fiber, n_fiber)

        fiber_step = max(1, n_fiber // target_fiber)
        time_step = max(1, n_time // target_time)

        def _fiber_resample(block):
            return self._aggregate_block(block, max(1, block.shape[0] // fiber_step), axis=0)

        def _time_resample(block):
            return self._aggregate_block(block, max(1, block.shape[1] // time_step), axis=1)

        resampled = clipped.map_blocks(
            _time_resample,
            dtype=clipped.dtype,
            chunks=(clipped.chunks[0], tuple(max(1, c // time_step) for c in clipped.chunks[1])),
        )

        resampled = resampled.map_blocks(
            _fiber_resample,
            dtype=resampled.dtype,
            chunks=(tuple(max(1, c // fiber_step) for c in resampled.chunks[0]), resampled.chunks[1]),
        )

        result = resampled.compute()

        if result.shape[0] != target_fiber or result.shape[1] != target_time:
            result = self._aggregate_block(result, target_time, axis=1)
            result = self._aggregate_block(result, target_fiber, axis=0)

        fiber_coords = data.coords["fiber"].values
        time_coords = data.coords["time"].values

        fiber_idx = np.linspace(0, len(fiber_coords) - 1, target_fiber, dtype=np.int32)
        time_idx = np.linspace(0, len(time_coords) - 1, target_time, dtype=np.int32)

        return result, fiber_coords[fiber_idx], time_coords[time_idx]

    def resample_for_frontend(self,
                              strain_rate: np.ndarray,
                              fiber_index: np.ndarray,
                              time_index: np.ndarray) -> dict:
        """生成前端可直接消费的重采样数据字典。"""
        if strain_rate.size > (self.config.fiber_chunk_size * self.config.time_chunk_size * 4):
            da_arr = xr.DataArray(
                strain_rate,
                dims=["fiber", "time"],
                coords={"fiber": fiber_index, "time": time_index},
            )
            resampled, f_coords, t_coords = self.resample_dask(da_arr)
        else:
            resampled, f_idx, t_idx = self.resample_numpy(strain_rate)
            f_coords = fiber_index[f_idx]
            t_coords = time_index[t_idx]

        abs_max = float(np.max(np.abs(resampled))) if resampled.size > 0 else 1.0
        if abs_max == 0:
            abs_max = 1.0

        normalized = (resampled / abs_max).astype(np.float32)

        return {
            "z": normalized.tolist(),
            "x": t_coords.tolist(),
            "y": f_coords.tolist(),
            "vmin": -1.0,
            "vmax": 1.0,
            "abs_max": abs_max,
            "shape": list(resampled.shape),
            "timestamp": __import__("time").time(),
        }


class RollingWindowCollector:
    """滚动窗口收集器，将多帧DAS数据拼接成连续的时间窗口，
    便于前端无缝横向平铺展示瀑布图。
    """

    def __init__(self,
                 max_frames: int = 50,
                 target_total_time_points: int = 1024):
        self.max_frames = max_frames
        self.target_total_time_points = target_total_time_points
        self._frames: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    def append(self, strain_rate: np.ndarray, fiber_index: np.ndarray, time_index: np.ndarray):
        self._frames.append((strain_rate.copy(), fiber_index.copy(), time_index.copy()))
        if len(self._frames) > self.max_frames:
            self._frames.pop(0)

    def get_rolling_window(self) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        if not self._frames:
            return None

        first_fiber = self._frames[0][1]
        n_fiber = len(first_fiber)

        valid_frames = []
        valid_times = []
        for sr, fi, ti in self._frames:
            if len(fi) == n_fiber:
                valid_frames.append(sr)
                if valid_times:
                    offset = valid_times[-1][-1] + (valid_times[-1][-1] - valid_times[-1][-2]) if len(valid_times[-1]) > 1 else valid_times[-1][-1] + 1e-3
                    valid_times.append(ti + offset + 1e-3)
                else:
                    valid_times.append(ti)

        if not valid_frames:
            return None

        stacked = np.hstack(valid_frames)
        all_times = np.concatenate(valid_times)

        return stacked, first_fiber, all_times

    def reset(self):
        self._frames.clear()


class HistoricalBatchProcessor:
    """历史 HDF5 切片文件批量重采样处理器 — Dask 并发 + 句柄刚性回收。

    针对"50 公里管线 × 数千历史切片"的长稳分析场景：
      - 每个 dask.delayed 任务内部独立 with 包裹读取 → 句柄随任务消亡
      - Worker 进程内零全局句柄缓存 → 长稳不泄漏
      - 读取 → 一阶差分 → 重采样 全链路在 delayed 内完成 → 减少数据搬运

    **关键设计原则**：
      1. 所有文件 I/O 严格在 with 块内
      2. h5py.File 对象绝不逃出 delayed 闭包
      3. 每个 worker 任务完成后 gc.collect() 兜底
      4. 提供句柄监控 API，便于长稳巡检
    """

    def __init__(self,
                 config: ResampleConfig = None,
                 dataset_path: str = "/phase",
                 temporal_sampling_hz: float = 4000.0,
                 spatial_sampling_m: float = 1.0,
                 fiber_axis: int = 0,
                 time_axis: int = 1):
        self.config = config or ResampleConfig()
        self.dataset_path = dataset_path
        self.dt = 1.0 / temporal_sampling_hz
        self.spatial_sampling_m = spatial_sampling_m
        self.fiber_axis = fiber_axis
        self.time_axis = time_axis

        self._resampler = DaskResampler(self.config)
        self._total_files_processed = 0

    # ── 核心：单文件处理原语（dask.delayed 安全） ───────

    def _process_single_file(self, filepath: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """处理单个 HDF5 文件：读取 → 一阶差分 → 重采样。

        **此函数是 dask.delayed 的闭包执行体，必须保证：**
          - 所有文件操作在 with 内
          - 不缓存任何全局句柄
          - 返回纯 numpy 数组（不能有 h5py 对象）
        """
        try:
            data = read_hdf5_slice_safe(filepath, self.dataset_path)

            if self.fiber_axis != 0 or self.time_axis != 1:
                data = np.moveaxis(np.asarray(data),
                                   [self.fiber_axis, self.time_axis],
                                   [0, 1])

            strain_rate = np.diff(data, axis=1, prepend=data[:, :1]) / self.dt
            del data

            n_fiber, n_time = strain_rate.shape
            fiber_idx = np.arange(n_fiber) * self.spatial_sampling_m
            time_idx = np.arange(n_time) * self.dt

            resampled, f_idx, t_idx = self._resampler.resample_numpy(strain_rate)
            f_coords = fiber_idx[f_idx]
            t_coords = time_idx[t_idx]

            return resampled, f_coords, t_coords

        finally:
            import gc
            gc.collect()

    # ── 批量处理接口 ──────────────────────────────────────

    def process_batch(self, filepaths: List[str],
                      use_dask: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """批量处理多个 HDF5 文件，拼接为连续时空瀑布图。

        Args:
            filepaths: HDF5 文件路径列表（按时间顺序）
            use_dask: 是否使用 dask.delayed 并发

        Returns:
            (stacked_z, fiber_coords, time_coords) — 拼接后的瀑布图矩阵
        """
        if not filepaths:
            raise ValueError("Empty file list")

        if use_dask:
            import dask
            results = [
                dask.delayed(self._process_single_file)(fp)
                for fp in filepaths
            ]
            computed = dask.compute(*results)
        else:
            computed = [self._process_single_file(fp) for fp in filepaths]

        self._total_files_processed += len(filepaths)

        fiber_coords = computed[0][1]
        all_z = []
        all_t_coords = []
        t_offset = 0.0

        for z_arr, f_coord, t_coord in computed:
            if z_arr.shape[0] != len(fiber_coords):
                logger.warning(f"Fiber dimension mismatch, skipping frame")
                continue
            all_z.append(z_arr)
            all_t_coords.append(t_coord + t_offset)
            if len(t_coord) > 1:
                t_offset = t_coord[-1] + t_offset + (t_coord[1] - t_coord[0])
            else:
                t_offset = t_coord[-1] + t_offset + self.dt * 100

        stacked = np.hstack(all_z)
        times = np.concatenate(all_t_coords)

        return stacked, fiber_coords, times

    def process_batch_for_frontend(self, filepaths: List[str],
                                    use_dask: bool = True) -> dict:
        """批量处理并返回前端可直接消费的 JSON 结构。"""
        stacked, f_coords, t_coords = self.process_batch(filepaths, use_dask=use_dask)

        abs_max = float(np.max(np.abs(stacked))) if stacked.size > 0 else 1.0
        if abs_max == 0:
            abs_max = 1.0
        normalized = (stacked / abs_max).astype(np.float32)

        return {
            "z": normalized.tolist(),
            "x": t_coords.tolist(),
            "y": f_coords.tolist(),
            "vmin": -1.0,
            "vmax": 1.0,
            "abs_max": abs_max,
            "shape": list(stacked.shape),
            "file_count": len(filepaths),
            "files_processed": self._total_files_processed,
            "time_span_s": float(t_coords[-1] - t_coords[0]) if len(t_coords) > 1 else 0,
            "pipeline_length_m": float(f_coords[-1]) if len(f_coords) > 1 else 0,
            "timestamp": __import__("time").time(),
        }

    def process_directory(self, directory: str,
                          pattern: str = "*.h5",
                          use_dask: bool = True,
                          max_files: Optional[int] = None) -> dict:
        """扫描目录下所有 HDF5 文件，批量处理。

        文件按文件名排序，模拟时间顺序。
        """
        import glob
        import os

        pattern_path = os.path.join(directory, pattern)
        filepaths = sorted(glob.glob(pattern_path))

        if max_files is not None and len(filepaths) > max_files:
            step = len(filepaths) // max_files
            filepaths = filepaths[::step][:max_files]

        logger.info(f"Found {len(filepaths)} HDF5 files in {directory}")
        return self.process_batch_for_frontend(filepaths, use_dask=use_dask)

    # ── 资源监控 ─────────────────────────────────────────

    @property
    def total_files_processed(self) -> int:
        return self._total_files_processed

    @staticmethod
    def get_open_fd_count() -> int:
        """返回当前进程打开的文件描述符数量（用于长稳巡检）。"""
        try:
            import psutil, os
            proc = psutil.Process(os.getpid())
            return proc.num_fds() if hasattr(proc, "num_fds") else len(proc.open_files())
        except Exception:
            return -1

    def reset_stats(self):
        self._total_files_processed = 0
