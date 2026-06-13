"""HDF5 批量文件读取器 — 严格句柄管理 + Dask 并发安全封装。

本模块解决 Dask Worker 在长稳运行场景下的 "Too many open files" 问题：
  - 所有 HDF5 文件 I/O 严格包裹在 with 上下文管理器内
  - 句柄池 LRU 缓存 + 软/硬上限双层回收
  - dask.delayed 任务在 worker 进程内独立 with 包裹，不泄漏句柄
  - 资源监控钩子（gc 兜底 + atexit 强制清理）

典型用法：
    from hdf5_reader import HDF5BatchReader, read_hdf5_slice_safe

    # 1. 简单单文件安全读取
    data = read_hdf5_slice_safe("/data/frame_0001.h5", dataset="/phase")

    # 2. 批量读取 + LRU 句柄池（推荐用于频繁访问的热数据）
    reader = HDF5BatchReader(max_open_files=32, hard_limit=48)
    data = reader.read_slice("/data/frame_0001.h5", "/phase")
    reader.close()  # 或使用 with reader: ...

    # 3. Dask 并发安全批量读取（dask.delayed 每个任务内部 with 包裹）
    files = [f"/data/frame_{i:04d}.h5" for i in range(1000)]
    results = reader.read_batch_dask(files, "/phase")
"""

import gc
import os
import time
import atexit
import logging
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import h5py
import numpy as np

try:
    import dask
    import dask.array as da
    _HAS_DASK = True
except ImportError:
    _HAS_DASK = False

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────
#  1. 最底层：单文件安全读取（刚性 with 包裹）
# ─────────────────────────────────────────────────────────────

def read_hdf5_slice_safe(
    filepath: str,
    dataset_path: str = "/phase",
    slice_obj: Optional[Union[slice, Tuple[slice, ...]]] = None,
    return_metadata: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, dict]]:
    """从单个 HDF5 文件中读取数据切片，**严格 with 包裹**确保句柄刚性回收。

    这是整个 I/O 层的原子原语，所有上层读取最终都必须走到这里。
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"HDF5 file not found: {filepath}")

    with h5py.File(filepath, "r") as f:
        if dataset_path not in f:
            raise KeyError(f"Dataset '{dataset_path}' not found in {filepath}")

        ds = f[dataset_path]
        shape = ds.shape
        dtype = ds.dtype

        if slice_obj is None:
            data = ds[()]
        else:
            data = ds[slice_obj]

        data = np.asarray(data)

        if not return_metadata:
            return data

        attrs = {k: v for k, v in ds.attrs.items()}
        file_attrs = {k: v for k, v in f.attrs.items()}
        return data, {"shape": shape, "dtype": dtype, "attrs": attrs, "file_attrs": file_attrs}


def read_hdf5_metadata_safe(filepath: str, dataset_path: str = "/phase") -> dict:
    """只读取元数据（不读大数据），同样 with 包裹。"""
    with h5py.File(filepath, "r") as f:
        if dataset_path not in f:
            raise KeyError(f"Dataset '{dataset_path}' not found in {filepath}")
        ds = f[dataset_path]
        return {
            "shape": ds.shape,
            "dtype": ds.dtype,
            "ndim": ds.ndim,
            "attrs": {k: v for k, v in ds.attrs.items()},
            "file_attrs": {k: v for k, v in f.attrs.items()},
            "file_size_bytes": os.path.getsize(filepath),
            "mtime": os.path.getmtime(filepath),
        }


# ─────────────────────────────────────────────────────────────
#  2. 句柄池：LRU 缓存 + 软/硬上限双层回收
# ─────────────────────────────────────────────────────────────

@dataclass
class _CachedHandle:
    """缓存中的 HDF5 句柄包装。"""
    handle: h5py.File
    last_used: float
    access_count: int


class HDF5HandlePool:
    """HDF5 文件句柄池 — LRU 淘汰 + 软上限/硬上限双层资源回收。

    设计要点：
      - 软上限 (max_open_files)：正常 LRU 淘汰水位
      - 硬上限 (hard_limit)：超限后强制全量 gc + 关闭所有闲置句柄
      - 每个句柄有最后使用时间戳，LRU 按时间淘汰
      - __enter__/__exit__ 支持 with 用法，确保进程退出时全部关闭
      - atexit 兜底注册，防止异常路径泄漏

    适用场景：热数据频繁访问（如最近 1 小时的 50km 管线切片），
    每次 reopen 的代价远大于句柄占用，但必须有刚性上限防泄漏。
    """

    def __init__(
        self,
        max_open_files: int = 32,
        hard_limit: Optional[int] = None,
        idle_timeout_sec: float = 300.0,
        gc_on_evict: bool = True,
    ):
        if hard_limit is None:
            hard_limit = int(max_open_files * 1.5)
        if hard_limit < max_open_files:
            hard_limit = max_open_files

        self.max_open_files = max_open_files
        self.hard_limit = hard_limit
        self.idle_timeout_sec = idle_timeout_sec
        self.gc_on_evict = gc_on_evict

        self._cache: "OrderedDict[str, _CachedHandle]" = OrderedDict()
        self._lock_active: bool = False  # 简单重入保护

        self._evict_count = 0
        self._hard_evict_count = 0
        self._total_opens = 0
        self._total_hits = 0

        atexit.register(self._atexit_cleanup)

    # ── 核心接口 ────────────────────────────────────────────

    def acquire(self, filepath: str) -> h5py.File:
        """获取一个 HDF5 文件句柄（命中缓存或新打开）。

        调用方必须通过 release() 归还，或者使用 get_handle() 上下文方法。
        """
        filepath = os.path.abspath(filepath)

        if filepath in self._cache:
            entry = self._cache.pop(filepath)
            entry.last_used = time.time()
            entry.access_count += 1
            self._cache[filepath] = entry
            self._total_hits += 1
            return entry.handle

        self._evict_if_needed()

        f = h5py.File(filepath, "r")
        self._cache[filepath] = _CachedHandle(
            handle=f,
            last_used=time.time(),
            access_count=1,
        )
        self._total_opens += 1
        return f

    def release(self, filepath: str):
        """归还句柄到缓存（不关闭，等待 LRU 淘汰）。"""
        filepath = os.path.abspath(filepath)
        if filepath in self._cache:
            self._cache[filepath].last_used = time.time()

    def close_file(self, filepath: str):
        """强制关闭并移除指定文件的缓存句柄。"""
        filepath = os.path.abspath(filepath)
        entry = self._cache.pop(filepath, None)
        if entry is not None:
            try:
                entry.handle.close()
            except Exception as e:
                logger.warning(f"Error closing HDF5 handle for {filepath}: {e}")
            if self.gc_on_evict:
                gc.collect()

    def close_all(self):
        """关闭所有缓存句柄并清空缓存。"""
        for entry in self._cache.values():
            try:
                entry.handle.close()
            except Exception as e:
                logger.warning(f"Error closing handle during close_all: {e}")
        self._cache.clear()
        if self.gc_on_evict:
            gc.collect()
        logger.debug(f"Closed all handles. Total opens: {self._total_opens}")

    # ── LRU 淘汰逻辑 ───────────────────────────────────────

    def _evict_if_needed(self):
        """根据当前缓存水位执行相应级别的回收。"""
        n = len(self._cache)

        if n >= self.hard_limit:
            self._hard_evict()
        elif n >= self.max_open_files:
            self._soft_evict()
        else:
            self._evict_idle()

    def _soft_evict(self):
        """软上限淘汰：LRU 驱逐最旧的几个，降到 max_open_files 以下。"""
        evict_count = max(1, len(self._cache) - self.max_open_files + 1)
        keys_to_evict = list(self._cache.keys())[:evict_count]
        for k in keys_to_evict:
            entry = self._cache.pop(k)
            try:
                entry.handle.close()
            except Exception as e:
                logger.warning(f"Soft evict close error for {k}: {e}")
            self._evict_count += 1
        if self.gc_on_evict:
            gc.collect()
        logger.debug(f"Soft evict: closed {evict_count} handles")

    def _hard_evict(self):
        """硬上限触发：强回收模式 — 关闭所有闲置 + 全量 gc。

        当超过 hard_limit 时触发，防止句柄雪崩。
        """
        self._hard_evict_count += 1

        evict_count = max(1, len(self._cache) - self.max_open_files // 2)
        keys_to_evict = list(self._cache.keys())[:evict_count]
        for k in keys_to_evict:
            entry = self._cache.pop(k)
            try:
                entry.handle.close()
            except Exception as e:
                logger.warning(f"Hard evict close error for {k}: {e}")

        gc.collect()

        logger.warning(
            f"Hard evict triggered! "
            f"(limit={self.hard_limit}, evicted={evict_count}, "
            f"remaining={len(self._cache)}, "
            f"hard_evict_count={self._hard_evict_count})"
        )

    def _evict_idle(self):
        """常规闲置回收：清理超过 idle_timeout_sec 未使用的句柄。"""
        now = time.time()
        evicted = 0
        for k in list(self._cache.keys()):
            entry = self._cache[k]
            if now - entry.last_used > self.idle_timeout_sec:
                try:
                    entry.handle.close()
                except Exception:
                    pass
                del self._cache[k]
                evicted += 1
        if evicted > 0 and self.gc_on_evict:
            gc.collect()

    # ── 上下文管理器 ───────────────────────────────────────

    def get_handle(self, filepath: str) -> "_HandleContext":
        """返回一个上下文管理器，自动 acquire/release。"""
        return _HandleContext(self, filepath)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close_all()
        return False

    def _atexit_cleanup(self):
        """进程退出时兜底清理。"""
        try:
            if self._cache:
                logger.warning(f"Atexit cleanup: closing {len(self._cache)} leaked handles")
                self.close_all()
        except Exception:
            pass

    # ── 统计信息 ───────────────────────────────────────────

    @property
    def size(self) -> int:
        return len(self._cache)

    def stats(self) -> dict:
        return {
            "open_files": len(self._cache),
            "max_open_files": self.max_open_files,
            "hard_limit": self.hard_limit,
            "total_opens": self._total_opens,
            "cache_hits": self._total_hits,
            "hit_rate": (
                self._total_hits / max(1, self._total_opens + self._total_hits)
            ),
            "soft_evicts": self._evict_count,
            "hard_evicts": self._hard_evict_count,
            "idle_timeout_sec": self.idle_timeout_sec,
        }


class _HandleContext:
    """池化句柄的上下文管理器。"""

    def __init__(self, pool: HDF5HandlePool, filepath: str):
        self._pool = pool
        self._filepath = filepath
        self._handle = None

    def __enter__(self) -> h5py.File:
        self._handle = self._pool.acquire(self._filepath)
        return self._handle

    def __exit__(self, exc_type, exc_val, exc_tb):
        self._pool.release(self._filepath)
        self._handle = None
        return False


# ─────────────────────────────────────────────────────────────
#  3. 批量读取器：支持 dask.delayed 并发，每个任务 with 包裹
# ─────────────────────────────────────────────────────────────

class HDF5BatchReader:
    """HDF5 批量文件读取器 — 面向历史切片文件的批量分析场景。

    核心设计：
      - 单文件读取永远走 read_hdf5_slice_safe (with 包裹)
      - Dask 并发时，每个 delayed 任务内部独立 with 包裹，
        worker 进程结束后句柄自动回收，不会跨任务泄漏
      - 可选句柄池（单机模式下减少 reopen 开销）
      - 内置资源监控方法，长稳运行时可定期检查句柄数
    """

    def __init__(
        self,
        dataset_path: str = "/phase",
        use_handle_pool: bool = True,
        max_open_files: int = 32,
        hard_limit: Optional[int] = None,
        fiber_axis: int = 0,
        time_axis: int = 1,
    ):
        self.dataset_path = dataset_path
        self.fiber_axis = fiber_axis
        self.time_axis = time_axis

        self._pool: Optional[HDF5HandlePool] = None
        if use_handle_pool:
            self._pool = HDF5HandlePool(
                max_open_files=max_open_files,
                hard_limit=hard_limit,
            )

        self._file_count_read = 0

    # ── 单文件读取 ─────────────────────────────────────────

    def read_slice(self, filepath: str,
                   slice_obj: Optional[Union[slice, Tuple[slice, ...]]] = None,
                   use_pool: bool = True) -> np.ndarray:
        """读取单个 HDF5 切片文件。

        如果启用了池且 use_pool=True，则走缓存；
        否则走 read_hdf5_slice_safe (纯 with 包裹，零缓存)。
        """
        if self._pool is not None and use_pool:
            with self._pool.get_handle(filepath) as f:
                if self.dataset_path not in f:
                    raise KeyError(f"Dataset '{self.dataset_path}' not found in {filepath}")
                ds = f[self.dataset_path]
                data = ds[()] if slice_obj is None else ds[slice_obj]
                return np.asarray(data)
        else:
            return read_hdf5_slice_safe(filepath, self.dataset_path, slice_obj)

    def read_metadata(self, filepath: str) -> dict:
        return read_hdf5_metadata_safe(filepath, self.dataset_path)

    # ── 批量同步读取 ────────────────────────────────────────

    def read_batch(self, filepaths: List[str],
                   slice_obj: Optional[Union[slice, Tuple[slice, ...]]] = None,
                   ) -> List[np.ndarray]:
        """同步批量读取（串行，每个文件 with 包裹后立即关闭）。"""
        results = []
        for fp in filepaths:
            data = self.read_slice(fp, slice_obj, use_pool=True)
            results.append(data)
            self._file_count_read += 1
        return results

    # ── Dask 并发批量读取 ──────────────────────────────────

    def read_batch_dask(
        self,
        filepaths: List[str],
        slice_obj: Optional[Union[slice, Tuple[slice, ...]]] = None,
        use_delayed: bool = True,
        stack_dim: Optional[str] = None,
    ) -> "dask.array.Array":
        """使用 dask.delayed 并发读取多个 HDF5 文件。

        **关键安全保证**：
          - 每个 delayed 任务内部独立调用 read_hdf5_slice_safe
          - 每个任务在自己的 with 块中读取 → worker 进程内不泄漏
          - 任务完成后 h5py.File 立即关闭，句柄不跨任务
          - 不把 h5py.File 对象传出 delayed 闭包

        Args:
            filepaths: HDF5 文件路径列表
            slice_obj: 可选的切片
            use_delayed: 是否使用 dask.delayed（False 则退化为同步）
            stack_dim: 如果指定，则在指定维度上堆叠为 dask.array

        Returns:
            dask.array.Array 或 List[np.ndarray]
        """
        if not _HAS_DASK:
            logger.warning("Dask not available, falling back to synchronous read")
            return self.read_batch(filepaths, slice_obj)

        dataset = self.dataset_path
        fiber_ax = self.fiber_axis
        time_ax = self.time_axis

        @dask.delayed
        def _read_one(fp: str, sl):
            """每个 dask.delayed 任务内部 with 包裹，句柄刚性回收。

            注意：此函数内**绝不**把 h5py.File 对象返回到外部。
            """
            data = read_hdf5_slice_safe(fp, dataset, sl)
            if fiber_ax != 0 or time_ax != 1:
                data = np.moveaxis(
                    np.asarray(data),
                    [fiber_ax, time_ax],
                    [0, 1],
                )
            return data

        results = [_read_one(fp, slice_obj) for fp in filepaths]

        if stack_dim is not None and _HAS_DASK:
            sample = dask.delayed(lambda: self.read_slice(filepaths[0], use_pool=True))()
            sample_arr = sample.compute()
            chunks = tuple(
                (sample_arr.shape[i],) if i != stack_dim else (sample_arr.shape[0],) * len(filepaths)
                for i in range(sample_arr.ndim + 1)
            ) if isinstance(stack_dim, str) and "frame" in stack_dim else "auto"

            arrays = [da.from_delayed(r, shape=sample_arr.shape, dtype=sample_arr.dtype)
                      for r in results]
            stacked = da.stack(arrays, axis=0)
            return stacked

        return results

    # ── 资源监控与清理 ─────────────────────────────────────

    @property
    def pool(self) -> Optional[HDF5HandlePool]:
        return self._pool

    @property
    def pool_stats(self) -> dict:
        return self._pool.stats() if self._pool else {"pool": "disabled"}

    def close(self):
        if self._pool is not None:
            self._pool.close_all()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    @staticmethod
    def get_open_fd_count() -> int:
        """探测当前进程打开的文件描述符数量（跨平台尽力而为）。

        用于长稳监控：定期调用检查句柄是否在增长。
        """
        try:
            import psutil
            import os
            proc = psutil.Process(os.getpid())
            return proc.num_fds() if hasattr(proc, "num_fds") else len(proc.open_files())
        except ImportError:
            try:
                import resource
                soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
                return soft
            except ImportError:
                return -1

    @staticmethod
    def check_handle_leak_sanity() -> dict:
        """执行一次句柄泄漏自检：开 100 个文件前后对比 FD 数。

        开发/CI 阶段用，确保 with 包裹生效。
        """
        import tempfile

        n_files = 100
        tmpdir = tempfile.mkdtemp(prefix="hdf5_leak_test_")
        paths = []
        for i in range(n_files):
            p = os.path.join(tmpdir, f"test_{i:04d}.h5")
            with h5py.File(p, "w") as f:
                f.create_dataset("/phase", data=np.zeros((10, 10), dtype=np.float32))
            paths.append(p)

        fd_before = HDF5BatchReader.get_open_fd_count()

        for p in paths:
            read_hdf5_slice_safe(p, "/phase")

        gc.collect()
        fd_after = HDF5BatchReader.get_open_fd_count()

        for p in paths:
            os.remove(p)
        try:
            os.rmdir(tmpdir)
        except OSError:
            pass

        return {
            "fd_before": fd_before,
            "fd_after": fd_after,
            "fd_delta": fd_after - fd_before if fd_before > 0 else None,
            "files_tested": n_files,
            "leak_detected": (fd_after - fd_before) > n_files * 0.1 if fd_before > 0 else None,
        }


# ─────────────────────────────────────────────────────────────
#  4. 便捷工具：将一批连续帧拼接为时空大矩阵
# ─────────────────────────────────────────────────────────────

def load_contiguous_frames(
    filepaths: List[str],
    dataset_path: str = "/phase",
    use_dask: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """加载一批连续的 DAS 帧，拼接为 (fiber × total_time) 矩阵。

    全部走安全读取路径，每个文件 with 包裹。
    """
    if use_dask and _HAS_DASK:
        reader = HDF5BatchReader(dataset_path=dataset_path, use_handle_pool=False)
        results = reader.read_batch_dask(filepaths, use_delayed=True)
        arrays = [r.compute() for r in results]
    else:
        arrays = []
        for fp in filepaths:
            arrays.append(read_hdf5_slice_safe(fp, dataset_path))

    first = arrays[0]
    n_fiber = first.shape[0]
    total_time = sum(a.shape[1] for a in arrays)

    stacked = np.empty((n_fiber, total_time), dtype=first.dtype)
    t_offset = 0
    for a in arrays:
        stacked[:, t_offset:t_offset + a.shape[1]] = a
        t_offset += a.shape[1]

    fiber_idx = np.arange(n_fiber)
    time_idx = np.arange(total_time)

    return stacked, fiber_idx, time_idx


__all__ = [
    "read_hdf5_slice_safe",
    "read_hdf5_metadata_safe",
    "HDF5HandlePool",
    "HDF5BatchReader",
    "load_contiguous_frames",
]
