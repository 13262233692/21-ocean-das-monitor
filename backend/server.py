import asyncio
import json
import logging
import time
from typing import Optional, Set
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np

from hdf5_parser import (
    HDF5StreamParser,
    StrainRateCalculator,
    frame_to_xarray,
)
from dask_resampler import (
    DaskResampler,
    ResampleConfig,
    RollingWindowCollector,
    HistoricalBatchProcessor,
)
from hdf5_reader import HDF5BatchReader, HDF5HandlePool, read_hdf5_slice_safe
from simulator import DASSimulator
from fk_filter import FKFanFilter, FKFilterConfig

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("das-server")


class ConnectionManager:
    """WebSocket连接管理器，支持多客户端同时订阅数据流。"""

    def __init__(self):
        self.active_connections: Set[WebSocket] = set()
        self._lock = asyncio.Lock()

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        async with self._lock:
            self.active_connections.add(websocket)
        logger.info(f"Client connected. Total: {len(self.active_connections)}")

    async def disconnect(self, websocket: WebSocket):
        async with self._lock:
            self.active_connections.discard(websocket)
        logger.info(f"Client disconnected. Total: {len(self.active_connections)}")

    async def broadcast(self, message: dict):
        if not self.active_connections:
            return
        payload = json.dumps(message, ensure_ascii=False)
        dead = set()
        async with self._lock:
            for ws in list(self.active_connections):
                try:
                    await ws.send_text(payload)
                except Exception as e:
                    logger.warning(f"Failed to send to client: {e}")
                    dead.add(ws)
            for ws in dead:
                self.active_connections.discard(ws)

    @property
    def client_count(self) -> int:
        return len(self.active_connections)


class StreamController:
    """数据流控制器，管理模拟/真实数据源的生成和推送节奏。"""

    def __init__(self, manager: ConnectionManager):
        self.manager = manager
        self.running: bool = False
        self.task: Optional[asyncio.Task] = None
        self.mode: str = "simulator"

        self.parser = HDF5StreamParser(
            spatial_sampling_m=1.0,
            temporal_sampling_hz=4000.0,
        )
        self.strain_calc = StrainRateCalculator(temporal_sampling_hz=4000.0)
        self.resampler = DaskResampler(ResampleConfig(
            target_time_points=200,
            target_fiber_points=512,
            fiber_chunk_size=512,
            time_chunk_size=128,
            aggregation="abs_max",
            percentile_clip=99.0,
        ))
        self.rolling_window = RollingWindowCollector(
            max_frames=20,
            target_total_time_points=512,
        )
        self.simulator = DASSimulator(
            n_fiber_points=10000,
            n_time_points_per_frame=512,
            spatial_sampling_m=1.0,
            temporal_sampling_hz=4000.0,
            noise_level=0.3,
            seed=42,
        )

        self.frame_interval: float = 0.15
        self.auto_event_interval: float = 15.0
        self._last_event_time: float = 0.0
        self._event_counter: int = 0
        self._frame_counter: int = 0
        self._fps_smoothing: float = 0.0

        self._history_proc = HistoricalBatchProcessor(
            config=ResampleConfig(
                target_time_points=300,
                target_fiber_points=512,
                aggregation="abs_max",
                percentile_clip=99.0,
            ),
            dataset_path="/phase",
            temporal_sampling_hz=4000.0,
            spatial_sampling_m=1.0,
        )

        self._hdf5_reader = HDF5BatchReader(
            dataset_path="/phase",
            use_handle_pool=True,
            max_open_files=32,
            hard_limit=48,
        )

        self._fk_filter = FKFanFilter(FKFilterConfig(
            enabled=True,
            velocity_threshold=300.0,
            fan_angle_smooth=0.12,
            low_floor_hz=1.0,
            adaptive_threshold=False,
            window_taper=0.05,
        ))
        self._fk_diagnostics: dict = {"enabled": True}
        self._fk_processing_time_ms: float = 0.0

    async def _process_and_push(self, phase: np.ndarray,
                                 fiber_idx: np.ndarray,
                                 time_idx: np.ndarray):
        """处理一帧相位数据并通过WebSocket推送给前端。"""
        t0 = time.perf_counter()

        strain_rate = self.strain_calc.compute_continuous(phase)

        # ---- f-k 扇形滤波：剔除海浪/船舶低速表面波 ----
        t_fk0 = time.perf_counter()
        filtered = self._fk_filter.filter_only(
            strain_rate,
            spatial_sampling_m=1.0,
            temporal_sampling_hz=4000.0,
        )
        self._fk_processing_time_ms = (time.perf_counter() - t_fk0) * 1000.0
        self._fk_diagnostics = self._fk_filter.get_diagnostics()
        strain_rate = filtered

        self.rolling_window.append(strain_rate, fiber_idx, time_idx)
        window_data = self.rolling_window.get_rolling_window()

        if window_data is not None:
            stacked_sr, f_idx, t_idx = window_data
            payload = self.resampler.resample_for_frontend(stacked_sr, f_idx, t_idx)
        else:
            payload = self.resampler.resample_for_frontend(strain_rate, fiber_idx, time_idx)

        self._frame_counter += 1
        proc_time = time.perf_counter() - t0
        self._fps_smoothing = 0.9 * self._fps_smoothing + 0.1 / max(proc_time, 1e-6)

        payload.update({
            "frame_index": self._frame_counter,
            "processing_time_ms": round(proc_time * 1000, 2),
            "fps": round(self._fps_smoothing, 2),
            "mode": self.mode,
            "event_count": self._event_counter,
            "pipeline_length_m": float(fiber_idx[-1]) if len(fiber_idx) > 0 else 0,
            "time_window_s": float(time_idx[-1] - time_idx[0]) if len(time_idx) > 1 else 0,
            "strain_abs_max": payload.get("abs_max", 0),
            "fk_filter": {
                **self._fk_diagnostics,
                "processing_time_ms": round(self._fk_processing_time_ms, 2),
            },
        })

        await self.manager.broadcast(payload)

    def _maybe_inject_event(self):
        """周期性地自动注入模拟事件。"""
        now = time.time()
        if now - self._last_event_time < self.auto_event_interval:
            return

        self._last_event_time = now
        self._event_counter += 1

        event_types = ["mechanical_knock", "gas_leak", "liquid_leak"]
        weights = [0.4, 0.3, 0.3]
        chosen = np.random.choice(event_types, p=weights)
        pos = np.random.uniform(500.0, max(self.simulator.pipeline_length_m - 500.0, 1000.0))

        ev = self.simulator.schedule_event(chosen, fiber_position_m=pos, start_delay_s=0.5)

        logger.info(f"Auto-injected event #{self._event_counter}: "
                     f"{ev.event_type} @ {pos:.0f}m")

    async def _simulator_loop(self):
        """模拟器主循环。"""
        logger.info("Starting simulator stream loop...")
        while self.running:
            try:
                self._maybe_inject_event()

                phase, fiber_idx, time_idx = self.simulator.generate_frame()
                await self._process_and_push(phase, fiber_idx, time_idx)

                elapsed = time.perf_counter() % self.frame_interval
                await asyncio.sleep(max(0, self.frame_interval - elapsed))

            except asyncio.CancelledError:
                logger.info("Simulator loop cancelled")
                break
            except Exception as e:
                logger.error(f"Error in simulator loop: {e}", exc_info=True)
                await asyncio.sleep(0.5)

    def start(self, mode: str = "simulator"):
        if self.running:
            logger.warning("Stream already running")
            return
        self.mode = mode
        self.running = True
        self.strain_calc.reset()
        self.rolling_window.reset()
        self.simulator.reset()
        self._frame_counter = 0
        self._event_counter = 0
        self._last_event_time = time.time()

        self.task = asyncio.create_task(self._simulator_loop())
        logger.info(f"Stream started in mode: {mode}")

    def stop(self):
        if not self.running:
            return
        self.running = False
        if self.task is not None:
            self.task.cancel()
            self.task = None
        logger.info("Stream stopped")

    def reset(self):
        self.stop()
        self.strain_calc.reset()
        self.rolling_window.reset()
        self.simulator.reset()
        self._frame_counter = 0
        self._event_counter = 0


manager = ConnectionManager()
controller = StreamController(manager)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Server starting up...")
    controller.start(mode="simulator")
    logger.info("Auto-started simulator stream.")
    yield
    controller.stop()
    logger.info("Server shutdown complete.")


app = FastAPI(
    title="DAS Real-time Monitor API",
    description="分布式光纤声学传感实时振动瀑布图分析大屏后端",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ControlRequest(BaseModel):
    action: str
    mode: Optional[str] = "simulator"
    frame_interval: Optional[float] = None
    auto_event_interval: Optional[float] = None
    event_type: Optional[str] = None
    fiber_position_m: Optional[float] = None


@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "running": controller.running,
        "mode": controller.mode,
        "clients": manager.client_count,
        "frames_processed": controller._frame_counter,
        "events_injected": controller._event_counter,
    }


@app.get("/api/status")
async def status():
    return {
        "running": controller.running,
        "mode": controller.mode,
        "clients": manager.client_count,
        "frame_interval": controller.frame_interval,
        "auto_event_interval": controller.auto_event_interval,
        "frames_processed": controller._frame_counter,
        "events_injected": controller._event_counter,
        "fps": round(controller._fps_smoothing, 2),
    }


@app.post("/api/control")
async def control(req: ControlRequest):
    if req.action == "start":
        controller.start(mode=req.mode or "simulator")
        return {"status": "started", "mode": controller.mode}

    elif req.action == "stop":
        controller.stop()
        return {"status": "stopped"}

    elif req.action == "reset":
        controller.reset()
        return {"status": "reset"}

    elif req.action == "configure":
        if req.frame_interval is not None:
            controller.frame_interval = max(0.02, req.frame_interval)
        if req.auto_event_interval is not None:
            controller.auto_event_interval = max(1.0, req.auto_event_interval)
        return {
            "status": "configured",
            "frame_interval": controller.frame_interval,
            "auto_event_interval": controller.auto_event_interval,
        }

    elif req.action == "inject_event":
        if not controller.running:
            raise HTTPException(400, "Stream not running, start first")
        ev = controller.simulator.schedule_event(
            req.event_type or "mechanical_knock",
            fiber_position_m=req.fiber_position_m,
            start_delay_s=0.2,
        )
        controller._event_counter += 1
        return {
            "status": "event_scheduled",
            "event_type": ev.event_type,
            "fiber_position_m": ev.fiber_position_m,
        }

    else:
        raise HTTPException(400, f"Unknown action: {req.action}")


@app.post("/api/upload-hdf5")
async def upload_hdf5(file: UploadFile = File(...)):
    """上传并解析单个HDF5文件用于离线分析。"""
    try:
        raw = await file.read()
        frame = controller.parser.parse_bytes(raw)
        frame = controller.strain_calc.compute(frame)
        if frame.strain_rate is None:
            raise RuntimeError("Strain rate computation failed")

        payload = controller.resampler.resample_for_frontend(
            frame.strain_rate, frame.fiber_index, frame.time_index,
        )
        payload.update({
            "frame_index": 0,
            "mode": "offline",
            "pipeline_length_m": float(frame.fiber_index[-1]),
            "time_window_s": float(frame.time_index[-1] - frame.time_index[0]),
        })
        return payload
    except Exception as e:
        logger.error(f"HDF5 upload failed: {e}", exc_info=True)
        raise HTTPException(500, f"Failed to parse HDF5: {str(e)}")


@app.websocket("/ws/stream")
async def websocket_stream(websocket: WebSocket):
    await manager.connect(websocket)
    try:
        await websocket.send_json({
            "type": "welcome",
            "running": controller.running,
            "mode": controller.mode,
        })
        while True:
            _ = await websocket.receive_text()
    except WebSocketDisconnect:
        await manager.disconnect(websocket)
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
        await manager.disconnect(websocket)


# ─────────────────────────────────────────────────────────────────
#  历史数据回放 & 句柄监控 API
# ─────────────────────────────────────────────────────────────────

import os
import tempfile
import glob

_history_dir = os.path.join(tempfile.gettempdir(), "das_history_slices")
os.makedirs(_history_dir, exist_ok=True)


class HistoryRequest(BaseModel):
    n_files: int = 100
    n_fiber: int = 50000
    n_time_per_file: int = 256
    inject_events: bool = True
    use_dask: bool = True


@app.post("/api/history/generate")
async def generate_history(req: HistoryRequest):
    """生成一批演示用的历史 HDF5 切片文件。

    模拟 50 公里管线、数百帧历史数据的场景，用于验证批量读取 & 句柄回收。
    """
    try:
        sim = DASSimulator(
            n_fiber_points=req.n_fiber,
            n_time_points_per_frame=req.n_time_per_file,
            spatial_sampling_m=1.0,
            temporal_sampling_hz=4000.0,
            noise_level=0.3,
            seed=12345,
        )

        existing = glob.glob(os.path.join(_history_dir, "frame_*.h5"))
        for p in existing:
            try:
                os.remove(p)
            except OSError:
                pass

        for i in range(req.n_files):
            if req.inject_events and i % 20 == 5:
                pos = np.random.uniform(req.n_fiber * 0.1, req.n_fiber * 0.9)
                etype = np.random.choice(
                    ["mechanical_knock", "gas_leak", "liquid_leak"],
                    p=[0.4, 0.3, 0.3],
                )
                sim.schedule_event(etype, fiber_position_m=pos, start_delay_s=0.0)

            phase, fi, ti = sim.generate_frame()
            filepath = os.path.join(_history_dir, f"frame_{i:05d}.h5")

            with __import__("h5py").File(filepath, "w") as f:
                f.create_dataset("/phase", data=phase.astype(np.float32))
                f.attrs["frame_index"] = i
                f.attrs["fiber_points"] = req.n_fiber
                f.attrs["time_points"] = req.n_time_per_file

        file_count = len(glob.glob(os.path.join(_history_dir, "frame_*.h5")))
        total_size = sum(
            os.path.getsize(os.path.join(_history_dir, f))
            for f in os.listdir(_history_dir)
        )

        return {
            "status": "ok",
            "directory": _history_dir,
            "file_count": file_count,
            "total_size_bytes": total_size,
            "n_fiber": req.n_fiber,
            "n_time_per_file": req.n_time_per_file,
        }

    except Exception as e:
        logger.error(f"Generate history failed: {e}", exc_info=True)
        raise HTTPException(500, str(e))


@app.get("/api/history/list")
async def list_history():
    """列出历史切片目录下的文件。"""
    files = sorted(glob.glob(os.path.join(_history_dir, "frame_*.h5")))
    return {
        "directory": _history_dir,
        "file_count": len(files),
        "sample_files": files[:10],
        "total_size_bytes": sum(os.path.getsize(f) for f in files),
    }


@app.post("/api/history/process")
async def process_history(req: dict):
    """批量处理历史 HDF5 切片文件，返回瀑布图数据。

    核心验证点：
      - 每个 dask.delayed 任务内部 with 包裹读取
      - 任务完成后句柄刚性回收，不泄漏
      - 句柄池 LRU 自动淘汰

    Request body:
        max_files: 最多处理的文件数 (默认: 全部)
        use_dask:  是否使用 dask 并发 (默认: true)
        use_pool:  是否使用句柄池 (默认: false，走 with 刚性回收)
    """
    try:
        files = sorted(glob.glob(os.path.join(_history_dir, "frame_*.h5")))
        if not files:
            raise HTTPException(400, "No history files. Call /api/history/generate first.")

        max_files = req.get("max_files")
        if max_files is not None and max_files < len(files):
            step = len(files) // max_files
            files = files[::step][:max_files]

        use_dask = req.get("use_dask", True)

        controller._history_proc.reset_stats()
        result = controller._history_proc.process_batch_for_frontend(
            files, use_dask=use_dask,
        )

        fd_count = HistoricalBatchProcessor.get_open_fd_count()

        result.update({
            "source": "history_batch",
            "fd_count_after": fd_count,
            "pool_stats": controller._hdf5_reader.pool_stats,
        })
        return result

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Process history failed: {e}", exc_info=True)
        raise HTTPException(500, str(e))


@app.get("/api/resources/handle-pool")
async def handle_pool_status():
    """句柄池状态监控 — 长稳巡检端点。"""
    return {
        "pool": controller._hdf5_reader.pool_stats,
        "open_fd_process": HistoricalBatchProcessor.get_open_fd_count(),
        "files_processed": controller._history_proc.total_files_processed,
    }


@app.post("/api/resources/close-all-handles")
async def close_all_handles():
    """强制关闭所有缓存句柄 + gc 回收。

    当长稳运行中检测到句柄异常增长时，可手动调用强制回收。
    """
    controller._hdf5_reader.close()
    import gc
    gc.collect()

    return {
        "status": "closed",
        "open_fd_after": HistoricalBatchProcessor.get_open_fd_count(),
    }


@app.post("/api/resources/leak-check")
async def leak_check():
    """句柄泄漏自检 — 开发/CI 阶段用。

    打开 100 个文件后对比 FD 数，验证 with 包裹是否生效。
    """
    try:
        result = HDF5BatchReader.check_handle_leak_sanity()
        return {
            "status": "ok",
            "result": result,
        }
    except Exception as e:
        logger.error(f"Leak check failed: {e}", exc_info=True)
        raise HTTPException(500, str(e))


# ===================================================================
#  f-k 扇形滤波 API
# ===================================================================

class FKFilterUpdateRequest(BaseModel):
    """f-k 滤波配置更新请求体。"""
    enabled: Optional[bool] = None
    velocity_threshold: Optional[float] = None
    fan_angle_smooth: Optional[float] = None
    low_floor_hz: Optional[float] = None
    high_cut_hz: Optional[float] = None
    wavenumber_clip: Optional[float] = None
    adaptive_threshold: Optional[bool] = None
    adaptive_percentile: Optional[float] = None
    window_taper: Optional[float] = None


@app.get("/api/fk-filter/status")
async def fk_filter_status():
    """获取 f-k 滤波当前状态 & 最近一次诊断。"""
    return {
        "config": controller._fk_filter.config.__dict__,
        "diagnostics": controller._fk_diagnostics,
        "processing_time_ms": round(controller._fk_processing_time_ms, 2),
    }


@app.post("/api/fk-filter/update")
async def fk_filter_update(req: FKFilterUpdateRequest):
    """动态更新 f-k 滤波配置。

    支持部分更新：只传需要改的字段即可。

    示例:
        POST /api/fk-filter/update
        { "enabled": true, "velocity_threshold": 400.0 }
    """
    updates = req.model_dump(exclude_none=True)
    if not updates:
        return {"status": "unchanged", "config": controller._fk_filter.config.__dict__}

    try:
        controller._fk_filter.update_config(**updates)
        return {
            "status": "updated",
            "applied": updates,
            "current_config": controller._fk_filter.config.__dict__,
        }
    except Exception as e:
        logger.error(f"FK filter update failed: {e}", exc_info=True)
        raise HTTPException(400, str(e))


@app.get("/api/fk-filter/spectrum")
async def fk_filter_spectrum(decimate: int = 4):
    """获取最近一次滤波的 f-k 谱（含掩码），用于前端频谱可视化。

    返回数据会按 decimate 降采样以减少网络传输量。
    """
    result = controller._fk_filter.last_result
    if result is None:
        return {"available": False}

    try:
        d = max(1, int(decimate))
        # 取能量谱的 dB 形式
        energy = np.abs(result.fk_spectrum) ** 2
        energy_db = 10 * np.log10(energy + 1e-20)
        # 归一化到 0-1
        e_max = float(np.max(energy_db))
        e_min = float(np.min(energy_db))
        if e_max - e_min > 1e-9:
            energy_norm = (energy_db - e_min) / (e_max - e_min)
        else:
            energy_norm = np.zeros_like(energy_db)

        # 降采样
        energy_small = energy_norm[::d, ::d]
        mask_small = result.mask[::d, ::d]

        return {
            "available": True,
            "energy_spectrum": energy_small.tolist(),
            "mask": mask_small.tolist(),
            "freq_axis": result.freq_axis[::d].tolist(),
            "wavenumber_axis": result.wavenumber_axis[::d].tolist(),
            "noise_rejected_pct": round(result.noise_energy_ratio * 100, 3),
            "velocity_used_m_s": round(result.velocity_used, 1),
            "decimate_factor": d,
        }
    except Exception as e:
        logger.error(f"FK spectrum fetch failed: {e}", exc_info=True)
        raise HTTPException(500, str(e))
