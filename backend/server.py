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
from dask_resampler import DaskResampler, ResampleConfig, RollingWindowCollector
from simulator import DASSimulator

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

    async def _process_and_push(self, phase: np.ndarray,
                                 fiber_idx: np.ndarray,
                                 time_idx: np.ndarray):
        """处理一帧相位数据并通过WebSocket推送给前端。"""
        t0 = time.perf_counter()

        strain_rate = self.strain_calc.compute_continuous(phase)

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
