# 深海油气管线 DAS 实时振动瀑布图监测大屏

> **Ocean DAS Monitor** — 面向深海油气输送管线结构健康监测场景的分布式光纤声学传感（DAS）实时分析大屏系统。

## 技术栈

| 层级 | 技术选型 |
|------|----------|
| **后端语言** | Python 3.12 |
| **数据框架** | Xarray + Dask (并行分块) |
| **数据解析** | h5py (HDF5 二进制流) |
| **网络服务** | FastAPI + WebSocket |
| **前端渲染** | Plotly.js (WebGL Heatmap) |
| **前端构建** | Vite 5 |

## 系统架构

```
┌───────────────────────────────────────────────────────────────────┐
│                         高速解调仪 (HDF5 流)                       │
└───────────────────────────────┬───────────────────────────────────┘
                                │ 二进制连续矩阵流 (N_fiber × N_time)
                                ▼
┌───────────────────────────────────────────────────────────────────┐
│  HDF5StreamParser  ──►  StrainRateCalculator (一阶时间差分)         │
│  (hdf5_parser.py)      (相位 → 瞬时应变率 Strain Rate)              │
└───────────────────────────────┬───────────────────────────────────┘
                                │ Xarray DataArray
                                ▼
┌───────────────────────────────────────────────────────────────────┐
│  DaskResampler + RollingWindowCollector                            │
│  (dask_resampler.py)  Dask 并行分块重采样 → 滚动时间窗拼接          │
└───────────────────────────────┬───────────────────────────────────┘
                                │ JSON (z, x, y, vmin, vmax, stats)
                                ▼
┌───────────────────────────────────────────────────────────────────┐
│  FastAPI WebSocket (/ws/stream)  ←──  ConnectionManager 广播        │
│  (server.py)                                                       │
└───────────────────────────────┬───────────────────────────────────┘
                                │ WebSocket
                                ▼
┌───────────────────────────────────────────────────────────────────┐
│  Plotly.js WebGL Heatmap → 无缝横向平铺瀑布图                        │
│  色谱能量映射管线沿线的机械敲击 / 气液体泄漏微观声纹异动              │
│  (frontend/main.js + index.html + styles.css)                      │
└───────────────────────────────────────────────────────────────────┘
```

## 目录结构

```
21-ocean-das-monitor/
├── backend/
│   ├── __init__.py
│   ├── hdf5_parser.py       # HDF5 流解析 + 一阶差分应变率计算
│   ├── dask_resampler.py    # Dask 并行重采样 + 滚动窗口收集器
│   ├── simulator.py         # DAS 合成数据模拟器 (机械敲击/气液体泄漏)
│   ├── server.py            # FastAPI + WebSocket 主服务
│   └── requirements.txt
├── frontend/
│   ├── index.html           # 大屏主页面
│   ├── styles.css           # 深海科技风 UI 样式
│   ├── main.js              # Plotly WebGL 渲染 + WS 数据流处理
│   ├── vite.config.js
│   └── package.json
├── start-backend.bat        # 一键启动后端
├── start-frontend.bat       # 一键启动前端
└── start-all.bat            # 一键启动前后端
```

## 快速开始

### 方式一：一键启动（Windows）

```batch
:: 同时启动后端 (8000) 和前端 (5173)
start-all.bat
```

### 方式二：分别启动

```batch
:: 终端 1：启动后端
start-backend.bat
:: 或手动：
cd backend
pip install -r requirements.txt
uvicorn server:app --host 0.0.0.0 --port 8000 --ws-max-size 16777216

:: 终端 2：启动前端
start-frontend.bat
:: 或手动：
cd frontend
npm install
npm run dev
```

启动后访问：**http://localhost:5173**

## API 接口

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/api/health` | 健康检查 |
| GET | `/api/status` | 运行状态（帧率、事件数等） |
| POST | `/api/control` | 控制流（start/stop/reset/configure/inject_event） |
| POST | `/api/upload-hdf5` | 上传 HDF5 文件离线分析 |
| WS | `/ws/stream` | 实时数据流 WebSocket |

### POST /api/control 示例

```json
// 开始采集
{ "action": "start", "mode": "simulator" }

// 配置参数
{ "action": "configure", "frame_interval": 0.1, "auto_event_interval": 10.0 }

// 手动注入事件
{ "action": "inject_event", "event_type": "mechanical_knock", "fiber_position_m": 3000 }
```

## 事件类型

| event_type | 物理含义 | 特征频率 |
|------------|----------|----------|
| `mechanical_knock` | 机械敲击 | ~350 Hz |
| `gas_leak` | 气体泄漏 | ~800 Hz |
| `liquid_leak` | 液体泄漏 | ~150 Hz |

## 核心算法

### 1. 瞬时应变率计算（一阶时间差分）

```
strain_rate[i, t] = (phase[i, t] - phase[i, t-1]) / dt
```

跨帧时自动利用上一帧末尾数据保持时间连续性。

### 2. Dask 并行分块重采样

- 光纤轴分块：512 点/块
- 时间轴分块：128 点/块
- 聚合策略：abs_max（取绝对值最大）或 rms（均方根）
- 异常值抑制：99 百分位 clip

### 3. 事件自动检测

基于 RMS 能量谱的 `μ + 5σ` 自适应阈值检测，区分机械敲击 / 气体泄漏 / 液体泄漏三类声纹。
