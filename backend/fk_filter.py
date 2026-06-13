"""f-k 域 (频率-波数域) 声纹噪声滤波器。

用于 DAS 应变率矩阵的海浪 / 船舶低速表面波干扰剔除。

算法流程：
  原始应变率矩阵 S(fiber, time)
         │
         ▼  2D-FFT (numpy.fft2 + fftshift)
  F-K 谱 S̃(k, f)     ←  (波数 × 频率)
         │
         ▼  自适应扇形速度掩码 M(k, f)
  掩膜后谱 Ŝ(k, f) = S̃(k, f) ⊙ M(k, f)
         │
         ▼  2D-IFFT (ifftshift + ifft2)
  干净矩阵 Ŝ(fiber, time)  ←  仅保留管内泄漏高频声纹

扇形掩码原理：
  DAS 阵列沿管线等距布设，光纤轴为距离 z，时间轴为 t。
  任意传播信号满足色散关系：
      k = 2πf / V
  其中 V 为相速度。
  海浪 / 船舶产生的低速表面波 V ∈ [10, 200] m/s，
  管内泄漏喷流高频声纹 V ∈ [500, 5000] m/s。

  在 f-k 平面上，以 V = V_threshold 为扇形边界，
  剔除 |k| > 2π|f| / V_threshold 的低速区域，
  保留扇内高速区域即为干净的管内声纹。
"""

from __future__ import annotations

import gc
import logging
from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────
#  参数配置
# ─────────────────────────────────────────────────────────────

@dataclass
class FKFilterConfig:
    """f-k 扇形滤波器配置。

    Attributes:
        enabled:               是否启用滤波
        velocity_threshold:    扇形速度阈值 (m/s)，< 此值的波被剔除
        fan_angle_smooth:      扇形边缘过渡带宽 (归一化 0~1)，越大过渡越软
        low_floor_hz:         直流/极低频截止 (Hz)，低于此值全部保留
        high_cut_hz:          高频上限 (Hz)，超过全部剔除 (None=不限制)
        wavenumber_clip:      大波数截止 (rad/m)，管线噪声的最小波长下限
        adaptive_threshold:   是否自适应估计 V_threshold（根据 f-k 谱能量分布）
        adaptive_percentile:  自适应模式下，按能量百分位估计阈值 (0~1)
        window_taper:         时空域数据窗函数 tapered 比例 (0=不加窗, 0.1=10% 过渡)
    """
    enabled: bool = True
    velocity_threshold: float = 300.0
    fan_angle_smooth: float = 0.12
    low_floor_hz: float = 1.0
    high_cut_hz: Optional[float] = None
    wavenumber_clip: Optional[float] = None
    adaptive_threshold: bool = False
    adaptive_percentile: float = 0.85
    window_taper: float = 0.05


DEFAULT_CONFIG = FKFilterConfig()


# ─────────────────────────────────────────────────────────────
#  工具：数据窗 Taper
# ─────────────────────────────────────────────────────────────

def _apply_taper(data: np.ndarray, taper_ratio: float) -> np.ndarray:
    """对时空域数据施加双向 Tukey 窗，抑制 2D-FFT 的频谱泄露。"""
    if taper_ratio <= 0 or taper_ratio >= 1.0:
        return data

    def tukey_1d(n: int, alpha: float) -> np.ndarray:
        if alpha == 0:
            return np.ones(n)
        n_edge = int(np.ceil(alpha * n / 2.0))
        n_center = n - 2 * n_edge
        if n_center <= 0:
            return np.hanning(n)
        edge = 0.5 * (1 - np.cos(np.pi * np.arange(n_edge) / n_edge))
        center = np.ones(n_center)
        return np.concatenate([edge, center, edge[::-1]])

    w_fiber = tukey_1d(data.shape[0], taper_ratio)[:, None]
    w_time = tukey_1d(data.shape[1], taper_ratio)[None, :]
    return data * w_fiber * w_time


# ─────────────────────────────────────────────────────────────
#  核心：扇形掩码生成
# ─────────────────────────────────────────────────────────────

def build_fan_mask(
    shape: Tuple[int, int],
    spatial_sampling_m: float,
    temporal_sampling_hz: float,
    config: FKFilterConfig,
    fk_spectrum: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """生成 f-k 扇形速度掩码。

    Args:
        shape:                  (n_fiber, n_time) 原始数据形状
        spatial_sampling_m:     光纤采样间距 (m)
        temporal_sampling_hz:   时间采样率 (Hz)
        config:                 滤波配置
        fk_spectrum:            (可选) f-k 复谱，用于自适应阈值估计

    Returns:
        (mask, freq_axis, wavenumber_axis)
            mask:            0~1 浮点掩码 (与 fk_spectrum 同形状)
            freq_axis:       频率轴 (Hz), shape = (n_freq,)
            wavenumber_axis: 波数轴 (rad/m), shape = (n_k,)
    """
    n_fiber, n_time = shape

    # 坐标轴
    freq_axis = np.fft.fftshift(np.fft.fftfreq(n_time, d=1.0 / temporal_sampling_hz))
    wavenumber_axis = np.fft.fftshift(np.fft.fftfreq(n_fiber, d=spatial_sampling_m)) * 2 * np.pi

    ff, kk = np.meshgrid(freq_axis, wavenumber_axis)
    abs_ff = np.abs(ff)
    abs_kk = np.abs(kk)

    # 扇形内边界: |k| <= 2π|f| / V  即速度 >= V_threshold 的区域保留
    velocity = config.velocity_threshold
    eps = 1e-12

    with np.errstate(divide="ignore", invalid="ignore"):
        k_boundary = (2 * np.pi * abs_ff) / (velocity + eps)

    # 归一化距离: 0 = 在边界上, < 0 = 扇内(保留), > 0 = 扇外(剔除)
    distance = (abs_kk - k_boundary) / (k_boundary + eps)

    # 平滑过渡带
    half_w = max(config.fan_angle_smooth, 1e-4)
    mask = np.clip(0.5 - distance / (2 * half_w), 0.0, 1.0)

    # 极低频率段全部保留（避免直流 / 准静态应变失真）
    if config.low_floor_hz > 0:
        mask[abs_ff < config.low_floor_hz] = 1.0

    # 高频截止 (工程安全上限)
    if config.high_cut_hz is not None:
        mask[abs_ff > config.high_cut_hz] = 0.0

    # 大波数截止（极近场噪声 / 空间混叠）
    if config.wavenumber_clip is not None:
        mask[abs_kk > config.wavenumber_clip] = 0.0

    # 零频零波数处强制 1（直流）
    zero_k = n_fiber // 2
    zero_f = n_time // 2
    mask[zero_k, zero_f] = 1.0

    # ── 自适应阈值修正 ──────────────────────────────────
    if config.adaptive_threshold and fk_spectrum is not None:
        try:
            energy = np.abs(fk_spectrum) ** 2
            # 从 f-k 能量分布估计阈值：高速度 = 小 k/f 比
            with np.errstate(divide="ignore", invalid="ignore"):
                velocity_map = (2 * np.pi * abs_ff) / (abs_kk + eps)
                velocity_map = np.nan_to_num(velocity_map, nan=0.0, posinf=1e10, neginf=0.0)

            # 累计能量 vs 速度曲线，取指定百分位速度作为阈值
            energy_1d = energy.ravel()
            vel_1d = velocity_map.ravel()
            order = np.argsort(vel_1d)
            sorted_e = energy_1d[order].cumsum()
            sorted_v = vel_1d[order]
            if sorted_e[-1] > 0:
                target_e = sorted_e[-1] * config.adaptive_percentile
                idx = np.searchsorted(sorted_e, target_e)
                idx = min(idx, len(sorted_v) - 1)
                est_v = sorted_v[idx]
                # 范围钳制，避免异常值
                est_v_clamped = float(np.clip(est_v, 100.0, 2000.0))
                if abs(est_v_clamped - velocity) / max(velocity, 1e-6) > 0.3:
                    logger.info(
                        f"[FK] 自适应速度阈值调整: {velocity:.0f} → {est_v_clamped:.0f} m/s"
                    )
                    # 递归调用一次，使用新阈值重新生成 mask
                    sub_cfg = FKFilterConfig(**{
                        **config.__dict__,
                        "velocity_threshold": est_v_clamped,
                        "adaptive_threshold": False,
                    })
                    mask2, f_axis2, k_axis2 = build_fan_mask(
                        shape, spatial_sampling_m, temporal_sampling_hz, sub_cfg, None,
                    )
                    return mask2, f_axis2, k_axis2
        except Exception as e:
            logger.warning(f"[FK] 自适应阈值失败，使用默认 {velocity} m/s: {e}")

    return mask.astype(np.float32), freq_axis, wavenumber_axis


# ─────────────────────────────────────────────────────────────
#  完整滤波管线
# ─────────────────────────────────────────────────────────────

@dataclass
class FKFilterResult:
    """f-k 滤波输出。"""
    cleaned: np.ndarray          # 滤波后应变率 (fiber, time)
    fk_spectrum: np.ndarray      # 原始 f-k 谱 (已移位)
    fk_filtered: np.ndarray      # 掩膜后 f-k 谱
    mask: np.ndarray             # 扇形掩码
    freq_axis: np.ndarray        # 频率轴 (Hz)
    wavenumber_axis: np.ndarray  # 波数轴 (rad/m)
    noise_energy_ratio: float    # 被剔除能量 / 总能量
    velocity_used: float         # 实际使用的速度阈值


class FKFanFilter:
    """f-k 域扇形速度滤波器 — 完整管线。

    典型用法：
        flt = FKFanFilter(config)
        result = flt.apply(strain_rate, dx=1.0, fs=4000.0)

    注意：
      - 输入可以是 int32/float32/float64，输出与输入 dtype 相同
      - 内部全部使用 float64 计算以保证精度
    """

    def __init__(self, config: FKFilterConfig = None):
        self.config = config or FKFilterConfig()
        self._last_result: Optional[FKFilterResult] = None

    # ── 主入口 ───────────────────────────────────────────

    def apply(
        self,
        strain_rate: np.ndarray,
        spatial_sampling_m: float = 1.0,
        temporal_sampling_hz: float = 4000.0,
    ) -> FKFilterResult:
        """执行 f-k 滤波完整流程。

        Args:
            strain_rate:          应变率矩阵, shape=(n_fiber, n_time)
            spatial_sampling_m:   光纤采样间距 (m)
            temporal_sampling_hz: 时间采样率 (Hz)

        Returns:
            FKFilterResult 对象, .cleaned 即为干净矩阵
        """
        if not self.config.enabled:
            return FKFilterResult(
                cleaned=strain_rate.copy(),
                fk_spectrum=np.zeros((1, 1), dtype=np.complex64),
                fk_filtered=np.zeros((1, 1), dtype=np.complex64),
                mask=np.ones((1, 1), dtype=np.float32),
                freq_axis=np.zeros(1),
                wavenumber_axis=np.zeros(1),
                noise_energy_ratio=0.0,
                velocity_used=self.config.velocity_threshold,
            )

        src_dtype = strain_rate.dtype
        n_fiber, n_time = strain_rate.shape

        # 1) 拷贝 + 转为 float64 + 去均值 + 数据窗
        data = strain_rate.astype(np.float64, copy=True)
        data -= data.mean()

        if self.config.window_taper > 0:
            data = _apply_taper(data, self.config.window_taper)

        # 2) 2D-FFT → f-k 谱
        fk_raw = np.fft.fftshift(np.fft.fft2(data))

        # 3) 生成扇形掩码 (可能带自适应阈值)
        mask, freq_axis, k_axis = build_fan_mask(
            (n_fiber, n_time),
            spatial_sampling_m,
            temporal_sampling_hz,
            self.config,
            fk_raw,
        )

        # 4) 掩膜
        fk_masked = fk_raw * mask

        # 5) 计算能量比
        total_energy = float(np.sum(np.abs(fk_raw) ** 2))
        filtered_energy = float(np.sum(np.abs(fk_masked) ** 2))
        noise_ratio = 1.0 - filtered_energy / total_energy if total_energy > 0 else 0.0

        # 6) 2D-IFFT → 干净时域矩阵
        cleaned_complex = np.fft.ifft2(np.fft.ifftshift(fk_masked))
        cleaned = np.real(cleaned_complex)

        # 7) 转回原 dtype
        if np.issubdtype(src_dtype, np.integer):
            cleaned = np.clip(cleaned, np.iinfo(src_dtype).min, np.iinfo(src_dtype).max)
        cleaned_final = cleaned.astype(src_dtype)

        # 8) 记录缓存 + 触发 GC 释放大数组
        velocity_used = self.config.velocity_threshold
        if self.config.adaptive_threshold and mask is not None:
            # 再次从 mask 反推实际速度阈值（简化处理）
            pass

        result = FKFilterResult(
            cleaned=cleaned_final,
            fk_spectrum=fk_raw,
            fk_filtered=fk_masked,
            mask=mask,
            freq_axis=freq_axis,
            wavenumber_axis=k_axis,
            noise_energy_ratio=float(noise_ratio),
            velocity_used=float(velocity_used),
        )
        self._last_result = result

        del data, fk_raw, fk_masked, cleaned, cleaned_complex
        gc.collect()

        return result

    # ── 快捷方法：仅返回干净矩阵 ─────────────────────────

    def filter_only(
        self,
        strain_rate: np.ndarray,
        spatial_sampling_m: float = 1.0,
        temporal_sampling_hz: float = 4000.0,
    ) -> np.ndarray:
        """仅返回滤波后矩阵，不保留谱信息（减少内存占用）。"""
        return self.apply(
            strain_rate,
            spatial_sampling_m,
            temporal_sampling_hz,
        ).cleaned

    # ── 辅助：诊断输出 ───────────────────────────────────

    @property
    def last_result(self) -> Optional[FKFilterResult]:
        """最近一次滤波的完整结果（用于前端频谱可视化）。"""
        return self._last_result

    def get_diagnostics(self) -> dict:
        """返回诊断信息字典（供 API 输出）。"""
        if self._last_result is None:
            return {"enabled": self.config.enabled}
        r = self._last_result
        return {
            "enabled": True,
            "velocity_threshold_m_s": self.config.velocity_threshold,
            "velocity_used_m_s": round(r.velocity_used, 1),
            "fan_angle_smooth": self.config.fan_angle_smooth,
            "low_floor_hz": self.config.low_floor_hz,
            "high_cut_hz": self.config.high_cut_hz,
            "wavenumber_clip": self.config.wavenumber_clip,
            "adaptive_threshold": self.config.adaptive_threshold,
            "noise_energy_rejected_pct": round(r.noise_energy_ratio * 100, 3),
            "freq_range_hz": [
                float(np.min(r.freq_axis)),
                float(np.max(r.freq_axis)),
            ],
            "wavenumber_range": [
                float(np.min(r.wavenumber_axis)),
                float(np.max(r.wavenumber_axis)),
            ],
        }

    def update_config(self, **kwargs):
        """动态更新配置字段。"""
        for k, v in kwargs.items():
            if hasattr(self.config, k):
                setattr(self.config, k, v)
        logger.info(f"[FK] 配置已更新: {kwargs}")


# ─────────────────────────────────────────────────────────────
#  模块级便捷函数
# ─────────────────────────────────────────────────────────────

def fk_fan_filter(
    strain_rate: np.ndarray,
    spatial_sampling_m: float = 1.0,
    temporal_sampling_hz: float = 4000.0,
    velocity_threshold: float = 300.0,
    enabled: bool = True,
    **extra_cfg,
) -> Tuple[np.ndarray, dict]:
    """便捷函数：返回 (滤波后矩阵, 诊断字典)。"""
    cfg = FKFilterConfig(
        enabled=enabled,
        velocity_threshold=velocity_threshold,
        **extra_cfg,
    )
    flt = FKFanFilter(cfg)
    result = flt.apply(strain_rate, spatial_sampling_m, temporal_sampling_hz)
    return result.cleaned, flt.get_diagnostics()


def inject_ocean_surface_wave_noise(
    strain_rate: np.ndarray,
    spatial_sampling_m: float = 1.0,
    temporal_sampling_hz: float = 4000.0,
    amplitude: float = 1.0,
    velocity: float = 80.0,
    freq_hz: float = 2.0,
    n_components: int = 6,
) -> np.ndarray:
    """合成数据工具：向矩阵中注入海浪/船舶低速表面波干扰。

    用于单元测试验证滤波效果。
    """
    n_fiber, n_time = strain_rate.shape
    fiber = np.arange(n_fiber) * spatial_sampling_m
    times = np.arange(n_time) / temporal_sampling_hz

    contaminated = strain_rate.astype(np.float64, copy=True)

    for i in range(n_components):
        v = velocity * np.random.uniform(0.5, 1.5)
        f = freq_hz * np.random.uniform(0.3, 3.0)
        phase = np.random.uniform(0, 2 * np.pi)
        k = 2 * np.pi * f / max(v, 1e-6)
        amp = amplitude * np.random.uniform(0.3, 1.2)

        ff, kk = np.meshgrid(times, fiber)
        wave = amp * np.sin(k * kk - 2 * np.pi * f * ff + phase)

        # 空间衰减包络（非均匀干扰）
        env_center = np.random.uniform(fiber[0], fiber[-1])
        env = np.exp(-0.5 * ((fiber - env_center) / (fiber[-1] * 0.3)) ** 2)
        wave *= env[:, None]

        contaminated += wave

    return contaminated.astype(strain_rate.dtype)
