"""验证 f-k 扇形滤波对海浪/船舶低速表面波的抑制效果。"""

import sys
sys.path.insert(0, "backend")

import numpy as np
from fk_filter import (
    FKFanFilter,
    FKFilterConfig,
    inject_ocean_surface_wave_noise,
)

np.random.seed(42)

# ── 1. 生成模拟数据 ──────────────────────────────
n_fiber = 1024
n_time = 512
spatial_dx = 1.0       # 1 m 采样间距
fs = 4000.0            # 4 kHz 采样率

# 管内泄漏声纹：高频，传播速度快 ~1500 m/s
print("=" * 60)
print("  f-k 扇形滤波效果验证")
print("=" * 60)
print()

fiber = np.arange(n_fiber) * spatial_dx
times = np.arange(n_time) / fs

# 原始信号：管内高频声纹（类似泄漏，高速度高频）
leak_amp = 0.3
leak_freq = 250.0    # 250 Hz
leak_vel = 1500.0    # 1500 m/s
leak_pos = 500.0     # 500 m 处泄漏

ff, kk = np.meshgrid(times, fiber)
leak_k = 2 * np.pi * leak_freq / leak_vel
leak_signal = leak_amp * np.exp(-0.5 * ((fiber - leak_pos) / 30.0) ** 2)[:, None] \
    * np.sin(leak_k * kk - 2 * np.pi * leak_freq * ff)

# 加白噪声基底
bg_noise = np.random.randn(n_fiber, n_time) * 0.05
original = leak_signal + bg_noise

print(f"  数据维度: {n_fiber} 光纤点 × {n_time} 时间点")
print(f"  空间采样: {spatial_dx} m, 时间采样: {fs} Hz")
print()
print(f"  管内泄漏声纹: {leak_freq} Hz, 速度 {leak_vel} m/s")
print()

# ── 2. 注入海浪噪声 ──────────────────────────────
contaminated = inject_ocean_surface_wave_noise(
    original,
    spatial_sampling_m=spatial_dx,
    temporal_sampling_hz=fs,
    amplitude=0.8,      # 海浪振幅比泄漏还大
    velocity=80.0,      # 海浪 ~80 m/s（低速表面波）
    freq_hz=3.0,
    n_components=8,
)

# ── 3. 执行 f-k 滤波 ──────────────────────────────
config = FKFilterConfig(
    enabled=True,
    velocity_threshold=300.0,   # < 300 m/s 的波被剔除
    fan_angle_smooth=0.10,
    low_floor_hz=0.5,
    window_taper=0.05,
)

flt = FKFanFilter(config)
result = flt.apply(contaminated, spatial_dx, fs)
cleaned = result.cleaned

# ── 4. 定量评估 ──────────────────────────────────
def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x ** 2)))

# 泄漏信号能量（只看泄漏位置附近）
leak_region = slice(int(leak_pos - 100), int(leak_pos + 100))

orig_rms = rms(original[leak_region, :])
contam_rms = rms(contaminated[leak_region, :])
clean_rms = rms(cleaned[leak_region, :])

# 噪声能量（远离泄漏点的区域）
noise_region = slice(0, 200)   # 远离泄漏点
noise_orig = rms(original[noise_region, :])
noise_contam = rms(contaminated[noise_region, :])
noise_clean = rms(cleaned[noise_region, :])

# 信噪比
def snr(signal_rms, noise_rms):
    return 20 * np.log10(signal_rms / max(noise_rms, 1e-12))

snr_before = snr(contam_rms - noise_contam, noise_contam)
snr_after = snr(clean_rms - noise_clean, noise_clean)

print("─" * 60)
print("  定量评估（泄漏位置区域 500±100m）")
print("─" * 60)
print(f"  原始信号 RMS:        {orig_rms:.4f}")
print(f"  污染后 RMS:          {contam_rms:.4f}")
print(f"  滤波后 RMS:          {clean_rms:.4f}")
print()
print(f"  噪声区(0-200m) RMS:")
print(f"    污染后: {noise_contam:.4f}")
print(f"    滤波后: {noise_clean:.4f}")
print(f"    抑制比: {noise_contam / max(noise_clean, 1e-9):.1f} ×")
print()
print(f"  信噪比 (泄漏区/噪声区):")
print(f"    滤波前: {snr_before:.1f} dB")
print(f"    滤波后: {snr_after:.1f} dB")
print(f"    提升:   {snr_after - snr_before:.1f} dB")
print()

print("─" * 60)
print("  f-k 谱分析")
print("─" * 60)
print(f"  被剔除能量比例:      {result.noise_energy_ratio * 100:.2f} %")
print(f"  实际使用速度阈值:    {result.velocity_used:.0f} m/s")
print(f"  频率范围:            [{result.freq_axis[0]:.1f}, {result.freq_axis[-1]:.1f}] Hz")
print(f"  波数范围:            [{result.wavenumber_axis[0]:.3f}, {result.wavenumber_axis[-1]:.3f}] rad/m")
print()

# ── 5. 自适应模式测试 ──────────────────────────────
print("─" * 60)
print("  自适应阈值模式测试")
print("─" * 60)

config_adaptive = FKFilterConfig(
    enabled=True,
    velocity_threshold=100.0,   # 故意设一个很差的初始值
    fan_angle_smooth=0.10,
    low_floor_hz=0.5,
    adaptive_threshold=True,
    adaptive_percentile=0.80,
    window_taper=0.05,
)

flt2 = FKFanFilter(config_adaptive)
result2 = flt2.apply(contaminated, spatial_dx, fs)

print(f"  初始阈值:            {config_adaptive.velocity_threshold:.0f} m/s")
print(f"  自适应后阈值:        {result2.velocity_used:.0f} m/s")
print(f"  被剔除能量比例:      {result2.noise_energy_ratio * 100:.2f} %")
print()

# ── 6. 波形对比（打印时域曲线） ─────────────────────
print("─" * 60)
print("  时域波形对比（光纤 500m 处）")
print("─" * 60)

fiber_idx_500 = np.argmin(np.abs(fiber - leak_pos))
t_range = slice(0, 100)   # 前 100 个采样点

print(f"  {'时间 (ms)':>10s}  {'原始':>8s}  {'污染':>8s}  {'滤波':>8s}")
for i in range(0, 100, 10):
    t_ms = times[i] * 1000
    print(f"  {t_ms:>9.1f}  {original[fiber_idx_500, i]:>7.3f}  "
          f"{contaminated[fiber_idx_500, i]:>7.3f}  {cleaned[fiber_idx_500, i]:>7.3f}")

print()
print("=" * 60)
print("  ✅ f-k 扇形滤波验证完成")
print("=" * 60)
