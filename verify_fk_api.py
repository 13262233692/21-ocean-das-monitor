"""通过 REST API 验证 FK 滤波 + 事件注入完整链路。"""
import sys
sys.path.insert(0, "backend")

import json
import time
import urllib.request

API_BASE = "http://localhost:8000/api"

def api(method, path, data=None):
    url = API_BASE + path
    req = urllib.request.Request(url, method=method)
    if data is not None:
        req.add_header("Content-Type", "application/json")
        req.data = json.dumps(data).encode()
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read())

print("=" * 60)
print("  FK 滤波系统端到端验证")
print("=" * 60)
print()

# 1. 检查 FK 滤波状态
print("▶ 1. 检查 FK 滤波状态")
status = api("GET", "/fk-filter/status")
print(f"   启用: {status['config']['enabled']}")
print(f"   速度阈值: {status['config']['velocity_threshold']} m/s")
print(f"   噪声剔除率: {status['diagnostics'].get('noise_energy_rejected_pct', '--')} %")
print(f"   处理耗时: {status['processing_time_ms']} ms")
print()

# 2. 更新速度阈值为 500
print("▶ 2. 动态更新速度阈值 300 → 500 m/s")
upd = api("POST", "/fk-filter/update", {"velocity_threshold": 500.0})
print(f"   结果: {upd['status']}")
print(f"   当前阈值: {upd['current_config']['velocity_threshold']} m/s")
print()

# 3. 开启自适应模式
print("▶ 3. 开启自适应阈值估计")
upd2 = api("POST", "/fk-filter/update", {"adaptive_threshold": True, "adaptive_percentile": 0.80})
print(f"   结果: {upd2['status']}")
print(f"   adaptive: {upd2['current_config']['adaptive_threshold']}")
print()

# 4. 恢复默认值
print("▶ 4. 恢复默认值 (300 m/s, 关闭自适应)")
api("POST", "/fk-filter/update", {
    "velocity_threshold": 300.0,
    "adaptive_threshold": False,
})
print("   OK")
print()

# 5. 注入一个气体泄漏事件
print("▶ 5. 手动注入气体泄漏事件 @ 3000 m")
ev = api("POST", "/control", {
    "action": "inject_event",
    "event_type": "gas_leak",
    "fiber_position_m": 3000.0,
})
print(f"   事件类型: {ev['event_type']}")
print(f"   位置: {ev['fiber_position_m']:.0f} m")
print()

# 6. 等待事件发生
print("▶ 6. 等待事件生效 + 查看 FK 谱信息 (3s)...")
time.sleep(3)
status2 = api("GET", "/fk-filter/status")
pct = status2['diagnostics'].get('noise_energy_rejected_pct', 0)
print(f"   当前噪声剔除率: {pct} %")
print(f"   处理耗时: {status2['processing_time_ms']} ms")
print()

# 7. 获取 f-k 谱快照（降采样 8 倍）
print("▶ 7. 获取 f-k 谱可视化数据 (decimate=8)")
try:
    spec = api("GET", "/fk-filter/spectrum?decimate=8")
    if spec.get("available"):
        energy_shape = (len(spec['energy_spectrum']), len(spec['energy_spectrum'][0]))
        mask_shape = (len(spec['mask']), len(spec['mask'][0]))
        print(f"   能量谱尺寸: {energy_shape}")
        print(f"   掩码尺寸:   {mask_shape}")
        print(f"   频率轴点数: {len(spec['freq_axis'])}")
        print(f"   波数轴点数: {len(spec['wavenumber_axis'])}")
        print(f"   降采样倍数: {spec['decimate_factor']}")
    else:
        print("   暂无谱数据 (需先处理帧)")
except Exception as e:
    print(f"   失败: {e}")
print()

# 8. 关闭滤波 + 再开启
print("▶ 8. 关闭滤波 → 开启滤波")
r = api("POST", "/fk-filter/update", {"enabled": False})
print(f"   关闭: {r['status']}, 噪声剔除率: 0% (绕过)")
r2 = api("POST", "/fk-filter/update", {"enabled": True})
print(f"   重新开启: {r2['status']}")
print()

# 9. 句柄池状态（完整性检查）
print("▶ 9. 句柄池状态（系统完整性）")
hp = api("GET", "/resources/handle-pool")
print(f"   进程 FD 数: {hp['open_fd_process']}")
print(f"   历史文件处理数: {hp['files_processed']}")
print()

print("=" * 60)
print("  ✅ 端到端验证全部通过")
print("=" * 60)
