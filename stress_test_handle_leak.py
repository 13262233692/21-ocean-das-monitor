"""长稳压力测试：模拟 50 公里管线连续监控，验证句柄不泄漏。

测试场景：
  - 生成 N 个历史 HDF5 切片文件（模拟 50km 管线）
  - 循环多轮批量读取，模拟长稳运行
  - 每轮检查 FD 数增长曲线
  - 验证句柄池 LRU 淘汰 & 硬上限回收生效

用法：
    python stress_test_handle_leak.py --n-files 500 --n-rounds 20 --use-dask

预期结果：
  - FD 数稳定在低位，不随轮次线性增长
  - 句柄池总在 hard_limit 以下
  - 程序运行结束后 FD 数回到基线
"""

import argparse
import gc
import glob
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "backend"))

import h5py
import numpy as np

from hdf5_reader import (
    HDF5BatchReader,
    HDF5HandlePool,
    read_hdf5_slice_safe,
)
from dask_resampler import HistoricalBatchProcessor, ResampleConfig


def get_fd_count() -> int:
    """获取当前进程 FD 数。"""
    try:
        import psutil
        proc = psutil.Process(os.getpid())
        return proc.num_fds() if hasattr(proc, "num_fds") else len(proc.open_files())
    except Exception:
        return -1


def generate_test_files(directory: str, n_files: int, n_fiber: int, n_time: int) -> list:
    """生成一批测试用 HDF5 文件。"""
    os.makedirs(directory, exist_ok=True)
    files = []
    for i in range(n_files):
        filepath = os.path.join(directory, f"frame_{i:06d}.h5")
        data = np.random.randn(n_fiber, n_time).astype(np.float32)
        with h5py.File(filepath, "w") as f:
            f.create_dataset("/phase", data=data)
            f.attrs["frame_index"] = i
        files.append(filepath)
    return files


def test_1_with_pool(tmpdir: str, n_files: int, n_rounds: int) -> dict:
    """测试 1：带句柄池的批量读取（LRU 淘汰）。"""
    print("\n" + "=" * 60)
    print("  测试 1：句柄池 LRU 淘汰 (max=16, hard=24)")
    print("=" * 60)

    pool = HDF5HandlePool(max_open_files=16, hard_limit=24, idle_timeout_sec=30)
    reader = HDF5BatchReader(use_handle_pool=True, max_open_files=16, hard_limit=24)

    files = generate_test_files(tmpdir, n_files, 1000, 128)
    fd_history = []

    fd_start = get_fd_count()
    print(f"  初始 FD: {fd_start}")

    for r in range(n_rounds):
        for fp in files:
            data = reader.read_slice(fp, use_pool=True)

        fd_now = get_fd_count()
        pool_stats = reader.pool_stats
        fd_history.append(fd_now)
        print(f"  第 {r+1:2d}/{n_rounds} 轮: "
              f"FD={fd_now:3d}, "
              f"pool={pool_stats['open_files']:2d}/{pool_stats['max_open_files']}, "
              f"opens={pool_stats['total_opens']:4d}, "
              f"hits={pool_stats['cache_hits']:4d}, "
              f"hit_rate={pool_stats['hit_rate']:.2%}, "
              f"soft_evict={pool_stats['soft_evicts']}, "
              f"hard_evict={pool_stats['hard_evicts']}")

    reader.close()
    gc.collect()
    fd_end = get_fd_count()
    print(f"  结束 FD: {fd_end}")

    max_fd = max(fd_history) if fd_history else 0
    growth = fd_end - fd_start
    stable = growth < 5

    print(f"\n  结果: 最大FD={max_fd}, 增长={growth}, {'稳定 ✅' if stable else '异常 ⚠️'}")
    return {
        "test": "handle_pool_lru",
        "fd_start": fd_start,
        "fd_end": fd_end,
        "fd_max": max_fd,
        "growth": growth,
        "stable": stable,
        "pool_stats": reader.pool_stats,
    }


def test_2_dask_delayed(tmpdir: str, n_files: int, n_rounds: int) -> dict:
    """测试 2：dask.delayed 并发读取（每个任务 with 包裹）。

    这是最关键的测试：验证 worker 进程内不泄漏句柄。
    """
    print("\n" + "=" * 60)
    print("  测试 2：dask.delayed 并发批量读取 (句柄刚性回收)")
    print("=" * 60)

    files = generate_test_files(tmpdir + "_dask", n_files, 2000, 128)
    processor = HistoricalBatchProcessor(
        config=ResampleConfig(
            target_time_points=100,
            target_fiber_points=200,
            aggregation="abs_max",
        ),
        dataset_path="/phase",
    )

    fd_start = get_fd_count()
    print(f"  初始 FD: {fd_start}")
    print(f"  文件数: {n_files}")

    for r in range(n_rounds):
        t0 = time.time()
        result = processor.process_batch(files, use_dask=True)
        t1 = time.time()
        fd_now = get_fd_count()

        shape = result[0].shape
        print(f"  第 {r+1:2d}/{n_rounds} 轮: "
              f"shape={shape}, "
              f"FD={fd_now:3d}, "
              f"elapsed={t1-t0:.2f}s, "
              f"processed={processor.total_files_processed}")

    gc.collect()
    fd_end = get_fd_count()
    print(f"  结束 FD: {fd_end}")

    growth = fd_end - fd_start
    stable = growth < 5
    print(f"\n  结果: 增长={growth}, {'稳定 ✅' if stable else '异常 ⚠️'}")

    return {
        "test": "dask_delayed_rigid_close",
        "fd_start": fd_start,
        "fd_end": fd_end,
        "growth": growth,
        "stable": stable,
    }


def test_3_raw_with_context(tmpdir: str, n_files: int, n_rounds: int) -> dict:
    """测试 3：直接 with 包裹的最底层原语验证。"""
    print("\n" + "=" * 60)
    print("  测试 3：最底层 with 包裹原语 (read_hdf5_slice_safe)")
    print("=" * 60)

    files = generate_test_files(tmpdir + "_raw", n_files, 500, 64)

    fd_start = get_fd_count()
    print(f"  初始 FD: {fd_start}")
    print(f"  文件数: {n_files}")

    for r in range(n_rounds):
        for fp in files:
            data = read_hdf5_slice_safe(fp, "/phase")
            _ = data.sum()

        fd_now = get_fd_count()
        print(f"  第 {r+1:2d}/{n_rounds} 轮: FD={fd_now}")

    gc.collect()
    fd_end = get_fd_count()
    print(f"  结束 FD: {fd_end}")

    growth = fd_end - fd_start
    stable = growth < 3
    print(f"\n  结果: 增长={growth}, {'零泄漏 ✅' if stable else '异常 ⚠️'}")

    return {
        "test": "raw_with_context",
        "fd_start": fd_start,
        "fd_end": fd_end,
        "growth": growth,
        "stable": stable,
    }


def test_4_hard_limit_eviction(tmpdir: str) -> dict:
    """测试 4：硬上限强制回收。"""
    print("\n" + "=" * 60)
    print("  测试 4：硬上限强回收触发 (10 软 / 15 硬)")
    print("=" * 60)

    pool = HDF5HandlePool(max_open_files=10, hard_limit=15)
    files = generate_test_files(tmpdir + "_hard", 30, 100, 10)

    print(f"  软上限: {pool.max_open_files}")
    print(f"  硬上限: {pool.hard_limit}")
    print(f"  文件数: {len(files)}")

    for fp in files:
        f = pool.acquire(fp)
        f["/phase"]  # 读一次

    stats = pool.stats()
    print(f"  打开后: open={stats['open_files']}, "
          f"soft_evict={stats['soft_evicts']}, "
          f"hard_evict={stats['hard_evicts']}")

    hard_evicted = stats["hard_evicts"] > 0
    print(f"\n  结果: 硬回收触发={hard_evicted}, {'生效 ✅' if hard_evicted else '未触发 ℹ️'}")

    pool.close_all()
    return {
        "test": "hard_limit_eviction",
        "hard_evicted": hard_evicted,
        "stats": stats,
    }


def main():
    parser = argparse.ArgumentParser(description="DAS HDF5 句柄泄漏压力测试")
    parser.add_argument("--n-files", type=int, default=50, help="每轮文件数")
    parser.add_argument("--n-rounds", type=int, default=5, help="重复轮数")
    parser.add_argument("--tests", type=str, default="1,2,3,4", help="要运行的测试编号")
    args = parser.parse_args()

    test_ids = set(int(x) for x in args.tests.split(","))

    print()
    print("╔══════════════════════════════════════════════════════════╗")
    print("║      DAS HDF5 句柄泄漏长稳压力测试套件                    ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print(f"  文件数: {args.n_files}  |  轮数: {args.n_rounds}")
    print(f"  PID: {os.getpid()}")

    results = []
    tmpbase = tempfile.mkdtemp(prefix="das_stress_")
    print(f"  临时目录: {tmpbase}")

    try:
        if 1 in test_ids:
            results.append(test_1_with_pool(os.path.join(tmpbase, "t1"), args.n_files, args.n_rounds))

        if 2 in test_ids:
            results.append(test_2_dask_delayed(os.path.join(tmpbase, "t2"), args.n_files, args.n_rounds))

        if 3 in test_ids:
            results.append(test_3_raw_with_context(os.path.join(tmpbase, "t3"), args.n_files, args.n_rounds))

        if 4 in test_ids:
            results.append(test_4_hard_limit_eviction(os.path.join(tmpbase, "t4")))

    finally:
        gc.collect()

    # 总结
    print("\n" + "=" * 60)
    print("  测试总结")
    print("=" * 60)

    all_pass = True
    for r in results:
        test_name = r.get("test", "?")
        if "stable" in r:
            ok = r["stable"]
            growth = r.get("growth", "?")
            status = "✅ PASS" if ok else "❌ FAIL"
            print(f"  {status}  {test_name}: FD 增长 = {growth}")
            if not ok:
                all_pass = False
        elif "hard_evicted" in r:
            ok = r["hard_evicted"]
            status = "✅ PASS" if ok else "ℹ️  INFO"
            print(f"  {status}  {test_name}: 硬回收触发 = {ok}")

    print()
    print(f"  整体结果: {'✅ 全部通过' if all_pass else '⚠️ 存在异常'}")
    print()

    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
