"""历史数据批量处理 & 句柄回收验证脚本。

验证点：
1. 生成一批历史 HDF5 切片
2. 批量 dask.delayed 处理
3. 检查句柄数是否在处理后没有泄漏
"""
import json
import urllib.request
import time


def api_post(path, data):
    req = urllib.request.Request(
        f'http://localhost:8000{path}',
        data=json.dumps(data).encode(),
        headers={'Content-Type': 'application/json'},
        method='POST',
    )
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read())


def api_get(path):
    with urllib.request.urlopen(f'http://localhost:8000{path}') as r:
        return json.loads(r.read())


def main():
    print("=" * 60)
    print("  DAS HDF5 句柄回收验证")
    print("=" * 60)

    # 0. 先做泄漏自检
    print("\n[0/5] 运行句柄泄漏自检...")
    result = api_post('/api/resources/leak-check', {})
    print(f"   leak-check: {result}")

    # 1. 生成历史切片
    print("\n[1/5] 生成历史切片 (50 files × 5000 fiber)...")
    result = api_post('/api/history/generate', {
        'n_files': 50,
        'n_fiber': 5000,
        'n_time_per_file': 256,
        'inject_events': True,
    })
    print(f"   file_count: {result['file_count']}")
    print(f"   total_size: {result['total_size_bytes'] / 1024 / 1024:.2f} MB")
    print(f"   directory: {result['directory']}")

    # 2. 处理前句柄状态
    print("\n[2/5] 处理前句柄状态...")
    before = api_get('/api/resources/handle-pool')
    print(f"   open_fd_process: {before['open_fd_process']}")
    print(f"   pool.open_files: {before['pool']['open_files']}")
    print(f"   files_processed: {before['files_processed']}")

    # 3. 批量 dask.delayed 处理
    print("\n[3/5] 批量 Dask 处理 30 个文件...")
    t0 = time.time()
    result = api_post('/api/history/process', {
        'use_dask': True,
        'max_files': 30,
    })
    t1 = time.time()
    print(f"   shape: {result['shape']}")
    print(f"   file_count: {result['file_count']}")
    print(f"   pipeline_length: {result['pipeline_length_m']:.0f} m")
    print(f"   time_span: {result['time_span_s']:.2f} s")
    print(f"   elapsed: {t1 - t0:.2f} s")

    # 4. 处理后句柄状态
    print("\n[4/5] 处理后句柄状态...")
    after = api_get('/api/resources/handle-pool')
    print(f"   open_fd_process: {after['open_fd_process']}")
    print(f"   pool.open_files: {after['pool']['open_files']}")
    print(f"   total_opens: {after['pool']['total_opens']}")
    print(f"   cache_hits: {after['pool']['cache_hits']}")
    print(f"   soft_evicts: {after['pool']['soft_evicts']}")
    print(f"   hard_evicts: {after['pool']['hard_evicts']}")
    print(f"   files_processed: {after['files_processed']}")

    # 5. 强制回收后状态
    print("\n[5/5] 强制全部回收后状态...")
    closed = api_post('/api/resources/close-all-handles', {})
    print(f"   open_fd_after: {closed['open_fd_after']}")

    # 结论
    print("\n" + "=" * 60)
    print("  结论")
    print("=" * 60)
    fd_delta = after['open_fd_process'] - before['open_fd_process']
    print(f"  处理前 FD 数: {before['open_fd_process']}")
    print(f"  处理后 FD 数: {after['open_fd_process']}")
    print(f"  FD 增量: {fd_delta}")
    if before['open_fd_process'] > 0 and fd_delta < 10:
        print("  ✅ 句柄无明显泄漏，刚性回收生效")
    else:
        print("  ⚠️  需进一步观察（或 psutil 不可用，返回 -1）")
    print()


if __name__ == '__main__':
    main()
