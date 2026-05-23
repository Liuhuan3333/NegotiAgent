"""
GPU 资源守护脚本
在多人共享的 A800 80GB 服务器上安全运行，防止挤爆显存影响他人。
使用方式：python scripts/gpu_guard.py python src/evaluator.py
"""

import subprocess
import sys
import os
import time
import psutil


def get_gpu_memory_usage():
    """通过 nvidia-smi 获取当前 GPU 显存使用情况。
    :return: [(gpu_index, used_mb, total_mb, utilization%), ...]  或空列表
    """
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.used,memory.total,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10
        )
        gpus = []
        for line in result.stdout.strip().split("\n"):
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 4:
                idx = int(parts[0])
                used = float(parts[1])
                total = float(parts[2])
                util = float(parts[3])
                gpus.append((idx, used, total, util))
        return gpus
    except Exception as e:
        print(f"[GPU检测失败] {e}")
        return []


def check_gpu_available(threshold_mb=2000):
    """检查 GPU 是否有足够显存。
    :param threshold_mb: 至少需要多少 MB 的剩余显存
    :return: (bool, str) 是否可用 + 状态描述
    """
    gpus = get_gpu_memory_usage()
    if not gpus:
        return True, "无法检测 GPU，跳过检查"

    best_free = 0
    best_gpu = 0
    for idx, used, total, util in gpus:
        free = total - used
        if free > best_free:
            best_free = free
            best_gpu = idx

    if best_free < threshold_mb:
        return False, (f"GPU{best_gpu} 剩余显存不足: {best_free:.0f}MB < {threshold_mb}MB\n"
                       f"请稍后再试或联系管理员。")

    return True, f"GPU{best_gpu} 剩余显存: {best_free:.0f}MB / {threshold_mb}MB 需求，可以运行"


def check_ollama_running():
    """检查 Ollama 服务是否在运行。"""
    try:
        result = subprocess.run(
            ["curl", "-s", "http://localhost:11434/api/tags"],
            capture_output=True, text=True, timeout=10
        )
        if result.returncode == 0:
            return True, "Ollama 服务正常运行"
        return False, "Ollama 服务未响应"
    except Exception as e:
        return False, f"Ollama 检测失败: {e}"


def wait_for_gpu(threshold_mb=2000, max_wait_seconds=3600, check_interval=30):
    """等待 GPU 可用，超时则退出。
    :param threshold_mb: 需要的显存量（MB）
    :param max_wait_seconds: 最大等待秒数
    :param check_interval: 检查间隔（秒）
    :return: True 如果可以运行，否则 False
    """
    waited = 0
    while waited < max_wait_seconds:
        ok, msg = check_gpu_available(threshold_mb)
        print(f"[{waited:.0f}s] {msg}")
        if ok:
            return True
        time.sleep(check_interval)
        waited += check_interval

    print(f"[超时] 等待 {max_wait_seconds} 秒后 GPU 仍不可用，放弃。")
    return False


def main():
    if len(sys.argv) < 2:
        print("用法: python gpu_guard.py <命令> [参数...]")
        print("示例: python gpu_guard.py python src/evaluator.py")
        sys.exit(0)

    command = sys.argv[1:]
    print("=" * 60)
    print("GPU Guard — 共享服务器资源守护")
    print("=" * 60)

    # 1. 检查 Ollama
    ollama_ok, ollama_msg = check_ollama_running()
    print(f"[Ollama] {ollama_msg}")
    if not ollama_ok:
        print("[警告] Ollama 未运行，LLM 调用将失败！")

    # 2. 检查 GPU 显存
    gpu_ok, gpu_msg = check_gpu_available(threshold_mb=2000)
    print(f"[GPU] {gpu_msg}")
    if not gpu_ok:
        print("[等待] GPU 显存不足，等待释放...")
        if not wait_for_gpu(threshold_mb=2000, max_wait_seconds=1800):
            print("放弃运行。")
            sys.exit(1)

    # 3. 运行目标命令
    print(f"\n[运行] {' '.join(command)}")
    print("=" * 60)

    try:
        process = subprocess.Popen(command)
        process.wait()
        print(f"\n[完成] 命令退出码: {process.returncode}")
    except KeyboardInterrupt:
        print("\n[中断] 用户取消")
        process.terminate()
        process.wait()
    except Exception as e:
        print(f"\n[错误] {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
