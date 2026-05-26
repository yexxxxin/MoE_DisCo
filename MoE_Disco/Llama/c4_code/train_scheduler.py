import os
import time
import subprocess
import multiprocessing as mp
import pynvml

# -----------------------------
# 初始化 NVML（只做一次）
# -----------------------------
def init_nvml():
    try:
        pynvml.nvmlInit()
    except:
        raise RuntimeError("NVML 初始化失败，请确认 Docker/容器正确挂载了 GPU。")

# -----------------------------
# 获取可用 GPU（剩余显存大于阈值，并排除特定 GPU）
# -----------------------------
def get_free_gpus(min_free_memory=5000):
    exclude_gpus = [4,5,6,7]
    free_gpus = []
    try:
        for i in range(pynvml.nvmlDeviceGetCount()):
            if i in exclude_gpus:
                continue
            handle = pynvml.nvmlDeviceGetHandleByIndex(i)
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            free_MB = mem.free / 1024 / 1024
            if free_MB > min_free_memory:
                free_gpus.append(i)
    except Exception as e:
        print(f"获取GPU信息失败：{e}")
    return free_gpus

# -----------------------------
# 训练单个专家（使用 subprocess 捕获日志）
# -----------------------------
def train_one_expert_subprocess(expert_idx, gpu_id):
    log_dir = "./llama/c4_code_1/logs_1"
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f"expert_{expert_idx}.log")
    with open(log_path, "w") as log_file:
        print(f"\n=== Expert {expert_idx} 在 GPU {gpu_id} 上启动，日志写入 {log_path} ===\n")
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        process = subprocess.Popen(
            ["python3", "./llama/c4_code_1/train_c4_single.py", str(expert_idx)],
            stdout=log_file,
            stderr=log_file,
            env=env
        )
        ret = process.wait()

    if ret != 0:
        print(f"❌ Expert {expert_idx} ERROR（返回码={ret}）→ 看日志 {log_path}")
    else:
        print(f"✔️ Expert {expert_idx} 训练结束（日志在 {log_path}）")

# -----------------------------
# 调度器
# -----------------------------
def run_scheduler(num_experts=4, max_parallel_gpus=4, min_free_memory=5000):
    init_nvml()
    total_gpus = pynvml.nvmlDeviceGetCount()

    print(f"显存占用 < {min_free_memory} MB 视为可用")
    print(f"最多并行 {max_parallel_gpus} 个专家任务\n")

    expert_tasks = list(range(num_experts))
    running_processes = []
    gpu_in_use = set()  # 当前被占用的 GPU

    while expert_tasks or running_processes:
        # 清理已结束进程
        new_running = []
        for p, gpu_id in running_processes:
            if p.is_alive():
                new_running.append((p, gpu_id))
            else:
                # 子进程结束 → 释放 GPU
                gpu_in_use.remove(gpu_id)
        running_processes = new_running

        # 分配新任务
        free_gpus = [g for g in get_free_gpus(min_free_memory=min_free_memory) if g not in gpu_in_use]

        while expert_tasks and free_gpus and len(running_processes) < max_parallel_gpus:
            expert_idx = expert_tasks.pop(0)
            gpu_id = free_gpus.pop(0)
            gpu_in_use.add(gpu_id)

            p = mp.Process(target=train_one_expert_subprocess, args=(expert_idx, gpu_id))
            p.start()
            running_processes.append((p, gpu_id))

        time.sleep(5)  # 每 5 秒检查一次

    print("\n=== 所有专家训练完成 ===")

# -----------------------------
# 主入口
# -----------------------------
if __name__ == "__main__":
    run_scheduler(num_experts=4, max_parallel_gpus=4)
