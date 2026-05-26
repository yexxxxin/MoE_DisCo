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
# 监测 GPU 显存占用情况
# -----------------------------
def get_free_gpus(min_free_memory=5000):
    """返回显存占用低于 min_free_memory MB 的 GPU 列表，并排除 GPU 5"""

    free_gpus = []
    try:
        excluded_gpus = {4,5,6,7}
        for i in range(pynvml.nvmlDeviceGetCount()):
            if i in excluded_gpus:
                continue
            handle = pynvml.nvmlDeviceGetHandleByIndex(i)
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            free_MB = mem.free / 1024 / 1024  # 剩余显存（MB）
            if free_MB > min_free_memory:
                free_gpus.append(i)
    except Exception as e:
        print(f"获取GPU信息失败：{e}")
    return free_gpus


# -----------------------------
# 运行单个专家（使用 subprocess 捕获日志）
# -----------------------------
def train_one_expert_subprocess(expert_idx, gpu_id):

    log_dir = "./llama/open_code/logs"
    os.makedirs(log_dir, exist_ok=True)

    log_path = os.path.join(log_dir, f"expert_{expert_idx}.log")
    log_file = open(log_path, "w")

    print(f"\n=== Expert {expert_idx} 在 GPU {gpu_id} 上启动，日志写入 {log_path} ===\n")

    # 环境变量只作用于子进程
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    # 启动训练脚本
    process = subprocess.Popen(
    ["python3", "./llama/open_code/train_open_single.py", str(expert_idx)],
    stdout=log_file,
    stderr=log_file,
    env=env
    )

    ret = process.wait()

    print(f"→ Expert {expert_idx} returncode = {ret}")
    log_file.close()

    if ret != 0:
       print(f"❌ Expert {expert_idx} ERROR（返回码={ret}）→ 看日志 {log_path}")
    else:
       print(f"✔️ Expert {expert_idx} 训练结束（日志在 {log_path}）")


# -----------------------------
# 调度器
# -----------------------------
def run_scheduler(num_experts=4, max_parallel_gpus=4):

    init_nvml()

    total_gpus = pynvml.nvmlDeviceGetCount()
    print(f"系统检测到共有 {total_gpus} 张 GPU, 不使用 GPU 5")
    print(f"显存占用 < 5000 MB 视为可用")
    print(f"最多并行 {max_parallel_gpus} 个专家任务\n")

    expert_tasks = [0,1,2,3]
    running_processes = []

    while expert_tasks or running_processes:

        running_processes = [p for p in running_processes if p.is_alive()]

        # 如果还能开新任务 → 查 GPU
        if len(running_processes) < max_parallel_gpus:
            free_gpus = get_free_gpus()
        else:
            free_gpus = []

        # 分配任务
        while expert_tasks and free_gpus and len(running_processes) < max_parallel_gpus:
            expert_idx = expert_tasks.pop(0)
            gpu_id = free_gpus.pop(0)

            p = mp.Process(target=train_one_expert_subprocess, args=(expert_idx, gpu_id))
            p.start()
            running_processes.append(p)

        time.sleep(5)

    print("\n=== 所有专家训练完成 ===")


if __name__ == "__main__":
    run_scheduler(num_experts=4, max_parallel_gpus=4)
