import os
import time
import subprocess
import pynvml


# -----------------------------
# 初始化 NVML（只做一次）
# -----------------------------
def init_nvml():
    try:
        pynvml.nvmlInit()
    except Exception as e:
        raise RuntimeError(f"NVML 初始化失败：{e}\n请确认 Docker/容器正确挂载了 GPU。")


# -----------------------------
# 监测 GPU 显存占用情况
# -----------------------------
def get_free_gpus(min_free_memory=5000):
    """返回剩余显存 > min_free_memory MB 的 GPU 列表，并排除 GPU 5"""
    free_gpus = []
    try:
        excluded_gpus = {1, 2, 4, 5}
        for i in range(pynvml.nvmlDeviceGetCount()):
            if i in excluded_gpus:  # 不使用 GPU 5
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
    # ===== 核心优化：提前创建日志目录（无论脚本是否存在）=====
    log_dir = "./logs_wiki"
    os.makedirs(log_dir, exist_ok=True)  # 提前创建日志目录，确保所有日志都能写入

    # 校验脚本是否存在
    script_path = "/workspace/wiki_code/train_wiki_single.py"
    if not os.path.exists(script_path):
        log_path = f"{log_dir}/expert_{expert_idx}_error.log"
        print(f"❌ Expert {expert_idx}：训练脚本 {script_path} 不存在！日志写入 {log_path}")
        # 日志文件会自动创建（open + w 模式，不存在则新建）
        with open(log_path, "w") as f:
            f.write(f"Error: 脚本 {script_path} 不存在\n当前时间：{time.strftime('%Y-%m-%d %H:%M:%S')}")
        return expert_idx, gpu_id, None, log_path

    # 正常训练日志路径（文件不存在则自动创建）
    log_path = f"{log_dir}/expert_{expert_idx}.log"

    print(f"\n=== Expert {expert_idx} 在 GPU {gpu_id} 上启动，日志写入 {log_path} ===\n")

    # 环境变量只作用于子进程
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    # 启动训练脚本（with open 会自动创建 log_path 文件，无需手动创建）
    with open(log_path, "w", encoding="utf-8") as log_file:
        # 先写入启动信息，方便排查
        log_file.write(f"=== Expert {expert_idx} 启动 ===\n")
        log_file.write(f"GPU ID: {gpu_id}\n")
        log_file.write(f"脚本路径: {script_path}\n")
        log_file.write(f"启动时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        log_file.write("=" * 50 + "\n\n")

        process = subprocess.Popen(
            ["python3", script_path, str(expert_idx)],
            stdout=log_file,
            stderr=subprocess.STDOUT,  # 合并标准错误到日志
            env=env,
            encoding="utf-8"
        )

    return expert_idx, gpu_id, process, log_path


# -----------------------------
# 调度器
# -----------------------------
def run_scheduler(num_experts=4, max_parallel_gpus=4, min_free_memory=5000):
    init_nvml()
    occupied_gpus = set()  # 记录已占用的GPU
    running_processes = []  # 格式：(expert_idx, gpu_id, process, log_path)
    expert_tasks = list(range(num_experts))

    try:
        total_gpus = pynvml.nvmlDeviceGetCount()
        print(f"===== 调度器初始化 =====")
        print(f"系统检测到共有 {total_gpus} 张 GPU（排除 GPU 5）")
        print(f"剩余显存 > {min_free_memory} MB 视为可用")
        print(f"最多并行 {max_parallel_gpus} 个专家任务")
        print(f"待训练专家数：{num_experts}\n")

        while expert_tasks or running_processes:
            # 1. 清理已结束的进程，释放GPU
            new_running = []
            for item in running_processes:
                expert_idx, gpu_id, process, log_path = item
                if process is None:
                    # 脚本不存在，直接标记为结束
                    occupied_gpus.discard(gpu_id)
                    continue
                ret = process.poll()
                if ret is not None:
                    # 进程已结束，写入结束日志
                    with open(log_path, "a", encoding="utf-8") as f:
                        f.write(f"\n\n=== Expert {expert_idx} 结束 ===\n")
                        f.write(f"返回码: {ret}\n")
                        f.write(f"结束时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                    # 释放GPU
                    occupied_gpus.remove(gpu_id)
                    if ret != 0:
                        print(f"❌ Expert {expert_idx} 失败（返回码={ret}）→ 日志：{log_path}")
                    else:
                        print(f"✅ Expert {expert_idx} 完成 → 日志：{log_path}")
                else:
                    # 进程仍在运行
                    new_running.append(item)
            running_processes = new_running

            # 2. 查找可用GPU（未占用+显存充足）
            free_gpus = []
            if len(running_processes) < max_parallel_gpus:
                free_gpus = [g for g in get_free_gpus(min_free_memory) if g not in occupied_gpus]

            # 3. 分配新任务
            while expert_tasks and free_gpus and len(running_processes) < max_parallel_gpus:
                expert_idx = expert_tasks.pop(0)
                gpu_id = free_gpus.pop(0)
                occupied_gpus.add(gpu_id)
                # 启动任务
                task = train_one_expert_subprocess(expert_idx, gpu_id)
                running_processes.append(task)

            # 4. 等待5秒后再次检查
            if expert_tasks or running_processes:
                time.sleep(5)

    finally:
        # 释放NVML资源
        pynvml.nvmlShutdown()
        print("\n===== 调度器结束 =====")
        print("NVML 资源已释放")

    print("\n=== 所有专家训练任务已处理完成 ===")


if __name__ == "__main__":
    # 可调整参数：专家数、最大并行数、显存阈值
    run_scheduler(
        num_experts=4,
        max_parallel_gpus=4,
        min_free_memory=8000  # 建议设置为模型所需显存（如8G）
    )