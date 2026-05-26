import torch
import random
import numpy as np
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoConfig,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

# =========================
# 不同 expert 对应的 epoch
# =========================
EXPERT_LR_MAP = {
    0: 2e-4,
    1: 1e-4,
    2: 1e-4,
    3: 2e-4,
}
EXPERT_EPOCH_MAP = {
    0: 5,
    1: 8,
    2: 5,
    3: 5,
}

def run(expert_idx: int):
    # -------------------------
    # 固定随机种子
    # -------------------------
    seed = 42
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    # -------------------------
    # 模型 & tokenizer
    # -------------------------
    model_dir = "/workspace/weights/Qwen/weight1"
    tokenizer = AutoTokenizer.from_pretrained(
        model_dir,
        trust_remote_code=True,
    )

    # -------------------------
    # TrainingArguments（核心改动在这里）
    # -------------------------
    base_training_args = {
        "overwrite_output_dir": True,
        "seed": seed,
        "num_train_epochs": EXPERT_EPOCH_MAP.get(expert_idx, 3),
        "per_device_train_batch_size": 4,
        "gradient_accumulation_steps": 4,
        "learning_rate":EXPERT_LR_MAP.get(expert_idx, 1e-4),
        "weight_decay": 0.0,
        "lr_scheduler_type": "constant",
        "warmup_ratio": 0.0,
        "bf16": True,
        "fp16": False,
        "logging_steps": 10,
        "save_steps": 1000,
        "save_total_limit": 2,
        "report_to": "none",
    }

    # -------------------------
    # 构造单专家 MoE 配置
    # -------------------------
    config = AutoConfig.from_pretrained(
        model_dir,
        trust_remote_code=True,
    )
    config.num_experts = 1
    config.num_experts_per_tok = 1

    model = AutoModelForCausalLM.from_config(
        config=config,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    )

    # -------------------------
    # 数据集
    # -------------------------
    file_path = f"./open_code/clusterDataSample_open_huge/cluster_{expert_idx}_dataset.json"
    dataset = load_dataset(
        "json",
        data_files=file_path,
        split="train",
    )

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )

    # -------------------------
    # 输出路径
    # -------------------------
    output_dir = f"./open_code/sample_checkpoint_open_huge/qwen1.5moe-expert_{expert_idx}"

    training_args = TrainingArguments(
        output_dir=output_dir,
        **base_training_args,
    )

    # -------------------------
    # Trainer
    # -------------------------
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )

    # -------------------------
    # 训练 & 保存
    # -------------------------
    trainer.train()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)


if __name__ == "__main__":
    import sys
    expert_idx = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    run(expert_idx)
