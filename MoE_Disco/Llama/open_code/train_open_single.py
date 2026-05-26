import os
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


def run(expert_idx):
    seed = 42
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    model_dir = "/workspace/llama/llama-moe-3.5b/weight/weight1/weight2"
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    # 新增：设置 pad_token（用 eos_token 替代，Qwen 推荐写法）
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 根据expert_idx设置不同的训练轮数
    num_epochs = 5 if expert_idx == 0 else 10

    base_training_args = {
        "overwrite_output_dir": True,
        "remove_unused_columns": True,
        "seed": 42,
        "num_train_epochs": num_epochs,  # 动态设置训练轮数
        "per_device_train_batch_size": 4,
        "gradient_accumulation_steps": 4,
        "learning_rate": 1e-4,
        "weight_decay": 0.00,
        "lr_scheduler_type": "constant",
        "warmup_ratio": 0.0,
        "bf16": True,
        "logging_steps": 10,
        "save_steps": 1000000,
        "save_total_limit": 1,
        "fp16": False,
        "report_to": "none",
    }

    config = AutoConfig.from_pretrained(model_dir, trust_remote_code=True)
    config.num_experts = 1
    config.num_selects = 1
    config.size_experts = [
        [1376],
        [1376],
        [1376],
        [1376],
        [1376],
        [1376],
        [1376],
        [1376],
        [1376],
        [1376],
        [1376],
        [1376],
        [1376],
        [1376],
        [1376],
        [1376],
        [1376],
        [1376],
        [1376],
        [1376],
        [1376],
        [1376],
        [1376],
        [1376],
        [1376],
        [1376],
        [1376],
        [1376],
        [1376],
        [1376],
        [1376],
        [1376],
    ]
    config.intermediate_size = 1376

    model = AutoModelForCausalLM.from_config(
        config=config,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    )

    file_path = f"./llama/open_code/clusterDataSample_open/cluster_{expert_idx}_dataset.json"
    dataset = load_dataset("json", data_files=file_path, split="train")

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    output_dir = f"./llama/open_code/sample_checkpoint_open/llama_moe-expert_{expert_idx}"

    training_args = TrainingArguments(output_dir=output_dir, **base_training_args)

    # 打印训练配置，方便确认
    print(f"开始训练 expert_{expert_idx}，训练轮数: {num_epochs}")

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )

    trainer.train()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)


if __name__ == "__main__":
    import sys

    expert_idx = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    run(expert_idx)