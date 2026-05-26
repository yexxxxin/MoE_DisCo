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

    model_dir = "/workspace/weights/Qwen/weight1"
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)

    base_training_args = {
        "overwrite_output_dir": True,
        "seed": 42,
        "num_train_epochs": 10,
        "per_device_train_batch_size": 4,
        "gradient_accumulation_steps": 4,
        "learning_rate": 1e-4,
        "weight_decay": 0.00,
        "lr_scheduler_type": "constant",
        "warmup_ratio": 0.0,
        "bf16": True,
        "logging_steps": 10,
        "save_steps": 1000,
        "save_total_limit": 2,
        "fp16": False,
        "report_to": "none",
    }

    config = AutoConfig.from_pretrained(model_dir, trust_remote_code=True)
    config.num_experts = 1
    config.num_experts_per_tok = 1

    model = AutoModelForCausalLM.from_config(
        config=config,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    )

    file_path = f"./clusterDataSample_wiki_1024/cluster_{expert_idx}_dataset.json"
    dataset = load_dataset("json", data_files=file_path, split="train")
    def filter_empty(examples):
        if "text" in examples:
            return [len(t.strip()) > 0 for t in examples["text"]]
        elif "input_ids" in examples:
            return [len(ids) > 0 for ids in examples["input_ids"]]
        return [False]*len(examples)
    dataset = dataset.filter(filter_empty, batched=True)
    print(f"过滤空样本后：{len(dataset)} 条")
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    output_dir = f"/workspace/sample_checkpoint_wiki_2/qwen1.5moe-expert_{expert_idx}"

    training_args = TrainingArguments(output_dir=output_dir, **base_training_args)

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
