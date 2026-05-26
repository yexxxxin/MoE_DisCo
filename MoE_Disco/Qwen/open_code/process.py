import os
import torch
from datasets import load_dataset, concatenate_datasets
from transformers import AutoTokenizer

# ===================== 配置项（根据你的环境调整） =====================
MODEL_DIR = "/workspace/weights/Qwen/weight1"
OUTPUT_DIR = "/workspace/open_code/processed_open_huge"
# 多arrow文件路径（自动匹配train*.arrow）
DATA_DIR = "/workspace/open_code/openwebtext"
TRAIN_FILES = [f for f in os.listdir(DATA_DIR) if f.startswith("train") and f.endswith(".arrow")]
TRAIN_PATHS = [os.path.join(DATA_DIR, f) for f in TRAIN_FILES]

# 并行进程数（建议设为CPU核心数，如8/16）
NUM_PROC = 8
# 分词最大长度
MAX_LENGTH = 1024
# =====================================================================

def preprocess_function(examples, tokenizer):
    """保留你的核心预处理逻辑，适配批量处理"""
    # 第一步：过滤空文本（纯空白/空字符串）
    texts = []
    for text in examples["text"]:
        stripped_text = text.strip()
        texts.append(stripped_text if len(stripped_text) > 0 else "")
    
    # 第二步：分词（仅处理非空文本）
    outputs = tokenizer(
        texts,
        truncation=True,
        max_length=MAX_LENGTH,
        add_special_tokens=True,
        padding=False,

    )
    
    # 第三步：兜底——确保无空input_ids（极端情况防护）
    outputs["input_ids"] = [ids if len(ids) > 0 else [tokenizer.pad_token_id] for ids in outputs["input_ids"]]
    outputs["attention_mask"] = [mask if len(mask) > 0 else [1] for mask in outputs["attention_mask"]]
    
    return outputs

def filter_empty_text(example):
    """全局过滤空文本（第一道防线）"""
    return len(example["text"].strip()) > 0

def filter_empty_ids(example):
    """过滤分词后仍为空的样本（第二道防线）"""
    return len(example["input_ids"]) > 0

if __name__ == "__main__":
    # 1. 加载分词器 + 设置pad_token（核心依赖）
    print("加载分词器...")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_DIR,
        trust_remote_code=True,
        local_files_only=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    print(f"分词器加载完成，pad_token: {tokenizer.pad_token} (id: {tokenizer.pad_token_id})")

    # 2. 批量加载多个arrow文件（内存友好：流式加载）
    print(f"\n发现训练文件：{TRAIN_FILES}")
    dataset_list = []
    for file_path in TRAIN_PATHS:
        print(f"加载文件：{file_path}")
        ds = load_dataset(
            "arrow",
            data_files={"train": file_path},
            split="train",
            # 关键：流式加载，避免一次性读入内存
            streaming=False,
            # 缓存关闭（大文件重复加载浪费空间）
            cache_dir=None
        )
        dataset_list.append(ds)
    
    # 合并多个数据集（按需：也可以分文件处理后再合并）
    dataset = concatenate_datasets(dataset_list)
    print(f"\n原始总样本数：{len(dataset)}")

    # 3. 全局过滤空文本（多进程加速）
    print("\n第一步：过滤空文本...")
    dataset = dataset.filter(
        filter_empty_text,
        num_proc=NUM_PROC,
        desc="过滤空文本样本"
    )
    print(f"过滤空文本后样本数：{len(dataset)}")

    # 4. 分词处理（多进程+批量）
    print("\n第二步：分词编码...")
    tokenized_dataset = dataset.map(
        lambda examples: preprocess_function(examples, tokenizer),
        batched=True,
        batch_size=1000,  # 分块处理，避免内存溢出（可根据显存调整）
        num_proc=NUM_PROC,
        remove_columns=["text"],
        desc="分词并添加兜底逻辑"
    )

    # 5. 最终校验：过滤分词后空样本
    print("\n第三步：最终过滤空input_ids...")
    tokenized_dataset = tokenized_dataset.filter(
        filter_empty_ids,
        num_proc=NUM_PROC,
        desc="最终过滤无效样本"
    )
    print(f"最终有效样本数：{len(tokenized_dataset)}")

    # 6. 保存数据（支持分片，避免单个大文件）
    print(f"\n保存处理后的数据到：{OUTPUT_DIR}")
    # 可选：分片保存（如每100w样本一个分片）
    tokenized_dataset.save_to_disk(
        OUTPUT_DIR
    )
