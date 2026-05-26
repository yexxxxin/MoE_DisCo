import os
import torch
from datasets import load_dataset, concatenate_datasets
from transformers import AutoTokenizer


def preprocess_function(examples, tokenizer):  # 新增tokenizer参数（避免全局变量）
    # 第一步：过滤空文本（纯空白/空字符串）
    texts = []
    valid_indices = []  # 记录有效样本的索引
    for idx, text in enumerate(examples["text"]):
        stripped_text = text.strip()
        if len(stripped_text) > 0:  # 仅保留非空文本
            texts.append(stripped_text)
            valid_indices.append(idx)

    # 第二步：分词（仅处理有效文本）
    outputs = tokenizer(
        texts,
        truncation=True,
        max_length=1024,
        add_special_tokens=True,
        padding=False
    )

    # 第三步：兜底——确保无空input_ids（极端情况防护）
    outputs["input_ids"] = [ids if len(ids) > 0 else [tokenizer.pad_token_id] for ids in outputs["input_ids"]]
    outputs["attention_mask"] = [mask if len(mask) > 0 else [1] for mask in outputs["attention_mask"]]

    # 关键：只返回有效样本的特征（保证和原始batch的索引对齐）
    filtered_outputs = {k: [v[i] for i in range(len(v))] for k, v in outputs.items()}
    return filtered_outputs


if __name__ == "__main__":
    model_dir = "/workspace/weights/Qwen/weight1"
    output_dir = "/workspace/processed_wikitext_valid_1024"  # 改个名字区分合并后的验证集

    # 1. 加载分词器 + 必须设置pad_token（兜底逻辑依赖）
    tokenizer = AutoTokenizer.from_pretrained(
        model_dir,
        trust_remote_code=True,
        local_files_only=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token  # 核心：设置pad_token

    # 2. 加载验证集+测试集的parquet文件（重点修改处）
    # 请确认：测试集的parquet文件路径是否正确（通常是 test-00000-of-00001.parquet）
    wikitext_paths = {
        "valid": "/workspace/wikitext2/validation-00000-of-00001.parquet",
    }

    # 分别加载验证集和测试集
    dataset_valid = load_dataset("parquet", data_files=wikitext_paths, split="valid")

    print(f"原始验证集样本数：{len(dataset_valid)}")


    # 3. 预处理前：全局过滤空文本（第一道防线）
    def filter_empty_text(example):
        return len(example["text"].strip()) > 0


    dataset_valid = dataset_valid.shuffle(seed=42)

    # 5. 分词处理（传入tokenizer，避免全局变量）
    print("开始分词与编码 ...")
    tokenized_dataset = dataset_valid.map(
        lambda examples: preprocess_function(examples, tokenizer),  # 传入tokenizer
        batched=True,
        num_proc=1,
        remove_columns=["text"],
        desc="分词并过滤空样本"  # 显示进度
    )


    # 6. 最终校验：过滤分词后仍为空的样本（第二道防线）
    def filter_empty_ids(example):
        return len(example["input_ids"]) > 0


    tokenized_dataset = tokenized_dataset.filter(filter_empty_ids)
    print(f"最终有效样本数：{len(tokenized_dataset)}")

    # 7. 保存数据
    tokenized_dataset.save_to_disk(output_dir)
    print(f"处理完成！合并后的验证集已保存至: {output_dir}")