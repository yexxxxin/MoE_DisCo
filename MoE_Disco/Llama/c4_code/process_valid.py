import os
import torch
from datasets import load_dataset
from transformers import AutoTokenizer


def preprocess_function(examples, tokenizer):
    # 过滤空文本+清理特殊字符
    texts = []
    for text in examples.get("text", []):
        stripped_text = text.strip().replace("\x00", "").replace("\n", " ")
        if len(stripped_text) > 0:
            texts.append(stripped_text)

    # 分词（截断到512，不提前padding）
    outputs = tokenizer(
        texts,
        truncation=True,
        max_length=1024,
        add_special_tokens=True,
        padding=False,
        return_overflowing_tokens=False,
    )

    # 兜底：空input_ids替换为pad_token_id
    outputs["input_ids"] = [ids if len(ids) > 0 else [tokenizer.pad_token_id] for ids in outputs["input_ids"]]
    outputs["attention_mask"] = [mask if len(mask) > 0 else [1] for mask in outputs["attention_mask"]]

    return outputs


if __name__ == "__main__":
    model_dir = "/workspace/llama/llama-moe-3.5b/weight/weight1/weight2"
    output_dir = "/workspace/llama/c4_code_1/processed_c4_valid"
    os.makedirs(output_dir, exist_ok=True)

    # 1. 加载分词器并配置
    tokenizer = AutoTokenizer.from_pretrained(
        model_dir,
        trust_remote_code=True,
        local_files_only=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    tokenizer.truncation_side = "right"

    # 2. 加载C4数据集（指定缓存）
    c4_path = "/workspace/en_train/en_train/c4-validation.00000-of-00008.json.gz"
    dataset = load_dataset(
        "json",
        data_files={"train": c4_path},
        split="train",
    )
    print(f"原始样本数：{len(dataset)}")


    # 3. 过滤空文本/短文本/清理冗余字段
    def filter_and_clean(example):
        if len(example["text"].strip()) == 0 or len(example["text"].split()) < 10:
            return False
        example = {"text": example["text"]}
        return True


    dataset = dataset.filter(
        filter_and_clean,
        num_proc=8,
        desc="过滤空文本/短文本/清理冗余字段"
    )
    print(f"过滤后样本数：{len(dataset)}")



    # 4. 分词处理（5万样本，可适当调大batch_size加速）
    print("开始分词与编码 ...")
    tokenized_dataset = dataset.map(
        lambda examples: preprocess_function(examples, tokenizer),
        batched=True,
        batch_size=16,  # 5万样本可增大batch_size到2000
        num_proc=8,
        remove_columns=dataset.column_names,
        desc="C4数据集分词（5万样本）"
    )


    # 5. 最终校验：过滤空input_ids
    def filter_empty_ids(example):
        return len(example["input_ids"]) > 0


    tokenized_dataset = tokenized_dataset.filter(
        filter_empty_ids,
        num_proc=8,
        desc="过滤空input_ids样本"
    )
    print(f"最终有效样本数：{len(tokenized_dataset)}")

    tokenized_dataset.save_to_disk(output_dir)
    print(f"处理完成！5万样本已保存至: {output_dir}")