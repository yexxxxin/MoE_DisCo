import json
import random
import os
import numpy as np

# 设置环境变量
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

from safetensors.torch import load_file
import torch
from sklearn.cluster import KMeans
from torch.utils.data import DataLoader
from datasets import load_from_disk
from transformers import (
    AutoTokenizer,
    AutoConfig,
    AutoModelForCausalLM,
    DataCollatorForLanguageModeling
)


def filter_short_text_samples(dataset, tokenizer):
    """聚类前过滤低质量样本（短文本/无意义文本）"""
    filtered = []
    for sample in dataset:
        try:
            text = tokenizer.decode(sample["input_ids"], skip_special_tokens=True).strip()
            if len(text) > 20 and not text.startswith("=" * 10):
                filtered.append(sample)
        except Exception as e:
            print(f"样本解码失败，跳过: {e}")
            continue
    print(f"低质量样本过滤完成：原 {len(dataset)} 条 → 保留 {len(filtered)} 条")
    return filtered


def cluster_dataset_qwen(dataset, model, tokenizer, num_clusters, batch_size=8):
    """
    对数据集进行KMeans聚类，并按最小簇大小平衡各簇（下采样）
    """
    print("=" * 50)
    print("开始执行Qwen数据集聚类（过滤短文本 + 平衡簇）...")
    print("=" * 50)

    dataset = filter_short_text_samples(dataset, tokenizer)
    total_samples = len(dataset)

    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collator)

    model.eval()
    model.to("cuda")
    unk_token_id = tokenizer.unk_token_id if tokenizer.unk_token_id is not None else -100
    pad_token_id = tokenizer.pad_token_id

    embeddings = []
    for i, batch in enumerate(dataloader):
        input_ids = batch["input_ids"].to("cuda")
        with torch.no_grad():
            input_embeds = model.model.embed_tokens(input_ids)
            mask = (input_ids != unk_token_id) & (input_ids != pad_token_id)
            mask = mask.unsqueeze(-1).expand(input_embeds.size())
            sum_embed = torch.sum(input_embeds * mask, dim=1)
            sum_mask = torch.clamp(mask.sum(1), min=1e-9)
            mean_embed = sum_embed / sum_mask
            embeddings.append(mean_embed.to('cpu'))

        del input_embeds, mean_embed, input_ids, batch
        torch.cuda.empty_cache()

        if i % 100 == 0 and i > 0:
            processed = i * batch_size
            progress = processed / total_samples * 100
            print(f"[聚类进度] 已处理 {i} 批次 | 累计 {processed} 样本 | 进度 {progress:.2f}%")

    embeddings = torch.cat(embeddings, dim=0).float().numpy()
    print(f"\n开始KMeans聚类：{len(embeddings)} 样本 → {num_clusters} 个簇")

    kmeans = KMeans(n_clusters=num_clusters, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(embeddings)

    grouped_samples = {i: [] for i in range(num_clusters)}
    for idx, label in enumerate(cluster_labels):
        grouped_samples[label].append(dataset[idx])

    # ===== 平衡簇：按最小簇大小下采样 =====
    min_size = min(len(samples) for samples in grouped_samples.values())
    print(f"\n开始平衡簇：所有簇将下采样至 {min_size} 条样本")

    balanced_datasets = {}
    total_balanced = 0
    for cid, samples in grouped_samples.items():
        if len(samples) > min_size:
            sampled = random.sample(samples, min_size)
        else:
            sampled = samples
        balanced_datasets[cid] = sampled
        total_balanced += len(sampled)
        print(f"  簇 {cid}: {len(samples)} → {len(sampled)} 条")

    print(f"\n平衡完成：总样本数 = {total_balanced}（原 {total_samples}）")
    return balanced_datasets


def save_datasets(clustered_datasets, output_dir, merged_path):
    """保存聚类后的各簇数据集和合并后的总数据集"""
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.dirname(merged_path), exist_ok=True)

    merged_dataset = []
    print("\n" + "=" * 50)
    print("开始保存聚类数据集（平衡后）...")
    print("=" * 50)

    for cid, samples in clustered_datasets.items():
        save_path = os.path.join(output_dir, f"cluster_{cid}_dataset.json")
        serializable_samples = [dict(item) for item in samples]
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(serializable_samples, f, ensure_ascii=False, indent=2)
        print(f"  簇 {cid} 已保存：{save_path}（{len(samples)} 条）")
        merged_dataset.extend(serializable_samples)

    with open(merged_path, "w", encoding="utf-8") as f:
        json.dump(merged_dataset, f, ensure_ascii=False, indent=2)

    print(f"\n合并数据集保存完成：")
    print(f"  保存路径：{merged_path}")
    print(f"  合并后总样本数：{len(merged_dataset)} 条")
    print("=" * 50)


if __name__ == "__main__":
    # 配置路径
    model_path = "/workspace/weights/Qwen/weight1"
    output_cluster_dir = "./open_code/clusterDataSample_open_huge"
    output_merged_path = "./open_code/MergeDataSample_open_huge/merged_balanced_dataset.json"

    # 加载 tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    print("Tokenizer加载完成")

    # 加载模型（仅用 embedding）
    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_config(
        config,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    )
    print("模型配置加载完成，开始加载权重分片...")

    # 加载分片权重（safetensors）
    merged_state_dict = {}
    num_shards = 8
    for i in range(1, num_shards + 1):
        shard_path = f"{model_path}/model-{'%05d' % i}-of-{'%05d' % num_shards}.safetensors"
        if not os.path.exists(shard_path):
            raise FileNotFoundError(f"权重分片不存在：{shard_path}")
        print(f"  加载分片 {i}/{num_shards}: {shard_path}")
        shard_state_dict = load_file(shard_path, device="cpu")
        merged_state_dict.update(shard_state_dict)

    # 仅加载 embedding 权重
    embedding_keys = [k for k in merged_state_dict.keys() if "embed_tokens" in k or "lm_head.weight" in k]
    new_state_dict = {k: merged_state_dict[k] for k in embedding_keys}
    model.load_state_dict(new_state_dict, strict=False)
    print("模型权重加载完成（仅embedding层）")

    # 加载数据集
    dataset_path = "./open_code/processed_open_huge"
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"数据集路径不存在：{dataset_path}")
    dataset = load_from_disk(dataset_path)
    print(f"原始数据集加载完成：{len(dataset)} 条样本")

    # 执行聚类 + 平衡
    clustered_datasets = cluster_dataset_qwen(
        dataset=dataset,
        model=model,
        tokenizer=tokenizer,
        num_clusters=4,
        batch_size=16,
    )

    # 保存结果
    save_datasets(
        clustered_datasets=clustered_datasets,
        output_dir=output_cluster_dir,
        merged_path=output_merged_path,
    )

    print("\n所有流程执行完成！数据已按最小簇大小平衡并保存！")