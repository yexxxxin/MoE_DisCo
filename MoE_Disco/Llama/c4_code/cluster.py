import json
import torch
import random
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
from safetensors.torch import load_file
import numpy as np
from sklearn.cluster import KMeans
from torch.utils.data import DataLoader
from datasets import load_from_disk
from transformers import (
    AutoTokenizer,
    AutoConfig,
    AutoModelForCausalLM,
    DataCollatorForLanguageModeling
)

os.environ["CUDA_VISIBLE_DEVICES"] = "1"

# =================== 聚类函数 ===================
def cluster_dataset_qwen(dataset, model, tokenizer, num_clusters, batch_size=8):
    print("Start clustering Qwen dataset...")

    embeddings = []

    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collator)

    model.eval()
    model.to("cuda")

    for i, batch in enumerate(dataloader):
        input_ids = batch["input_ids"].to("cuda")
        with torch.no_grad():
            input_embeds = model.model.embed_tokens(input_ids)  # [B, L, D]
            mean_embed = input_embeds.mean(dim=1)  # [B, D]
            embeddings.append(mean_embed.to('cpu'))
        del input_embeds, mean_embed, input_ids, batch
        torch.cuda.empty_cache()

        if i % 100 == 0:
            print(f"[Qwen] Processed {i} batches...")

    embeddings = torch.cat(embeddings, dim=0).float().numpy()
    print(f"Clustering {len(embeddings)} samples into {num_clusters} clusters...")

    kmeans = KMeans(n_clusters=num_clusters, random_state=42)
    cluster_labels = kmeans.fit_predict(embeddings)

    grouped_samples = {i: [] for i in range(num_clusters)}
    for idx, label in enumerate(cluster_labels):
        grouped_samples[label].append(dataset[idx])
    print("[Qwen] Labeling done.")

    # ===== 新增：按最小簇大小平衡所有簇 =====
    min_size = min(len(samples) for samples in grouped_samples.values())
    print(f"All clusters will be balanced to size: {min_size}")

    balanced_datasets = {}
    for cid, samples in grouped_samples.items():
        if len(samples) > min_size:
            # 随机采样 min_size 个样本（可复现需设 seed）
            balanced_samples = random.sample(samples, min_size)
        else:
            balanced_samples = samples  # 理论上不会发生
        balanced_datasets[cid] = balanced_samples
        print(f"Cluster {cid} balanced from {len(samples)} to {len(balanced_samples)}")

    return balanced_datasets

# =================== 保存函数 ===================
def save_datasets(balanced_datasets, output_dir, merged_path):
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.dirname(merged_path), exist_ok=True)

    merged_dataset = []
    for cid, samples in balanced_datasets.items():
        save_path = os.path.join(output_dir, f"cluster_{cid}_dataset.json")
        serializable = []
        for item in samples:
            example = {k: (v.tolist() if isinstance(v, torch.Tensor) else v) for k, v in item.items()}
            serializable.append(example)
        with open(save_path, "w") as f:
            json.dump(serializable, f)
        print(f"Saved cluster {cid} to {save_path}")
        merged_dataset.extend(serializable)

    with open(merged_path, "w") as f:
        json.dump(merged_dataset, f)
    print(f"Saved merged dataset with {len(merged_dataset)} samples to {merged_path}")

# =================== 主流程 ===================
if __name__ == "__main__":
    model_path = "/workspace/llama/llama-moe-3.5b/weight/weight1/weight2"
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
       tokenizer.pad_token = tokenizer.eos_token
    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_config(
        config,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    )

    # 加载分片权重
    merged_state_dict = {}
    num_shards = 2
    for i in range(1, num_shards + 1):
       shard_path = f"{model_path}/pytorch_model-{'%05d' % i}-of-{'%05d' % num_shards}.bin"
       print(f"Loading shard {i}: {shard_path}")
       shard_state_dict = torch.load(shard_path, map_location="cpu")
       merged_state_dict.update(shard_state_dict)

    # 仅加载 embedding 权重
    embedding_keys = [k for k in merged_state_dict.keys() if "embed_tokens" in k]
    new_state_dict = {k: merged_state_dict[k] for k in embedding_keys}
    model.load_state_dict(new_state_dict, strict=False)

    # 加载数据集
    dataset = load_from_disk("./llama/c4_code/processed_c4")

    # 聚类与保存
    num_clusters = 8
    clustered_datasets = cluster_dataset_qwen(dataset, model, tokenizer, num_clusters)
    save_datasets(clustered_datasets, "./llama/c4_code/clusterDataSample_c4_8",
                  "./llama/c4_code/MergeDataSample_c4_8/merged_balanced_dataset.json")