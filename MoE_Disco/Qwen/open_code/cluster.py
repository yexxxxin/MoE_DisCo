import json
import random
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1" 
import numpy as np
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
    """聚类前过滤低质量样本（短文本/无意义文本），减少无效样本参与聚类"""
    filtered = []
    for sample in dataset:
        try:
            # 解码input_ids为文本，过滤短文本
            text = tokenizer.decode(sample["input_ids"], skip_special_tokens=True).strip()
            if len(text) > 20 and not text.startswith("="*10):
                filtered.append(sample)
        except Exception as e:
            print(f"样本解码失败，跳过: {e}")
            continue
    print(f"低质量样本过滤完成：原 {len(dataset)} 条 → 保留 {len(filtered)} 条")
    return filtered

def cluster_dataset_qwen(dataset, model, tokenizer, num_clusters, batch_size=8):
    """
    对数据集进行KMeans聚类（保留token数≥20的所有样本，仅做聚类分组）
    Args:
        dataset: 原始数据集
        model: Qwen模型（仅加载embedding层）
        tokenizer: Qwen tokenizer
        num_clusters: 聚类数
        batch_size: 批处理大小
        min_token_length: 最小token长度阈值
    Returns:
        clustered_datasets: 按聚类分组的数据集（保留token数≥20的所有样本）
    """
    print("="*50)
    print("开始执行Qwen数据集聚类（保留token数≥20的所有样本）...")
    print("="*50)
    
    # 过滤token数量小于指定长度的样本
    dataset = filter_short_text_samples(dataset, tokenizer)
    total_samples = len(dataset)
 

    # 初始化数据加载器
    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collator)

    # 模型准备（仅用embedding层生成表征）
    model.eval()
    model.to("cuda")
    unk_token_id = tokenizer.unk_token_id if tokenizer.unk_token_id is not None else -100
    pad_token_id = tokenizer.pad_token_id

    # 提取样本embedding
    embeddings = []
    for i, batch in enumerate(dataloader):
        input_ids = batch["input_ids"].to("cuda")
        with torch.no_grad():
            # 生成token embedding
            input_embeds = model.model.embed_tokens(input_ids)  # [B, L, D]
            
            # 屏蔽unk和pad token的embedding（仅为了更精准的表征，不过滤样本）
            mask = (input_ids != unk_token_id) & (input_ids != pad_token_id)
            mask = mask.unsqueeze(-1).expand(input_embeds.size())
            
            # 计算样本的平均embedding（[B, D]）
            sum_embed = torch.sum(input_embeds * mask, dim=1)
            sum_mask = torch.clamp(mask.sum(1), min=1e-9)  # 避免除0
            mean_embed = sum_embed / sum_mask
            
            embeddings.append(mean_embed.to('cpu'))
        
        # 清理显存
        del input_embeds, mean_embed, input_ids, batch
        torch.cuda.empty_cache()
        
        # 进度日志
        if i % 100 == 0 and i > 0:
            processed = i * batch_size
            progress = processed / total_samples * 100
            print(f"[聚类进度] 已处理 {i} 批次 | 累计 {processed} 样本 | 进度 {progress:.2f}%")

    # 拼接所有样本的embedding
    embeddings = torch.cat(embeddings, dim=0).float().numpy()


    # KMeans聚类
    print(f"\n开始KMeans聚类：{len(embeddings)} 样本 → {num_clusters} 个簇（仅分组，不裁剪）")
    kmeans = KMeans(n_clusters=num_clusters, random_state=42, n_init=10)  # n_init避免局部最优
    cluster_labels = kmeans.fit_predict(embeddings)

    # 按聚类标签分组样本（保留所有样本）
    grouped_samples = {i: [] for i in range(num_clusters)}
    for idx, label in enumerate(cluster_labels):
        grouped_samples[label].append(dataset[idx])
    
    # 输出聚类后各簇的大小（仅展示，不裁剪）
    print("\n聚类完成，各簇样本数（token数≥20，全部保留）：")
    cluster_sizes = []
    total_clustered = 0
    for cid in range(num_clusters):
        size = len(grouped_samples[cid])
        cluster_sizes.append(size)
        total_clustered += size
        print(f"  簇 {cid}: {size} 条")
    
    # 校验：确保所有样本都被聚类（无丢失）
    assert total_clustered == total_samples, f"聚类样本数不匹配！原{total_samples}条 → 聚类后{total_clustered}条"
    print(f"\n聚类校验通过：所有{total_samples}条样本均已分组（无丢失）")

    # 直接返回分组结果，不做任何裁剪
    clustered_datasets = grouped_samples
    return clustered_datasets

def save_datasets(clustered_datasets, output_dir, merged_path):
    """保存聚类后的各簇数据集和合并后的总数据集（保留所有样本）"""
    # 创建目录
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.dirname(merged_path), exist_ok=True)

    merged_dataset = []
    print("\n" + "="*50)
    print("开始保存聚类数据集（保留所有样本）...")
    print("="*50)
    
    # 保存各簇数据集
    for cid, samples in clustered_datasets.items():
        save_path = os.path.join(output_dir, f"cluster_{cid}_dataset.json")
        # 转换为可序列化的字典
        serializable_samples = [dict(item) for item in samples]
        # 保存JSON
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(serializable_samples, f, ensure_ascii=False, indent=2)
        print(f"  簇 {cid} 已保存：{save_path}（{len(samples)} 条，全部保留）")
        # 合并到总数据集
        merged_dataset.extend(serializable_samples)

    # 保存合并后的总数据集（保留所有样本）
    with open(merged_path, "w", encoding="utf-8") as f:
        json.dump(merged_dataset, f, ensure_ascii=False, indent=2)
    
    # 校验：确保合并后样本数与原始一致
    original_total = sum(len(samples) for samples in clustered_datasets.values())
    assert len(merged_dataset) == original_total, f"保存样本数不匹配！原{original_total}条 → 保存后{len(merged_dataset)}条"
    
    print(f"\n合并数据集保存完成（全部保留）：")
    print(f"  保存路径：{merged_path}")
    print(f"  合并后总样本数：{len(merged_dataset)} 条（与过滤后一致）")
    print("="*50)

if __name__ == "__main__":
    # 1. 模型路径配置
    model_path = "/workspace/weights/Qwen/weight1"
    output_cluster_dir = "./open_code/clusterDataSample_open_huge"
    output_merged_path = "./open_code/MergeDataSample_open_huge/merged_balanced_dataset.json"

    # 2. 加载Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    print("Tokenizer加载完成")

    # 3. 加载模型配置和权重（仅加载embedding层）
    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_config(
        config,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    )
    print("模型配置加载完成，开始加载权重分片...")

    # 合并权重分片（仅加载embedding和lm_head相关权重）
    merged_state_dict = {}
    num_shards = 8
    for i in range(1, num_shards + 1):
        shard_path = f"{model_path}/model-{'%05d' % i}-of-{'%05d' % num_shards}.safetensors"
        if not os.path.exists(shard_path):
            raise FileNotFoundError(f"权重分片不存在：{shard_path}")
        print(f"  加载分片 {i}/{num_shards}: {shard_path}")
        shard_state_dict = load_file(shard_path, device="cpu")
        merged_state_dict.update(shard_state_dict)

    # 仅保留embedding相关权重
    embedding_keys = [k for k in merged_state_dict.keys() if "embed_tokens" in k or "lm_head.weight" in k]
    new_state_dict = {k: merged_state_dict[k] for k in embedding_keys}
    model.load_state_dict(new_state_dict, strict=False)
    print("模型权重加载完成（仅embedding层）")

    # 4. 加载数据集（OpenWebText）
    dataset_path = "./open_code/processed_open_huge"
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"数据集路径不存在：{dataset_path}")
    dataset = load_from_disk(dataset_path)
    print(f"原始数据集加载完成：{len(dataset)} 条样本")

    # 5. 执行聚类（过滤token<20的样本，仅分组，不裁剪）
    clustered_datasets = cluster_dataset_qwen(
        dataset=dataset,
        model=model,
        tokenizer=tokenizer,
        num_clusters=4,          # 聚类数
        batch_size=16,           # 批处理大小
    )

    # 6. 保存聚类结果（保留所有过滤后的样本）
    save_datasets(
        clustered_datasets=clustered_datasets,
        output_dir=output_cluster_dir,
        merged_path=output_merged_path
    )

    print("\n所有流程执行完成！已过滤token<20的样本，其余样本均已保留并完成聚类分组！")