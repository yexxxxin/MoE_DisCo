qwen和llama文件夹分别对应qwen-moe和llama-moe模型代码

c4_code、open_code、wiki_code分别对应c4数据集、openwebtext数据集、wikitext数据集代码

process.py用于预处理数据集

cluster.py用于聚类数据集

train_single.py用于训练单专家

full_ppl.py和merge_ppl.py分别为全参数训练和MoE-DisCo训练代码
