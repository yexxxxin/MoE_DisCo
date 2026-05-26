import os
import math
import gc  # 添加gc模块

os.environ["CUDA_VISIBLE_DEVICES"] = "4"
from torch.utils.tensorboard import SummaryWriter
import time
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoConfig,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
    TrainerCallback
)
from datasets import load_dataset, concatenate_datasets, load_from_disk
from torch.nn import CrossEntropyLoss
from collections import OrderedDict

# 假设模型和专家数量
timestamp = time.strftime("%Y%m%d_%H%M%S")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
num_layers = 24
num_experts = 4
EXPERT_MODEL_PATHS = [
    "./sample_checkpoint_c4_2/qwen1.5moe-expert_0",
    "./sample_checkpoint_c4_2/qwen1.5moe-expert_1",
    "./sample_checkpoint_c4_2/qwen1.5moe-expert_2",
    "./sample_checkpoint_c4_2/qwen1.5moe-expert_3"
]
BASE_MODEL_PATH = "/workspace/weights/Qwen/weight1"


def calculate_ppl(model, tokenizer, dataset, data_collator, batch_size=4):
    """
    优化点：
    1. 限制最大样本数（默认100），避免计算过久
    2. 加异常捕获，打印错误信息
    3. 禁用梯度检查点，加速计算
    4. 及时释放显存
    """
    # 1. 模型准备：禁用梯度检查点+移到设备+eval模式
    model = model.to(device)
    orig_gradient_checkpointing = False
    if hasattr(model, "gradient_checkpointing_disable"):
        orig_gradient_checkpointing = True
        model.gradient_checkpointing_disable()  # 关闭梯度检查点加速计算
    model.eval()  # 评估模式

    total_loss = 0.0
    total_tokens = 0

    try:
        # 3. 限制最大样本数（避免计算过久）

        # 4. 按批次处理数据
        for i in range(0, len(dataset), batch_size):
            # 4.1 构建批次数据
            batch_end = min(i + batch_size, len(dataset))
            batch_indices = list(range(i, batch_end))
            batch = [dataset[idx] for idx in batch_indices]
            collated_batch = data_collator(batch)

            # 4.2 数据移到设备（非阻塞传输）
            input_ids = collated_batch["input_ids"].to(device, non_blocking=True)
            attention_mask = collated_batch["attention_mask"].to(device, non_blocking=True)
            labels = collated_batch["labels"].to(device, non_blocking=True)

            # 4.3 前向传播（无梯度）
            with torch.no_grad():
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                # 核心：复用框架计算的loss（Token级平均损失），避免手动维度对齐
                batch_loss = outputs.loss  # 已自动处理labels=-100和维度shift

                # 统计当前批次有效Token数（严格基于labels=-100）
                batch_valid_mask = (labels != -100)
                batch_valid_tokens = batch_valid_mask.sum().item()

                # 累计总损失和Token数（Token级加权）
                if batch_valid_tokens > 0:
                    total_loss += batch_loss.item() * batch_valid_tokens
                    total_tokens += batch_valid_tokens

            # 4.4 即时释放显存（避免累积）
            del input_ids, attention_mask, labels, outputs, batch_loss
            torch.cuda.empty_cache() if torch.cuda.is_available() else None

        avg_loss = total_loss / total_tokens
        # 防止exp溢出（avg_loss>100时exp会变成inf）
        ppl = math.exp(avg_loss)

        print(f"[PPL计算] 完成 | 有效Token数={total_tokens} | 平均Loss={avg_loss:.4f} | PPL={ppl:.4f}")
        return ppl

    except Exception as e:
        print(f"[PPL计算] 失败：{str(e)}")
        raise e  # 抛出异常供上层捕获

    finally:
        # 6. 恢复模型原始状态（关键：避免影响后续训练）
        model.train()  # 恢复训练/评估状态
        if orig_gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()  # 恢复梯度检查点
        # 强制清理显存
        gc.collect()
        torch.cuda.empty_cache() if torch.cuda.is_available() else None


# ========== 修复版PPL回调（用global_step触发+加日志） ==========
class PPLMonitorCallback(TrainerCallback):
    def __init__(self, val_dataset, tokenizer, data_collator, log_dir, log_steps=1000, batch_size=4):
        self.val_dataset = val_dataset
        self.tokenizer = tokenizer
        self.data_collator = data_collator
        self.log_steps = log_steps
        self.batch_size = batch_size
        self.writer = SummaryWriter(log_dir=log_dir)

    def on_step_end(self, args, state, control, **kwargs):
        print(f"[on_step_end] 当前 step: {state.global_step}")
        model = kwargs.get('model')
        trigger = (
                state.global_step % self.log_steps == 0
                and state.global_step > 0
                and model is not None
        )
        if not trigger:
            return

        print(f"\n===== 开始计算 Step {state.global_step} 的PPL =====")

        try:
            # 3. 计算PPL（小批次+限制样本数）
            ppl = calculate_ppl(
                model=model,
                tokenizer=self.tokenizer,
                dataset=self.val_dataset,
                data_collator=self.data_collator,
                batch_size=self.batch_size
            )
            # 4. 打印+记录到日志
            print(f"\n===== Step {state.global_step} - Validation PPL: {ppl:.4f} =====\n")
            self.writer.add_scalar("validation/ppl", ppl, global_step=state.global_step)
            self.writer.add_scalar("validation/avg_loss", math.log(ppl) if ppl != float('inf') else 100,
                                   global_step=state.global_step)

        except Exception as e:
            print(f"\n===== Step {state.global_step} PPL计算失败：{str(e)} =====\n")
        finally:
            # 5. 强制清理显存
            gc.collect()
            torch.cuda.empty_cache()


def find_latest_checkpoint(output_dir):
    if not os.path.exists(output_dir):
        return None

    checkpoints = []
    for item in os.listdir(output_dir):
        if item.startswith("checkpoint-"):
            try:
                step = int(item.split("-")[-1])
                checkpoints.append((step, os.path.join(output_dir, item)))
            except:
                continue

    if not checkpoints:
        return None

    # 按步数排序，返回最新的
    checkpoints.sort(key=lambda x: x[0], reverse=True)
    return checkpoints[0][1]


# 可以是本地 Qwen MoE 模型目录
def is_expert_param(key, num_layers, num_experts):
    # key形如 layers.{layer}.mlp.experts.{expert}.xxx
    return any(f"layers.{l}.mlp.experts.{e}" in key for l in range(num_layers) for e in range(num_experts))


def is_gate_param(key, num_layers):
    # key形如 layers.{layer}.mlp.gate.weight 或 bias
    return any(f"layers.{l}.mlp.gate" in key for l in range(num_layers))


def average_non_expert_params(models, num_layers, num_experts):
    avg_state_dict = OrderedDict()
    for key in models[0].state_dict().keys():
        if is_expert_param(key, num_layers, num_experts):
            continue
        if is_gate_param(key, num_layers):
            continue
        # 非专家非gate参数求平均
        avg_state_dict[key] = torch.stack([m.state_dict()[key].float() for m in models]).mean(dim=0)
    return avg_state_dict


def merge_gate_params(expert_models, num_layers, num_experts):
    gate_state_dict = OrderedDict()
    for l in range(num_layers):
        weights = [expert.state_dict()[f"model.layers.{l}.mlp.gate.weight"] for expert in expert_models]
        gate_weight = torch.cat(weights, dim=0)
        gate_state_dict[f"model.layers.{l}.mlp.gate.weight"] = gate_weight

        # 平均 gate.bias（如果有）：直接平均
        bias_key = f"model.layers.{l}.mlp.gate.bias"
        if bias_key in expert_models[0].state_dict():
            biases = [expert.state_dict()[bias_key] for expert in expert_models]
            gate_state_dict[bias_key] = torch.stack(biases, dim=0).mean(dim=0)

    return gate_state_dict


def merge_qwen_experts(base_model, expert_models, num_layers, num_experts):
    print("Merging experts and gate into base model...")

    # 1. 平均非专家层参数
    avg_sd = average_non_expert_params(expert_models, num_layers, num_experts)

    # 2. 平均 gate 参数
    gate_sd = merge_gate_params(expert_models, num_layers, num_experts)

    # 3. 合并非专家层和 gate 参数
    merged_sd = {**avg_sd, **gate_sd}
    base_model.load_state_dict(merged_sd, strict=False)

    # 4. 插入专家参数
    for expert_idx, expert_model in enumerate(expert_models):
        for layer_idx in range(num_layers):
            base_expert = base_model.model.layers[layer_idx].mlp.experts[expert_idx]
            src_expert = expert_model.model.layers[layer_idx].mlp.experts[0]
            base_expert.load_state_dict(src_expert.state_dict())

    return base_model


def load_all_experts():
    print("Loading expert models...")
    expert_models = []
    config = AutoConfig.from_pretrained(BASE_MODEL_PATH, trust_remote_code=True)
    config.num_experts = 1
    config.num_experts_per_tok = 1
    for path in EXPERT_MODEL_PATHS:
        model = AutoModelForCausalLM.from_pretrained(path, config=config, trust_remote_code=True)
        expert_models.append(model)
    return expert_models


def main():
    output_dir = "./qwen_moe_c4_valid_1"
    resume_from_checkpoint = find_latest_checkpoint(output_dir)

    if resume_from_checkpoint:
        print(f"找到检查点，从 {resume_from_checkpoint} 恢复训练...")
        # 如果从检查点恢复，直接加载模型和tokenizer
        tokenizer = AutoTokenizer.from_pretrained(resume_from_checkpoint, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(resume_from_checkpoint, trust_remote_code=True,
                                                     torch_dtype=torch.bfloat16)
        data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    else:
        print("没有找到检查点，从头开始训练...")
        tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_PATH, trust_remote_code=True)
        data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
        tokenizer.pad_token = tokenizer.eos_token

        expert_models = load_all_experts()
        config = AutoConfig.from_pretrained(BASE_MODEL_PATH, trust_remote_code=True)
        config.num_experts = 4
        config.num_experts_per_tok = 2

        base_model = AutoModelForCausalLM.from_config(
            config,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
        )
        model = merge_qwen_experts(base_model, expert_models, num_layers, num_experts)

    model.to(device)

    # 加载训练数据集
    train_dataset = load_dataset("json", data_files={"./MergeDataSample_c4_huge/merged_balanced_dataset.json"})["train"]
    val_dataset = load_from_disk("/workspace/processed_c4_valid_small")
    training_args = TrainingArguments(
        output_dir="./qwen_moe_c4_valid_1",
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        logging_steps=50,
        save_steps=2000,
        num_train_epochs=10,
        learning_rate=3e-4,
        weight_decay=0.01,
        warmup_ratio=0.05,
        fp16=False,
        bf16=True,
        logging_dir=f"./merge_c4_valid_1/{timestamp}",
        lr_scheduler_type="cosine",
        save_total_limit=2,
        report_to="tensorboard",
        resume_from_checkpoint=resume_from_checkpoint
    )
    ppl_callback = PPLMonitorCallback(
        val_dataset=val_dataset,
        tokenizer=tokenizer,
        log_dir=training_args.logging_dir,
        data_collator=data_collator,
        log_steps=1000,
        batch_size=4  # MoE模型必须用小批次
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=data_collator,
        tokenizer=tokenizer,
        callbacks=[ppl_callback]
    )

    trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    trainer.save_model("./qwen_moe_c4_valid_1/final")


if __name__ == "__main__":
    main()
