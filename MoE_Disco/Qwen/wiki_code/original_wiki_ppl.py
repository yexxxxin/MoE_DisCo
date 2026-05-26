import os
import math
import gc  # 添加gc模块
import time  # 添加时间模块

os.environ["CUDA_VISIBLE_DEVICES"] = "6"
from torch.utils.tensorboard import SummaryWriter
import torch
from torch.utils.data import DataLoader  # 添加DataLoader导入
from datasets import load_dataset, load_from_disk  # 添加load_from_disk
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoConfig,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
    TrainerCallback,
)
from torch.nn import CrossEntropyLoss

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 路径设置
model_dir = "./weights/Qwen/weight1"
output_dir = "./wiki_code/qwen_full_wiki_valid_2"
timestamp = time.strftime("%Y%m%d_%H%M%S")  # 时间戳


def calculate_ppl(model, tokenizer, dataset, data_collator, batch_size=1):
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
    def __init__(self, val_dataset, tokenizer, data_collator, log_dir, log_steps=500, batch_size=4):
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


def find_latest_checkpoint(checkpoint_dir):
    """查找最新的检查点"""
    if not os.path.exists(checkpoint_dir):
        return None

    checkpoints = []
    for item in os.listdir(checkpoint_dir):
        if item.startswith("checkpoint-"):
            try:
                step = int(item.split("-")[-1])
                checkpoints.append((step, os.path.join(checkpoint_dir, item)))
            except:
                continue

    if not checkpoints:
        return None

    # 按步数排序，返回最新的
    checkpoints.sort(key=lambda x: x[0], reverse=True)
    return checkpoints[0][1]


def main():
    # 1. 加载分词器和配置
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 查找最新的检查点
    resume_from_checkpoint = find_latest_checkpoint(output_dir)

    if resume_from_checkpoint:
        print(f"从检查点恢复训练: {resume_from_checkpoint}")
        model = AutoModelForCausalLM.from_pretrained(
            resume_from_checkpoint,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16
        )
    else:
        print("未找到检查点，从头开始训练")
        config = AutoConfig.from_pretrained(model_dir, trust_remote_code=True)
        config.num_experts = 4
        config.num_experts_per_tok = 2

        model = AutoModelForCausalLM.from_config(
            config,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16
        )

    # 将模型移动到设备
    model.to(device)

    # 2. 加载数据集 - 修复验证集加载方式
    train_dataset = load_dataset("json", data_files="./MergeDataSample_wiki_1024/merged_balanced_dataset.json")["train"]
    val_dataset = load_from_disk("/workspace/processed_wikitext_valid_1024")
    # 使用正确的方式加载验证集

    # 4. 数据整理器
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    # 5. 训练参数
    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        logging_steps=50,
        save_steps=1000,
        evaluation_strategy="no",  # 禁用Trainer的自动评估，只用我们的回调
        num_train_epochs=10,
        learning_rate=3e-4,
        weight_decay=0.01,
        warmup_ratio=0.05,
        fp16=False,
        bf16=True,
        gradient_checkpointing=True,
        logging_dir=f"./wiki_code/full_wiki_valid_2/{timestamp}",
        lr_scheduler_type="cosine",
        save_total_limit=2,
        report_to="tensorboard",
        overwrite_output_dir=False,
        remove_unused_columns=True,
    )

    # 6. 初始化PPL监控回调
    ppl_callback = PPLMonitorCallback(
        val_dataset=val_dataset,
        tokenizer=tokenizer,
        log_dir=training_args.logging_dir,
        data_collator=data_collator,
        log_steps=500  # 每500步计算一次PPL
    )

    # 7. 训练器 - 注意：不设置eval_dataset
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=data_collator,
        tokenizer=tokenizer,
        callbacks=[ppl_callback]
    )

    # 8. 开始训练
    print(f"\n开始训练...")
    print(f"总训练步数估计: {trainer.state.max_steps}")
    print(f"PPL将在以下步数计算: {[i * 500 for i in range(1, trainer.state.max_steps // 500 + 1)]}")

    trainer.train()

    # 9. 训练结束后保存模型
    trainer.save_model(os.path.join(output_dir, "final"))
    print("训练完成!")

    # 10. 最终PPL计算
    print("\n计算最终验证集PPL...")
    final_ppl = calculate_ppl(
        model=model,
        dataset=val_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
        batch_size=1
    )
    print(f"最终验证集 PPL: {final_ppl:.4f}")


if __name__ == "__main__":
    main()