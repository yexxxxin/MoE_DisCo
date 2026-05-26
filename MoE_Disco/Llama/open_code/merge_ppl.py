import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import copy
from datasets import load_from_disk, load_dataset
from torch.utils.tensorboard import SummaryWriter
import torch
import torch.distributed as dist
import time
import gc
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoConfig,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
    TrainerCallback,
)
from collections import OrderedDict
import math

# =================== 基础配置 ===================
timestamp = time.strftime("%Y%m%d_%H%M%S")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
num_layers = 32
num_experts = 4

EXPERT_MODEL_PATHS = [
    "./llama/open_code/sample_checkpoint_open/llama_moe-expert_0",
    "./llama/open_code/sample_checkpoint_open/llama_moe-expert_1",
    "./llama/open_code/sample_checkpoint_open/llama_moe-expert_2",
    "./llama/open_code/sample_checkpoint_open/llama_moe-expert_3",
]
BASE_MODEL_PATH = "/workspace/llama/llama-moe-3.5b/weight/weight1/weight2"

# =================== PPL计算函数 ===================
def calculate_ppl(model, tokenizer, dataset, data_collator, batch_size=1):
    model = model.to(device)
    orig_gradient_checkpointing = False
    if hasattr(model, "gradient_checkpointing_disable"):
        orig_gradient_checkpointing = True
        model.gradient_checkpointing_disable()
    model.eval()

    total_loss, total_tokens = 0.0, 0

    try:
        for i in range(0, len(dataset), batch_size):
            batch = [dataset[idx] for idx in range(i, min(i+batch_size, len(dataset)))]
            collated = data_collator(batch)
            input_ids = collated["input_ids"].to(device, non_blocking=True)
            attention_mask = collated["attention_mask"].to(device, non_blocking=True)
            labels = collated["labels"].to(device, non_blocking=True)

            with torch.no_grad():
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                batch_loss = outputs.loss
                valid_tokens = (labels != -100).sum().item()
                if valid_tokens > 0:
                    total_loss += batch_loss.item() * valid_tokens
                    total_tokens += valid_tokens

            del input_ids, attention_mask, labels, outputs, batch_loss
            torch.cuda.empty_cache() if torch.cuda.is_available() else None

        avg_loss = total_loss / total_tokens
        ppl = math.exp(avg_loss)
        print(f"[PPL] Tokens={total_tokens}, Loss={avg_loss:.4f}, PPL={ppl:.4f}")
        return ppl

    finally:
        model.train()
        if orig_gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
        gc.collect()
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

# =================== PPL回调 ===================
class PPLMonitorCallback(TrainerCallback):
    def __init__(self, val_dataset, tokenizer, data_collator, log_dir, log_steps=1000, batch_size=4):
        self.val_dataset = val_dataset
        self.tokenizer = tokenizer
        self.data_collator = data_collator
        self.log_steps = log_steps
        self.batch_size = batch_size
        self.writer = SummaryWriter(log_dir=log_dir)

    def on_step_end(self, args, state, control, **kwargs):
        model = kwargs.get('model')
        is_main_process = True
        if dist.is_available() and dist.is_initialized():
            is_main_process = dist.get_rank() == 0
        print("当前step:", state.global_step)
        if state.global_step > 0 and state.global_step % self.log_steps == 0 and model and is_main_process:
            print(f"\n===== Step {state.global_step} 计算PPL =====")
            try:
                ppl = calculate_ppl(model, self.tokenizer, self.val_dataset, self.data_collator, self.batch_size)
                self.writer.add_scalar("validation/ppl", ppl, global_step=state.global_step)
                self.writer.add_scalar("validation/avg_loss", math.log(ppl) if ppl != float('inf') else 100,
                                       global_step=state.global_step)
            except Exception as e:
                print(f"[PPL计算失败] {e}")
            finally:
                gc.collect()
                torch.cuda.empty_cache()

# =================== MoE工具函数 ===================
def is_expert_param(key):
    # LinearGLUExperts 的参数都在这里
    return ".mlp.calculator.experts." in key

def is_gate_param(key):
    return ".mlp.gate." in key

def average_non_expert_params(models):
    avg_state_dict = OrderedDict()
    keys = models[0].state_dict().keys()

    for key in keys:
        if is_expert_param(key) or is_gate_param(key):
            continue

        avg_state_dict[key] = torch.stack(
            [m.state_dict()[key].float() for m in models],
            dim=0
        ).mean(dim=0)

    return avg_state_dict

def merge_gate_params(expert_models, num_experts):
    return {}
def insert_single_expert(dst_experts, src_experts, expert_idx):
    """
    dst_experts: LinearGLUExperts (num_experts > 1)
    src_experts: LinearGLUExperts (num_experts == 1)
    """
    with torch.no_grad():
        dst_sd = dst_experts.state_dict()
        src_sd = src_experts.state_dict()

        for name in src_sd.keys():
            # src: [1, ...]
            # dst: [num_experts, ...]
            dst_sd[name][expert_idx].copy_(src_sd[name][0])

def merge_llama_experts(base_model, expert_models, num_layers, num_experts):
    """
    base_model: num_experts = N 的空 MoE 模型
    expert_models: List[num_experts]，每个模型 num_experts = 1
    """

    print(">>> Merging shared params (average)")
    avg_sd = average_non_expert_params(expert_models)

    print(">>> Merging gate params (expand)")
    gate_sd = merge_gate_params(expert_models, num_experts)

    # 先加载 shared + gate
    merged_sd = {**avg_sd, **gate_sd}
    base_model.load_state_dict(merged_sd, strict=False)

    print(">>> Inserting expert parameters")
    for expert_idx, expert_model in enumerate(expert_models):
        for layer_idx in range(num_layers):
            dst_experts = (
                base_model
                .model
                .layers[layer_idx]
                .mlp
                .calculator
                .experts
            )

            src_experts = (
                expert_model
                .model
                .layers[layer_idx]
                .mlp
                .calculator
                .experts
            )

            insert_single_expert(
                dst_experts=dst_experts,
                src_experts=src_experts,
                expert_idx=expert_idx
            )

    print(">>> Merge finished successfully")
    return base_model

def load_all_experts(num_expert=8):
    print("Loading expert models...")
    expert_models = []
    for path in EXPERT_MODEL_PATHS:
        config = AutoConfig.from_pretrained(path, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(path, config=config, trust_remote_code=True, torch_dtype=torch.bfloat16)
        expert_models.append(model)
    return expert_models
def find_latest_checkpoint(output_dir):
    if not os.path.exists(output_dir):
        return None
    checkpoints = [os.path.join(output_dir, d) for d in os.listdir(output_dir) if d.startswith("checkpoint-")]
    if not checkpoints:
        return None
    checkpoints.sort(key=lambda x: int(x.split("-")[-1]), reverse=True)
    return checkpoints[0]

# =================== 主函数 ===================
def main():
    output_dir = "./llama/open_code/llama_moe_valid"
    resume_checkpoint = find_latest_checkpoint(output_dir)

    # tokenizer
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_PATH, trust_remote_code=True)
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    tokenizer.pad_token = tokenizer.eos_token

    # base model + MoE merge
    expert_models = load_all_experts(num_expert=8)
    config = AutoConfig.from_pretrained(BASE_MODEL_PATH, trust_remote_code=True)
    config = AutoConfig.from_pretrained(BASE_MODEL_PATH, trust_remote_code=True)
    config.num_experts = 4
    config.num_selects = 2
    config.size_experts = [
    [1376, 1376, 1376, 1376]
    for _ in range(config.num_hidden_layers)
]
    config.intermediate_size=5504
    base_model = AutoModelForCausalLM.from_config(config, trust_remote_code=True, torch_dtype=torch.bfloat16)
    model = merge_llama_experts(base_model, expert_models, num_layers, num_experts)
    #model.to(device)

    # dataset
    train_dataset = load_dataset("json", data_files={"./llama/open_code/MergeDataSample_open/merged_balanced_dataset.json"})["train"]
    val_dataset = load_from_disk("/workspace/llama/open_code/processed_open_valid")

    # training args
    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        logging_steps=50,
        save_steps=1000,
        num_train_epochs=10,
        learning_rate=3e-4,
        ddp_find_unused_parameters=True,
        weight_decay=0.01,
        warmup_ratio=0.05,
        gradient_checkpointing=True,
        fp16=False,
        bf16=True,
        logging_dir=f"./llama/open_code/merge_valid/{timestamp}",
        lr_scheduler_type="cosine",
        save_total_limit=1,
        report_to="tensorboard",
    )

    ppl_callback = PPLMonitorCallback(
        val_dataset=val_dataset,
        tokenizer=tokenizer,
        log_dir=training_args.logging_dir,
        data_collator=data_collator,
        log_steps=1000,
        batch_size=4
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
        tokenizer=tokenizer,
        callbacks=[ppl_callback]
    )

    trainer.train(resume_from_checkpoint=resume_checkpoint)
    trainer.save_model("./llama/open_code/llama_moe_valid/final")

if __name__ == "__main__":
    main()
