import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"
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
num_layers = 24
num_experts = 4

EXPERT_MODEL_PATHS = [
    "./open_code/sample_checkpoint_open_huge/qwen1.5moe-expert_0",
    "./open_code/sample_checkpoint_open_huge/qwen1.5moe-expert_1",
    "./open_code/sample_checkpoint_open_huge/qwen1.5moe-expert_2/checkpoint-6000",
    "./open_code/sample_checkpoint_open_huge/qwen1.5moe-expert_3/checkpoint-6000"
]
BASE_MODEL_PATH = "/workspace/weights/Qwen/weight1"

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
    def __init__(self, val_dataset, tokenizer, data_collator, log_dir, log_steps=300, batch_size=4):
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
def is_expert_param(key, num_layers, num_experts):
    return any(f"layers.{l}.mlp.experts.{e}" in key for l in range(num_layers) for e in range(num_experts))

def is_gate_param(key, num_layers):
    return any(f"layers.{l}.mlp.gate" in key for l in range(num_layers))

def average_non_expert_params(models, num_layers, num_experts):
    avg_sd = OrderedDict()
    for key in models[0].state_dict().keys():
        if is_expert_param(key, num_layers, num_experts) or is_gate_param(key, num_layers):
            continue
        avg_sd[key] = torch.stack([m.state_dict()[key].float() for m in models]).mean(dim=0)
    return avg_sd

def merge_gate_params(expert_models, num_layers, num_experts):
    gate_sd = OrderedDict()
    for l in range(num_layers):
        weights = [expert.state_dict()[f"model.layers.{l}.mlp.gate.weight"] for expert in expert_models]
        gate_sd[f"model.layers.{l}.mlp.gate.weight"] = torch.cat(weights, dim=0)
        bias_key = f"model.layers.{l}.mlp.gate.bias"
        if bias_key in expert_models[0].state_dict():
            gate_sd[bias_key] = torch.stack([e.state_dict()[bias_key] for e in expert_models], dim=0).mean(dim=0)
    return gate_sd

def merge_qwen_experts(base_model, expert_models, num_layers, num_experts):
    avg_sd = average_non_expert_params(expert_models, num_layers, num_experts)
    gate_sd = merge_gate_params(expert_models, num_layers, num_experts)
    base_model.load_state_dict({**avg_sd, **gate_sd}, strict=False)
    for expert_idx, expert_model in enumerate(expert_models):
        for layer_idx in range(num_layers):
            base_expert = base_model.model.layers[layer_idx].mlp.experts[expert_idx]
            src_expert = expert_model.model.layers[layer_idx].mlp.experts[0]
            base_expert.load_state_dict(src_expert.state_dict())
    return base_model

def load_all_experts():
    expert_models = []
    config = AutoConfig.from_pretrained(BASE_MODEL_PATH, trust_remote_code=True)
    config.num_experts = 1
    config.num_experts_per_tok = 1
    for path in EXPERT_MODEL_PATHS:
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
    output_dir = "./open_code/qwen_moe_open_valid_2"
    resume_checkpoint = find_latest_checkpoint(output_dir)

    # tokenizer
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_PATH, trust_remote_code=True)
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    tokenizer.pad_token = tokenizer.eos_token

    # base model + MoE merge
    expert_models = load_all_experts()
    config = AutoConfig.from_pretrained(BASE_MODEL_PATH, trust_remote_code=True)
    config.num_experts = 4
    config.num_experts_per_tok = 2
    base_model = AutoModelForCausalLM.from_config(config, trust_remote_code=True, torch_dtype=torch.bfloat16)
    model = merge_qwen_experts(base_model, expert_models, num_layers, num_experts)
    #model.to(device)

    # dataset
    train_dataset = load_dataset("json", data_files={"./open_code/MergeDataSample_open_huge/merged_balanced_dataset.json"})["train"]
    val_dataset = load_from_disk("/workspace/open_code/processed_open_valid")

    # training args
    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        logging_steps=50,
        save_steps=2000,
        num_train_epochs=10,
        learning_rate=3e-4,
        weight_decay=0.01,
        warmup_ratio=0.05,
        gradient_checkpointing=True,
        fp16=False,
        bf16=True,
        logging_dir=f"./open_code/merge_open_valid_2/{timestamp}",
        lr_scheduler_type="cosine",
        save_total_limit=2,
        report_to="tensorboard",
    )

    ppl_callback = PPLMonitorCallback(
        val_dataset=val_dataset,
        tokenizer=tokenizer,
        log_dir=training_args.logging_dir,
        data_collator=data_collator,
        log_steps=300,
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
    trainer.save_model("./open_code/qwen_open_valid_2/final")

if __name__ == "__main__":
    main()
