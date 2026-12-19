"""LoRA SFT of EXAONE 3.5 2.4B Instruct on the Korean guidance dataset (spec §7.4).

Loss is computed on the assistant response only. Uses the same chat prompt as the
runtime adapter (language/llm_adapter.py) so train/serve formats match.

    CUDA_VISIBLE_DEVICES=0 python training/finetune_korean_llm.py --config configs/korean_llm.yaml
"""
import argparse
import json
import os
import sys
import time

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from language.llm_adapter import INSTRUCTION, SYSTEM_PROMPT  # noqa: E402


def load_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def build_messages(row):
    user = f"{INSTRUCTION}\n입력: {json.dumps(row['input'], ensure_ascii=False)}"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/korean_llm.yaml")
    a = ap.parse_args()
    c = yaml.safe_load(open(a.config, encoding="utf-8"))

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments,
                              set_seed)

    set_seed(c.get("seed", 0))
    tok = AutoTokenizer.from_pretrained(c["base_model"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(c["base_model"], dtype=torch.bfloat16)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    lcfg = LoraConfig(r=c["lora_r"], lora_alpha=c["lora_alpha"], lora_dropout=c["lora_dropout"],
                      target_modules=c["target_modules"], task_type="CAUSAL_LM")
    model = get_peft_model(model, lcfg)
    model.print_trainable_parameters()

    def encode(row):
        prompt_ids = tok.apply_chat_template(build_messages(row), add_generation_prompt=True, tokenize=True)
        if hasattr(prompt_ids, "keys"):  # transformers 5 returns BatchEncoding
            prompt_ids = prompt_ids["input_ids"]
        prompt_ids = list(prompt_ids)
        resp_ids = tok(row["output"], add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
        ids = prompt_ids + resp_ids
        return {"input_ids": ids, "labels": [-100] * len(prompt_ids) + resp_ids}

    tr = [encode(r) for r in load_jsonl(os.path.join(c["data_dir"], "train.jsonl"))]
    va = [encode(r) for r in load_jsonl(os.path.join(c["data_dir"], "val.jsonl"))]

    def collate(batch):
        m = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), m), tok.pad_token_id)
        lab = torch.full((len(batch), m), -100)
        att = torch.zeros((len(batch), m), dtype=torch.long)
        for i, b in enumerate(batch):
            n = len(b["input_ids"])
            ids[i, :n] = torch.tensor(b["input_ids"])
            lab[i, :n] = torch.tensor(b["labels"])
            att[i, :n] = 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}

    args = TrainingArguments(
        output_dir=c["output_dir"], num_train_epochs=c["epochs"], per_device_train_batch_size=c["batch_size"],
        per_device_eval_batch_size=c["batch_size"], learning_rate=c["lr"], lr_scheduler_type="cosine",
        warmup_steps=0.05, logging_steps=10, eval_strategy="epoch", save_strategy="epoch",
        save_total_limit=2, load_best_model_at_end=True, metric_for_best_model="eval_loss",
        bf16=True, report_to=[], seed=c.get("seed", 0), remove_unused_columns=False,
        gradient_checkpointing=True)
    t0 = time.time()
    trainer = Trainer(model=model, args=args, train_dataset=tr, eval_dataset=va, data_collator=collate)
    trainer.train()
    best = os.path.join(c["output_dir"], "best_adapter")
    trainer.model.save_pretrained(best)
    tok.save_pretrained(best)
    ev = trainer.evaluate()
    rec = {"base_model": c["base_model"], "adapter": best, "config": c, "eval": ev,
           "train_time_min": round((time.time() - t0) / 60, 1), "gpu": torch.cuda.get_device_name(0)}
    json.dump(rec, open(os.path.join(c["output_dir"], "train_record.json"), "w"), indent=2, ensure_ascii=False)
    print(json.dumps(rec, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
