from pathlib import Path

DATA_ROOT = Path("data/raw/when2call")
PROCESSED_ROOT = Path("data/processed")

MAX_TOKENS = 2048
SEED = 42

CONFIGS = {
    "model": "models/LFM2-2.6B",
    "model_id": "LiquidAI/LFM2-2.6B",  
    "model_llama": "models/Llama-3.2-3B-Instruct",
    "data": str(DATA_ROOT),
    "seed": SEED,
    "system_prompt": "You are a helpful assistant. Use the tools only when appropriate.",
    "datasets": { 
        "train_sft": str(DATA_ROOT / "train" / "when2call_train_sft.jsonl"),
        "train_pref": str(DATA_ROOT / "train" / "when2call_train_pref.jsonl"),
        "test_mcq": str(DATA_ROOT / "test" / "when2call_test_mcq.jsonl"),
        "test_llm_judge": str(DATA_ROOT / "test" / "when2call_test_llm_judge.jsonl"),
        "toolace": "data/raw/toolace/data.json",
    },
    "processed": {
        "sft_train": str(PROCESSED_ROOT / "sft_train.jsonl"),
        "sft_val": str(PROCESSED_ROOT / "sft_val.jsonl"),
        "dpo_pool": str(PROCESSED_ROOT / "dpo_pool.jsonl"),
        "dpo_train": str(PROCESSED_ROOT / "dpo_v2_train.jsonl"),
        "dpo_val": str(PROCESSED_ROOT / "dpo_v2_val.jsonl"),
        "toolace_test": str(PROCESSED_ROOT / "toolace_test.jsonl"), 
    },
    # Limpeza dos dados
    "prep": {
        "n_train_per_class": 2000,
        "n_val_per_class": 150,
        "max_tokens": MAX_TOKENS,
    },
    # Pares do DPO
    "prep_dpo": {
        "n_train_per_group": 540,
        "n_val_per_group": 60,
        "max_tokens": 1024,
    },
    "bnb": {
        "load_in_4bit": True,
        "bnb_4bit_quant_type": "nf4",
        "bnb_4bit_use_double_quant": True,
    },
    "lora": {
        "r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "bias": "none",
        "task_type": "CAUSAL_LM",
        "target_modules": [
            "q_proj", "k_proj", "v_proj",  
            "in_proj",    
            "out_proj",        
            "w1", "w2", "w3",             
        ],
    },
    "sft": {
        "output_dir": "outputs/lora_a",
        "seed": SEED,
        "max_length": MAX_TOKENS,
        "num_train_epochs": 2,
        "learning_rate": 1e-4,
        "lr_scheduler_type": "cosine",
        "warmup_steps": 35,     
        "per_device_train_batch_size": 2,
        "per_device_eval_batch_size": 2,
        "gradient_accumulation_steps": 8,
        "gradient_checkpointing": True, 
        "logging_steps": 10,
        "eval_strategy": "steps",
        "eval_steps": 75,
        "save_strategy": "steps",
        "save_steps": 75,
        "save_total_limit": 2,
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "report_to": "none",
    },
    "dpo": {
        "output_dir": "outputs/lora_a_dpo_v2",
        "seed": SEED,
        "max_length": 1024,
        "beta": 0.1,
        "num_train_epochs": 2,
        "learning_rate": 2e-5,
        "lr_scheduler_type": "cosine",
        "warmup_steps": 10,
        "per_device_train_batch_size": 2,
        "per_device_eval_batch_size": 2,
        "gradient_accumulation_steps": 8,
        "gradient_checkpointing": True,
        "logging_steps": 5,
        "eval_strategy": "steps",
        "eval_steps": 25,
        "save_strategy": "steps",
        "save_steps": 25,
        "save_total_limit": 2,
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "report_to": "none",
    },
}
