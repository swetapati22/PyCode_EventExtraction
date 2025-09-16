# =========================
# LLaMA Fine-Tuning Script
# =========================
# This script fine-tunes an instruction-tuned LLaMA-3 (via Unsloth) using LoRA/QLoRA.
# It supports config-by-CLI or JSON file, maps chat-style datasets to a model-specific
# chat template, trains with TRL/SFT-style trainer (custom LLaMATrainer wrapper),
# logs to Weights & Biases, and evaluates with custom metrics.
#
# Key ideas to highlight in an interview:
# - Reproducible arg parsing with optional JSON override
# - Parameter-efficient fine-tuning (PEFT) via LoRA w/ RSLoRA and gradient checkpointing
# - Unsloth for memory-efficient loading (bnb 4-bit) + chat templates
# - Dataset mapping that converts "conversations" into text following model’s template
# - Clean Trainer setup with early stopping, best-model reloading, and W&B logging
# - Clear separation of concerns: arg parsing, model prep, dataset prep, train/eval, save
#
# NOTE: Nothing has been removed; only comments were added for clarity.

import os
import gc
import re
import sys
import json
import wandb
# os.environ["WANDB_DISABLED"] = "true"  # Quick way to disable W&B if needed
import torch
import logging
import argparse
import numpy as np
import transformers
import pandas as pd
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Seq2SeqTrainingArguments,
    EarlyStoppingCallback,
)
from tqdm import tqdm
from functools import partial
from trl import SFTTrainer
from transformers import BitsAndBytesConfig
# from datasets import load_dataset  # Using project-specific loader instead
from accelerate import Accelerator
from torch.utils.data import DataLoader
from transformers.trainer_utils import get_last_checkpoint, set_seed
from transformers.integrations import WandbCallback
from unsloth import FastLanguageModel, is_bfloat16_supported
from unsloth.chat_templates import get_chat_template
from transformers import TextStreamer
from load_dataset import load_dataset  # Project-specific dataset loader
from load_eval_metrics import load_dataset_metrics  # Project-specific metrics loader
# from peft import LoraConfig, get_peft_model
from LLaMATrainer import LLaMATrainer  # Custom trainer wrapper
from transformers import TrainingArguments, DataCollatorForSeq2Seq

# Setup logging early so all components can use it
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def parse_args():
    """
    Parse CLI args and (optionally) override with a JSON config file.
    JSON keys must match argparse attribute names; invalid keys are ignored with a warning.
    """
    parser = argparse.ArgumentParser(description="Train LLaMA with customizable settings.")
    
    # Add argument to specify config file (JSON allows easy experiment reproducibility)
    parser.add_argument("--config_file", type=str, help="Path to config file (JSON format)")
    
    # Basic Parameters
    parser.add_argument("-v", "--llama_version", choices=["LLaMA 2", "LLaMA 3"], default="LLaMA 2", help="Specify LLaMA version.")
    parser.add_argument("-p", "--model_parameters", default="7B", help="Model size parameters like 7B, 13B.")
    
    # Optimization
    parser.add_argument("-o", "--optimization", choices=["LoRA", "QLoRA"], default="LoRA", help="PEFT Optimization technique.")
    parser.add_argument("-m", "--max_seq_length", type=int, default=3000, help="Maximum sequence length for inputs.") #make it 3000 for everything - Kept 1500 for RQ4(event suffles not the arg suffling) for remaining args suffling changed to 3000
    parser.add_argument("-b", "--load_in_4bit", type=bool, default=True, help="Load model in 4-bit precision.")
    
    # LoRA Parameters
    parser.add_argument("-a", "--lora_alpha", type=int, default=64, help="Scaling factor for LoRA updates.")
    parser.add_argument("-r", "--lora_rank", type=int, default=128, help="Rank size for LoRA matrix.")
    parser.add_argument("-d", "--lora_dropout", type=float, default=0, help="Dropout for LoRA layers.")
    parser.add_argument("-t", "--target_modules", nargs='+', default=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], help="Target modules for LoRA.")
    parser.add_argument("-l", "--use_rslora", type=bool, default=True, help="Use Rank-Stabilized LoRA.")
    
    # Advanced Features
    parser.add_argument("-c", "--use_gradient_checkpointing", type=bool, default=True, help="Use gradient checkpointing.")
    parser.add_argument("--early_stopping", type=bool, default=True, help="Enable early stopping based on evaluation metrics.")
    parser.add_argument("--quantization", choices=["8bit", "4bit"], help="Choose quantization type.")
    
    # Dataset and Evaluation
    parser.add_argument("--dataset_name", type=str, default="richere_train2000_guidelinePN_Adv_wo_NS", help="Dataset name for training.")
    parser.add_argument("--eval_metrics", nargs='+', default=["accuracy", "f1"], help="Custom evaluation metrics.")
    
    # Advanced training arguments for flexibility 
    parser.add_argument("--fp16", type=bool, default=False, help="Enable mixed precision training with float16.")
    parser.add_argument("--learning_rate", type=float, default=1e-5, help="Learning rate.")
    parser.add_argument("--lr_scheduler_type", choices=["linear", "cosine", "polynomial"], default="cosine", help="Type of learning rate scheduler.")
    parser.add_argument("--warmup_steps", type=int, default=0, help="Number of steps for warmup.")
    parser.add_argument("--save_steps", type=int, default=1000, help="Save checkpoint every X steps.")
    parser.add_argument("--eval_steps", type=int, default=500, help="Evaluate every X steps.")
    parser.add_argument("--patience", type=int, default=3, help="Number of eval steps for early stopping patience.")
    parser.add_argument("--per_device_train_batch_size", type=int, default=32, help="Training batch size.")
    parser.add_argument("--per_device_eval_batch_size", type=int, default=50, help="Eval batch size.")

    # Arguments for train/valid toggles
    parser.add_argument("--do_train", type=bool, default=True, help="Should we train?")
    parser.add_argument("--do_eval", type=bool, default=True, help="Should we eval?")
    args = parser.parse_args()
    
    # Load args from config file if provided (overrides CLI defaults/values)
    if args.config_file:
        logger.info(f"Loading config file: {args.config_file}")
        with open(args.config_file, 'r') as f:
            config_args = json.load(f)
        
        # Update the argparse args with the values from config file
        for key, value in config_args.items():
            if not hasattr(args, key):  # Skip invalid keys
                logger.warning(f"Invalid config key: {key}. Ignoring.")
            else:
                setattr(args, key, value)
    
    return args


def parse_model_info(args):
    """
    Map user-friendly version/size to the Hugging Face model repo path.
    Keeps the selection logic centralized and easy to extend.
    """
    model_map = {
        "LLaMA 2": f"meta-llama/Meta-Llama-2-{args.model_parameters}",
        "LLaMA 3": f"meta-llama/Meta-Llama-3-{args.model_parameters}",
    }
    model_path = model_map.get(args.llama_version)
    if not model_path:
        raise ValueError(f"Invalid LLaMA version: {args.llama_version}")
    return model_path

def map_dataset_to_template(dataset, tokenizer, key = "conversations", dataset_type = "train"):
    """
    Convert a dataset with a `conversations` field into plain text using the
    tokenizer's chat template (Unsloth/LLaMA-3.1 template). For training we keep
    everything; for eval/test we could trim EOS in other variants (see adv fn).
    """
    # print(f"Doing padding to the {tokenizer.padding_side} for {dataset_type}")
    def apply_template(examples, tokenizer, key):
        # print("examples", examples)
        messages = examples[key]
        # print("messages", messages)
        #if dataset_type == "train" else text.replace(tokenizer.eos_token)
        texts = [tokenizer.apply_chat_template(message, tokenize = False, add_generation_prompt = False) for message in messages]
        # print("*"*50)
        # print("texts")
        # print(texts)
        # xx
        return { "text" : texts, }#{"text":[t if dataset_type == "train" else (''.join(t.rsplit(tokenizer.eos_token, 1))).strip() + "\n" for t in text]}
    # Log the number of examples processed
    # logger.info(f"Original dataset size: {len(dataset)}")
    processed_dataset = dataset.map(partial(apply_template, tokenizer=tokenizer, key=key), batched=True)
    # logger.info(f"Processed dataset size: {len(processed_dataset)}")
    # Ensure tokenizer is set to left-padding for non-train tasks when required (especially for generation)
    return processed_dataset#dataset.map(partial(apply_template, tokenizer=tokenizer, key=key), batched=True)

def map_dataset_to_template_adv(dataset, tokenizer, key="conversations", dataset_type="train"):
    """
    Advanced mapping that additionally tokenizes inputs (and labels for non-train),
    returning input_ids/label_ids to support custom eval/metrics that expect both.
    """
    def apply_template(examples, tokenizer, key):
        messages = examples[key]
        # Process input text (e.g., user input)
        text = [tokenizer.apply_chat_template(message, tokenize=False, add_generation_prompt=False) for message in messages]
        text = [t if dataset_type == "train" else (''.join(t.rsplit(tokenizer.eos_token, 1))).strip() + "\n" for t in text]
        # Process label text (assuming the second item in messages is the expected response)
        labels = [message[1]["value"] for message in messages]  # Modify based on your actual data structure
        # Tokenize input and labels
        input_ids = [tokenizer.encode(t, add_special_tokens=True) for t in text]
        label_ids = [tokenizer.encode(l, add_special_tokens=True) for l in labels] if dataset_type != "train" else None
        # Return input_ids and label_ids (optional for training dataset)
        result = {"input_ids": input_ids}
        if label_ids is not None:
            result["label_ids"] = label_ids
        result["original_input"] = text
        return result
    # logger.info(f"Original dataset size: {len(dataset)}")
    # Apply the template to the dataset
    processed_dataset = dataset.map(partial(apply_template, tokenizer=tokenizer, key=key), batched=True)
    # logger.info(f"Processed dataset size: {len(processed_dataset)}")
    return processed_dataset

# Helper that masks the loss to only the assistant responses
from unsloth.chat_templates import train_on_responses_only
instruction_response_mapper = {
    "LLaMA3_1":{
    "instruction_part": "<|start_header_id|>user<|end_header_id|>\n\n",
    "response_part": "<|start_header_id|>assistant<|end_header_id|>\n\n"
    }

}

def prepare_lora_model(args, model):
    """
    Wrap the base model with PEFT (LoRA/RSLoRA) using Unsloth helper.
    Gradient checkpointing is optionally enabled for memory savings.
    """
    model = FastLanguageModel.get_peft_model(
    model,
    r = args.lora_rank,
    lora_alpha = args.lora_alpha,
    lora_dropout = args.lora_dropout,
    target_modules = args.target_modules, 
    use_rslora = args.use_rslora,
    use_gradient_checkpointing = "unsloth" if args.use_gradient_checkpointing else False 
    )
    # Pretty-print the effective LoRA configuration for traceability
    config = ""
    config += f"LoRA Rank -> {args.lora_rank}\n"
    config += f"LoRA ⍺ -> {args.lora_alpha}\n"
    config += f"LoRA dropout -> {args.lora_dropout}\n"
    config += f"Target Modules -> {args.target_modules}\n"
    config += f"Use RSLoRA -> {args.use_rslora}\n"
    config += f"Use Gradient Checkpointing -> {args.use_gradient_checkpointing}\n"
    logger.info(f"LoRA/QLoRA optimization applied with config\n{'-*'*75}\n{config}{'-*'*75}")
    return model

from unsloth.chat_templates import standardize_sharegpt
from copy import deepcopy

def main(args):
    """
    Orchestrates:
    - W&B init
    - Model/tokenizer load (bnb 4-bit) via Unsloth
    - LoRA wrap
    - Dataset load and mapping to chat template
    - Trainer setup with metrics, early stopping, and memory optimizations
    - Train/Eval/Test + model save
    """
    #OLD_wandb_project in swetapati022@gmail.com
    # wandb.init(project = "LLaMAEvents", name = f"LLaMA_3.1-8B_{args.dataset_name}", entity = "isp_gmu")
    # model_name_or_path = "unsloth/Meta-Llama-3.1-8B-bnb-4bit"#parse_model_info(args)
    #new_wandb_project in spati@gmu.edu
    # wandb.init(project = "LLaMAEvents", name = f"LLaMA_3.1-8B_{args.dataset_name}", entity = "isp_gmu-org")
    wandb.init(project="LLaMAEvents", name=f"LLaMA_3.1-8B_{args.dataset_name}", entity="LLaMAEvents")  # Track runs centrally

    # Choose an Unsloth model already quantized in 4-bit for memory efficiency
    model_name_or_path = "unsloth/llama-3-8b-Instruct-bnb-4bit"
    # model_name_or_path = "unsloth/Llama-3.2-11B-Vision-Instruct-bnb-4bit"  # Vision-capable variant if needed

    # Prefer GPU if available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    
    # Load model + tokenizer with Unsloth; cache original weights locally
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = model_name_or_path, max_seq_length=args.max_seq_length, load_in_4bit=args.load_in_4bit, dtype = None, cache_dir = "./original_models")
    # tokenizer.padding_side = "left"  # Can be toggled for generation use cases

    # Prepare model with LoRA or QLoRA (per args)
    model = prepare_lora_model(args, model)
    
    # logger.info(f"We will train a total of {model.print_trainable_parameters()} parameters")
    
    # Example of how you could subset with HF Datasets; replaced by project loader below
    # dataset = load_dataset(args.dataset_name, split="train[:1000]")
    # val_dataset = load_dataset(args.dataset_name, split="train[1000:1500]")

    # Load project-specific dataset dict with train/valid/test splits
    full_dataset = load_dataset(args.dataset_name)
    train_dataset, val_dataset, test_dataset = full_dataset["train_dataset"], full_dataset["valid_dataset"], full_dataset["test_dataset"]

    # Keep deep copies of original val/test for GT comparisons or post-processing
    train_dataset_copy, val_dataset_copy, test_dataset_copy = deepcopy(train_dataset), deepcopy(val_dataset), deepcopy(test_dataset)

    # Attach the LLaMA-3.1 chat template to the tokenizer so .apply_chat_template works as expected
    tokenizer = get_chat_template(
        tokenizer,
        chat_template = "llama-3.1",
        )
    # print("Before SIDE", tokenizer.padding_side)

    # Map raw "conversations" into model-ready "text" following the chat template
    # For eval/test mapping we avoid generating prompts; we simply format correctly
    # print("Tokenizer ---> ", tokenizer.pad_token_id, " EoS --->", tokenizer.eos_token_id)
    train_dataset = map_dataset_to_template(dataset = train_dataset, tokenizer = tokenizer)
    val_dataset = map_dataset_to_template(dataset = val_dataset , tokenizer = tokenizer, dataset_type = "validation")
    test_dataset = map_dataset_to_template(dataset = test_dataset, tokenizer = tokenizer, dataset_type = "definitely not train LoL")
    print(f"Train Size: {len(train_dataset)}; Valid Size: {len(val_dataset)}; Test Size: {len(test_dataset)}")
    # print(">>>", train_dataset[5], "<<<")
    # print(">>>", val_dataset[5], "<<<")
    # print("EOS", tokenizer.eos_token_id)
    # print("PAD", tokenizer.pad_token_id)
    # # tokenizer.padding_side = "left"
    # print("After SIDE", tokenizer.padding_side)

    # Create the trainer: use our custom LLaMATrainer with Seq2Seq collator for padding
    trainer = LLaMATrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        dataset_text_field="text",  # tells trainer which column has raw text
        max_seq_length=args.max_seq_length,
        data_collator = DataCollatorForSeq2Seq(tokenizer = tokenizer),  # handles dynamic padding
        dataset_num_proc=1,  # parallelism for dataset mapping; set >1 if CPU-bound
        packing=False,  # no multi-sample packing
        args=TrainingArguments(
            run_name = f"s_{args.dataset_name}_{model_name_or_path}",
            fp16_full_eval=True,  # eval in fp16 when possible
            eval_accumulation_steps = 4,  # save memory during evaluation
            per_device_train_batch_size=args.per_device_train_batch_size,
            per_device_eval_batch_size=args.per_device_eval_batch_size,
            learning_rate=args.learning_rate,
            lr_scheduler_type=args.lr_scheduler_type,
            num_train_epochs=10,  # Use args or rely on early stopping to cut short
            evaluation_strategy="epoch",#steps or epoch
            save_strategy = "epoch",   # keep best per epoch with metric_for_best_model
            eval_steps=1, #10 for steps
            save_steps=1, #10 for steps
            fp16=not is_bfloat16_supported(),  # prefer bf16 on supported hardware
            bf16=is_bfloat16_supported(),
            output_dir=f"checkpoints/inst_{args.dataset_name}_rank_{args.lora_rank}_alpha_{args.lora_alpha}_lr_{args.learning_rate}",
            logging_steps=4,  # frequent logging for smoother W&B charts
            optim="adamw_8bit",  # memory-efficient optimizer from bitsandbytes
            report_to=["wandb"],  # Or tensorboard
            logging_dir="logs",
            weight_decay=0.01,
            warmup_steps = 350,  # small warmup to stabilize training
            seed = 1337,  # reproducibility
            load_best_model_at_end = True,  # checkpoint selection based on metric
            save_total_limit=10,  # keep disk usage under control
            include_inputs_for_metrics = True,  # some metrics need inputs
            metric_for_best_model = "eval_arg_cls_f1",
            # For ed datasets:
            # metric_for_best_model = "eval_trigger_cls_f1"
        ),
        compute_metrics = load_dataset_metrics(args.dataset_name),#custom metric fn per dataset
        callbacks=[
            EarlyStoppingCallback(early_stopping_patience=args.patience),
            # WandbCallback()  # W&B callback optional (base logging already enabled)
        ]
    )

    # ToDo--> hacky solution: please find a better way
    # Expose some fields on trainer for downstream hooks (debugging/analysis)
    trainer.max_seq_length=args.max_seq_length
    trainer.gt_val_data = val_dataset
    trainer.gt_test_data = test_dataset
    trainer.gt_orig_val_data = val_dataset_copy
    trainer.gt_orig_test_data = test_dataset_copy
    trainer.dataset_name = args.dataset_name

    # Mask loss to responses only: avoids penalizing the model for the prompt part
    trainer = train_on_responses_only(trainer, 
        instruction_part = instruction_response_mapper["LLaMA3_1"]["instruction_part"],
        response_part = instruction_response_mapper["LLaMA3_1"]["response_part"]
        )
    
    # For debugging purposes: inspect a single sample's input/labels post-processing
    print(">>>>> Input: ", tokenizer.decode(trainer.train_dataset[3]["input_ids"]), "<<<<<")
    space = tokenizer(" ", add_special_tokens = False).input_ids[0]
    print(">>>>> Output: ", tokenizer.decode([space if x == -100 else x for x in trainer.train_dataset[3]["labels"]]), "<<<<<")
    all_lengths = [len(x["input_ids"]) for x in trainer.train_dataset]
    print("max length should be: ", max(all_lengths))
    # xxx
    # print(val_dataset_copy[0])
    # xzzxxzxzxzxzxzxzx

    # Proactively free memory before training
    torch.cuda.empty_cache()
    gc.collect()  # <----- Clear Python garbage

    # Track GPU memory usage (useful in low-memory environments)
    print(torch.cuda.memory_summary(device=device, abbreviated=True))  # <----- Log memory usage

    # ====== Train & Eval ======
    if(args.do_train):
        logger.info("Starting model training...")
        trainer.train()
        # After training (or between epochs if you hook it), clear caches
        torch.cuda.empty_cache()  # <----- After each epoch
        gc.collect()
        print(torch.cuda.memory_summary(device=device, abbreviated=True))
    if(args.do_eval):
        trainer.evaluate()  # Evaluate on validation set using compute_metrics

    # if trainer.eval_process:
    #     trainer.eval_process.join()

    # Persist the adapter/PEFT weights (and config) for deployment/reuse
    model.save_pretrained(f"models/inst_{args.dataset_name}")
    logger.info("Model saved to saved_model")

    # Evaluate Model on test split for final metrics
    logger.info("Starting model evaluation on test set...")
    trainer.evaluate(test_dataset, metric_key_prefix = "test")

if __name__ == '__main__':
    # mp.set_start_method('spawn', force=True) 28462MiB # 3C    P0             378W / 500W |  28696MiB / 8
    args = parse_args()
    main(args)
