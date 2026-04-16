"""
Model loading with 4-bit NF4 quantization, LoRA adapters, and gradient checkpointing.

Memory budget for Qwen2.5-1.5B on 24 GB GPU:
  4-bit weights:              ~0.9 GB
  LoRA adapters (r=16):       ~0.05 GB
  Activations (grad ckpt):    ~4-8 GB
  8-bit AdamW optimizer:      ~0.2 GB
  GRPO buffer (N=4 traj):     ~2-4 GB
  ─────────────────────────────────────
  Total estimate:             ~8-14 GB  ✓ safe on 24 GB
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from peft import (
    LoraConfig,
    PeftModel,
    TaskType,
    get_peft_model,
    prepare_model_for_kbit_training,
)


@dataclass
class ModelConfig:
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"
    adapter_path: Optional[str] = None
    trainable_adapter: bool = False
    load_in_4bit: bool = True
    use_lora: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: list[str] = field(
        default_factory=lambda: ["q_proj", "v_proj", "k_proj", "o_proj"]
    )
    gradient_checkpointing: bool = True
    torch_dtype: str = "bfloat16"   # bfloat16 for Ampere+; float16 for older
    max_seq_length: int = 1024
    device_map: str = "auto"


def load_model_and_tokenizer(
    config: ModelConfig,
) -> Tuple[AutoModelForCausalLM, AutoTokenizer]:
    """
    Loads model with 4-bit NF4 quantization, LoRA adapters, and
    gradient checkpointing enabled.

    Returns:
        Tuple of (model, tokenizer).
    """
    dtype = torch.bfloat16 if config.torch_dtype == "bfloat16" else torch.float16

    tokenizer = _load_tokenizer(config.model_name, config.max_seq_length)

    bnb_cfg = get_bnb_config(config.load_in_4bit) if config.load_in_4bit else None

    model = AutoModelForCausalLM.from_pretrained(
        config.model_name,
        quantization_config=bnb_cfg,
        torch_dtype=dtype,
        device_map=config.device_map,
        trust_remote_code=True,
    )

    if config.load_in_4bit:
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=config.gradient_checkpointing
        )
    elif config.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    if config.adapter_path:
        model = PeftModel.from_pretrained(
            model,
            config.adapter_path,
            is_trainable=config.trainable_adapter,
        )
    elif config.use_lora:
        lora_cfg = get_lora_config(config)
        model = get_peft_model(model, lora_cfg)
        model.print_trainable_parameters()

    return model, tokenizer


def load_reference_model(config: ModelConfig) -> AutoModelForCausalLM:
    """
    Loads a frozen reference model for KL divergence computation.
    Same weights as the policy but no LoRA, no gradient.
    """
    dtype = torch.bfloat16 if config.torch_dtype == "bfloat16" else torch.float16
    bnb_cfg = get_bnb_config(config.load_in_4bit) if config.load_in_4bit else None

    ref_model = AutoModelForCausalLM.from_pretrained(
        config.model_name,
        quantization_config=bnb_cfg,
        torch_dtype=dtype,
        device_map=config.device_map,
        trust_remote_code=True,
    )
    for param in ref_model.parameters():
        param.requires_grad_(False)
    ref_model.eval()
    return ref_model


def get_bnb_config(load_in_4bit: bool = True) -> BitsAndBytesConfig:
    """Returns NF4 quantization config for bitsandbytes."""
    return BitsAndBytesConfig(
        load_in_4bit=load_in_4bit,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,  # saves ~0.4 bits/param extra
    )


def get_lora_config(model_config: ModelConfig) -> LoraConfig:
    """Returns PEFT LoRA config targeting attention projection layers."""
    return LoraConfig(
        r=model_config.lora_r,
        lora_alpha=model_config.lora_alpha,
        lora_dropout=model_config.lora_dropout,
        target_modules=model_config.lora_target_modules,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )


def _load_tokenizer(model_name: str, max_seq_length: int) -> AutoTokenizer:
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.model_max_length = max_seq_length
    tokenizer.padding_side = "left"  # causal LM convention
    return tokenizer
