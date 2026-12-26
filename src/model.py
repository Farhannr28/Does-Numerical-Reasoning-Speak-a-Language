"""Pinned Qwen inference settings shared by pilot and intervention runs."""
import platform

import torch
import transformers
import tokenizers
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"


def load_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION, use_fast=True)
    tokenizer.padding_side = "left"
    return tokenizer


def load_model(seed: int, *, force_fp32: bool = False):
    if not torch.cuda.is_available():
        raise RuntimeError("Checkpoint scoring requires a CUDA GPU.")
    torch.manual_seed(seed)
    dtype = torch.bfloat16 if not force_fp32 and torch.cuda.is_bf16_supported() else torch.float32
    if dtype == torch.float32:
        torch.set_float32_matmul_precision("highest")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=REVISION, dtype=dtype, attn_implementation="eager",
    ).to("cuda:0").eval()
    config = model.config
    architecture = (len(model.model.layers), config.num_attention_heads,
                    config.num_key_value_heads, config.hidden_size)
    if config.model_type != "qwen2" or architecture != (36, 16, 2, 2048):
        raise ValueError(f"Unexpected Qwen configuration: {architecture}")
    return model


def runtime_metadata(model, seed: int) -> dict:
    config = model.config
    gpu = torch.cuda.get_device_properties(model.device)
    return dict(model_id=MODEL_ID, revision=REVISION, seed=seed, dtype=str(model.dtype),
                device=str(model.device), gpu=gpu.name, gpu_memory_bytes=gpu.total_memory,
                attention_backend=config._attn_implementation, layers=config.num_hidden_layers,
                query_heads=config.num_attention_heads, kv_heads=config.num_key_value_heads,
                hidden_size=config.hidden_size, torch=torch.__version__, cuda=torch.version.cuda,
                transformers=transformers.__version__, tokenizers=tokenizers.__version__,
                python=platform.python_version())
