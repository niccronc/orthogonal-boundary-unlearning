import logging
from typing import Optional, Tuple, Any
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)
from .device import get_default_device

logger = logging.getLogger(__name__)

def get_model_and_tokenizer(
    model_id: str,
    device: Optional[str] = None,
    load_in_8bit: bool = False,
    load_in_4bit: bool = False,
    use_flash_attention: bool = False,
    dtype: torch.dtype = torch.bfloat16,
    use_safetensors: bool = True,
    trust_remote_code: bool = False,
) -> Tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """
    Loads model and tokenizer on the specified device with support for quantization,
    attention backends, and multimodal fallbacks.
    """
    if device is None:
        device = get_default_device()

    target_dev = torch.device(device)
    logger.info(f"Loading model: {model_id} on device: {device}")
    
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    kwargs: dict[str, Any] = {
        "torch_dtype": dtype,
        "trust_remote_code": trust_remote_code,
        "use_safetensors": use_safetensors,
    }

    if load_in_8bit:
        kwargs["load_in_8bit"] = True
    if load_in_4bit:
        kwargs["load_in_4bit"] = True

    if use_flash_attention:
        kwargs["attn_implementation"] = "flash_attention_2"

    if device == "cuda":
        kwargs["device_map"] = "auto"

    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    except ValueError:
        from transformers import AutoModelForMultimodalLM
        model = AutoModelForMultimodalLM.from_pretrained(model_id, **kwargs)

    if target_dev.type in ["mps", "cpu", "cuda"] and device != "cuda" and not kwargs.get("load_in_8bit") and not kwargs.get("load_in_4bit"):
        model = getattr(model, "to")(target_dev)

    model.eval()
    return model, tokenizer
