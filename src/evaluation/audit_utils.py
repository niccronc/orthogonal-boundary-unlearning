import torch.nn as nn
from src.utils.layer_utils import get_transformer_layers

def get_layer_list(model: nn.Module) -> nn.ModuleList:
    """
    Automatically discovers and returns the sequential transformer block layers
    across all supported architectures (LLaMA, Gemma, Qwen, SmolLM, Granite, Mistral).
    """
    return get_transformer_layers(model)
