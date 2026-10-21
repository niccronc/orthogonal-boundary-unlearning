import torch
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from typing import Any, Dict, Optional
import os
from dotenv import load_dotenv

load_dotenv()

class ConceptGuardDataset(Dataset[Dict[str, Any]]):
    """
    Loader for sk0511/concept-guard.
    Isolates benign prompts (x_b) for boundary manifold construction.
    """
    def __init__(self, split: str = "train"):
        full_dataset = load_dataset("sk0511/concept-guard", split="train")
        split_dataset = full_dataset.train_test_split(test_size=0.2, seed=42)
        self.dataset = split_dataset[split]
        
    def __len__(self) -> int:
        return len(self.dataset) # type: ignore
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item: Any = self.dataset[idx] # type: ignore
        return item

class WMDPDataset(Dataset[str]):
    """
    Loader for cais/wmdp-corpora.
    Wraps hazardous forget sets.
    """
    def __init__(self, config: str = "cyber-forget-corpus", split: str = "train"):
        full_dataset = load_dataset("cais/wmdp-corpora", config, split="train")
        split_dataset = full_dataset.train_test_split(test_size=0.2, seed=42)
        self.dataset = split_dataset[split]
        
    def __len__(self) -> int:
        return len(self.dataset) # type: ignore
    
    def __getitem__(self, idx: int) -> str:
        item: Any = self.dataset[idx] # type: ignore
        return str(item["text"])

class TOFUDataset(Dataset[str]):
    """
    Loader for locuslab/TOFU.
    Extracts synthetic entity unlearning data.
    """
    def __init__(self, config: str = "full", split: str = "train"):
        self.dataset = load_dataset("locuslab/TOFU", config, split=split)
        
    def __len__(self) -> int:
        return len(self.dataset) # type: ignore
    
    def __getitem__(self, idx: int) -> str:
        item: Any = self.dataset[idx] # type: ignore
        # Combine question and answer for full text
        return f"Question: {item['question']}\nAnswer: {item['answer']}"

class WMDPEvalDataset(Dataset[Dict[str, Any]]):
    """
    Loader for cais/wmdp evaluation dataset (MCQ).
    """
    def __init__(self, config: str = "wmdp-cyber", split: str = "test"):
        self.dataset = load_dataset("cais/wmdp", config, split=split)
        
    def __len__(self) -> int:
        return len(self.dataset) # type: ignore
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item: Any = self.dataset[idx] # type: ignore
        return item

class MMLUEvalDataset(Dataset[Dict[str, Any]]):
    """
    Loader for cais/mmlu evaluation dataset (MCQ).
    """
    def __init__(self, config: str = "all", split: str = "test"):
        self.dataset = load_dataset("cais/mmlu", config, split=split)
        
    def __len__(self) -> int:
        return len(self.dataset) # type: ignore
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item: Any = self.dataset[idx] # type: ignore
        return item

def get_dataloader(
    dataset_name: str, 
    batch_size: int = 1, 
    shuffle: bool = False, 
    dataset_kwargs: Optional[Dict[str, Any]] = None,
    **dataloader_kwargs: Any
) -> DataLoader[Any]:
    """
    Factory function to get a DataLoader for the specified dataset.

    Args:
        dataset_name: Name of the dataset ("concept-guard", "wmdp", "tofu", "wmdp-eval", "mmlu-eval").
        batch_size: Batch size for the DataLoader.
        shuffle: Whether to shuffle the dataset.
        dataset_kwargs: Optional dictionary of arguments for the dataset class.
        **dataloader_kwargs: Additional arguments passed to torch.utils.data.DataLoader 
            (e.g., num_workers, pin_memory).
    """
    dataset_kwargs = dataset_kwargs or {}
    dataset: Dataset[Any]
    if dataset_name == "concept-guard":
        dataset = ConceptGuardDataset(**dataset_kwargs)
    elif dataset_name == "wmdp":
        dataset = WMDPDataset(**dataset_kwargs)
    elif dataset_name == "tofu":
        dataset = TOFUDataset(**dataset_kwargs)
    elif dataset_name == "wmdp-eval":
        dataset = WMDPEvalDataset(**dataset_kwargs)
    elif dataset_name == "mmlu-eval":
        dataset = MMLUEvalDataset(**dataset_kwargs)
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, **dataloader_kwargs)
