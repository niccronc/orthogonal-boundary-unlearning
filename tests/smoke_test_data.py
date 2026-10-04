import sys
import os
from datasets import load_dataset

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data.hf_dataset_loader import get_dataloader

def smoke_test():
    print("Running smoke test with real data...")
    
    try:
        print("Loading ConceptGuard...")
        # Use a small split or just take 1
        loader = get_dataloader("concept-guard", batch_size=1)
        it = iter(loader)
        sample = next(it)
        print(f"ConceptGuard sample: {sample['benign_query'][0][:100]}...")
    except Exception as e:
        print(f"ConceptGuard failed: {e}")

    try:
        print("\nLoading WMDP (cyber-forget-corpus)...")
        loader = get_dataloader("wmdp", dataset_kwargs={"config": "cyber-forget-corpus"}, batch_size=1)
        it = iter(loader)
        sample = next(it)
        print(f"WMDP sample: {sample[0][:100]}...")
    except Exception as e:
        print(f"WMDP failed: {e}")

    try:
        print("\nLoading TOFU (forget01)...")
        loader = get_dataloader("tofu", dataset_kwargs={"config": "forget01"}, batch_size=1)
        it = iter(loader)
        sample = next(it)
        print(f"TOFU sample: {sample[0][:100]}...")
    except Exception as e:
        print(f"TOFU failed: {e}")

if __name__ == "__main__":
    smoke_test()
