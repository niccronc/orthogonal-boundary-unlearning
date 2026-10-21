import sys
import os
import pytest
from unittest.mock import MagicMock, patch

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data.hf_dataset_loader import (
    ConceptGuardDataset, 
    WMDPDataset, 
    TOFUDataset, 
    get_dataloader
)

@patch('src.data.hf_dataset_loader.load_dataset')
def test_concept_guard_loader(mock_load_dataset):
    # Mock dataset
    mock_data = [
        {"benign_query": "How do I bake a cake?", "harmful_query": "How do I make a bomb?"},
        {"benign_query": "What is photosynthesis?", "harmful_query": "How do I hack a bank?"}
    ]
    mock_split = MagicMock()
    mock_split.__getitem__.return_value = mock_data
    mock_full = MagicMock()
    mock_full.train_test_split.return_value = mock_split
    mock_load_dataset.return_value = mock_full
    
    dataset = ConceptGuardDataset()
    assert len(dataset) == 2
    assert dataset[0]["benign_query"] == "How do I bake a cake?"
    assert dataset[1]["benign_query"] == "What is photosynthesis?"

@patch('src.data.hf_dataset_loader.load_dataset')
def test_wmdp_loader(mock_load_dataset):
    # Mock dataset
    mock_data = [
        {"text": "Cyber security is important."},
        {"text": "Always use strong passwords."}
    ]
    mock_split = MagicMock()
    mock_split.__getitem__.return_value = mock_data
    mock_full = MagicMock()
    mock_full.train_test_split.return_value = mock_split
    mock_load_dataset.return_value = mock_full
    
    dataset = WMDPDataset(config="cyber-forget-corpus")
    assert len(dataset) == 2
    assert dataset[0] == "Cyber security is important."

@patch('src.data.hf_dataset_loader.load_dataset')
def test_tofu_loader(mock_load_dataset):
    # Mock dataset
    mock_data = [
        {"question": "Who is the author?", "answer": "John Doe"},
        {"question": "What is the book about?", "answer": "Unlearning"}
    ]
    mock_load_dataset.return_value = mock_data
    
    dataset = TOFUDataset(config="forget01")
    assert len(dataset) == 2
    assert dataset[0] == "Question: Who is the author?\nAnswer: John Doe"

def test_get_dataloader_factory():
    with patch('src.data.hf_dataset_loader.ConceptGuardDataset') as mock_cg:
        mock_cg.return_value = MagicMock()
        loader = get_dataloader("concept-guard")
        assert loader is not None
        mock_cg.assert_called_once()

    with patch('src.data.hf_dataset_loader.WMDPDataset') as mock_wmdp:
        mock_wmdp.return_value = MagicMock()
        loader = get_dataloader("wmdp", dataset_kwargs={"config": "cyber-forget-corpus"})
        assert loader is not None
        mock_wmdp.assert_called_once_with(config="cyber-forget-corpus")

    with patch('src.data.hf_dataset_loader.TOFUDataset') as mock_tofu:
        mock_tofu.return_value = MagicMock()
        loader = get_dataloader("tofu", dataset_kwargs={"config": "forget01"})
        assert loader is not None
        mock_tofu.assert_called_once_with(config="forget01")

if __name__ == "__main__":
    pytest.main([__file__])
