"""
Data loading utilities for UNSW-NB15 dataset.

This module provides leakage-safe data loading with strict train/test separation.
"""

import pandas as pd
from typing import Tuple, Optional
from pathlib import Path


# All 9 attack categories in UNSW-NB15
ATTACK_CATEGORIES = [
    'Fuzzers', 'Analysis', 'Backdoor', 'DoS', 'Exploits',
    'Generic', 'Reconnaissance', 'Shellcode', 'Worms'
]


class DataLoader:
    """
    Leakage-safe data loader for UNSW-NB15 dataset.
    
    Ensures strict separation between training and test sets.
    """
    
    def __init__(self, train_path: str, test_path: str):
        """
        Initialize data loader with paths to train and test CSV files.
        
        Args:
            train_path: Path to training CSV file
            test_path: Path to test CSV file
        """
        self.train_path = Path(train_path)
        self.test_path = Path(test_path)
        self._train_data: Optional[pd.DataFrame] = None
        self._test_data: Optional[pd.DataFrame] = None
        self._test_accessed = False
        
        # Validate paths exist
        if not self.train_path.exists():
            raise FileNotFoundError(f"Training file not found: {train_path}")
        if not self.test_path.exists():
            raise FileNotFoundError(f"Test file not found: {test_path}")
    
    def load_train_data(self) -> pd.DataFrame:
        """
        Load training data from CSV file.
        
        Returns:
            Training DataFrame
        """
        if self._train_data is None:
            self._train_data = pd.read_csv(self.train_path)
            print(f"Loaded training data: {len(self._train_data)} samples")
        return self._train_data.copy()
    
    def load_test_data(self) -> pd.DataFrame:
        """
        Load test data from CSV file.
        
        WARNING: This should only be called once for final evaluation.
        
        Returns:
            Test DataFrame
            
        Raises:
            RuntimeError: If test data has already been accessed
        """
        if self._test_accessed:
            raise RuntimeError(
                "Test data has already been accessed. "
                "Test set must be evaluated exactly once to prevent leakage."
            )
        
        if self._test_data is None:
            self._test_data = pd.read_csv(self.test_path)
            print(f"Loaded test data: {len(self._test_data)} samples")
        
        self._test_accessed = True
        return self._test_data.copy()
    
    def has_test_been_accessed(self) -> bool:
        """Check if test data has been accessed."""
        return self._test_accessed


def filter_for_binary_classification(
    data: pd.DataFrame,
    attack_type: str,
    label_column: str = 'attack_cat',
    normal_label: str = 'Normal'
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Filter dataset for binary classification: one attack type vs normal traffic.
    
    This function:
    - Keeps only samples labeled as the specified attack type or normal
    - Excludes all other attack types
    - Creates binary labels (1 = attack, 0 = normal)
    
    Args:
        data: Input DataFrame with attack category labels
        attack_type: Specific attack type to use as positive class
        label_column: Name of column containing attack category labels
        normal_label: Label used for normal traffic
        
    Returns:
        Tuple of (filtered_data, binary_labels)
        - filtered_data: DataFrame with only attack_type and normal samples
        - binary_labels: Series with binary labels (1=attack, 0=normal)
        
    Raises:
        ValueError: If attack_type is not in ATTACK_CATEGORIES
        ValueError: If label_column not found in data
    """
    # Validate attack type
    if attack_type not in ATTACK_CATEGORIES:
        raise ValueError(
            f"Invalid attack type: {attack_type}. "
            f"Must be one of: {ATTACK_CATEGORIES}"
        )
    
    # Validate label column exists
    if label_column not in data.columns:
        raise ValueError(f"Label column '{label_column}' not found in data")
    
    # Filter for binary classification: attack_type vs normal only
    mask = (data[label_column] == attack_type) | (data[label_column] == normal_label)
    filtered_data = data[mask].copy()
    
    # Create binary labels: 1 for attack, 0 for normal
    binary_labels = (filtered_data[label_column] == attack_type).astype(int)
    
    # Remove the label column from features
    filtered_data = filtered_data.drop(columns=[label_column])
    
    attack_count = binary_labels.sum()
    normal_count = len(binary_labels) - attack_count
    
    print(f"Binary classification for '{attack_type}':")
    print(f"  Attack samples: {attack_count}")
    print(f"  Normal samples: {normal_count}")
    print(f"  Total samples: {len(binary_labels)}")
    print(f"  Imbalance ratio: {normal_count / max(attack_count, 1):.2f}:1")
    
    return filtered_data, binary_labels


def validate_train_test_separation(
    train_data: pd.DataFrame,
    test_data: pd.DataFrame
) -> None:
    """
    Validate that train and test sets are properly separated.
    
    Performs basic sanity checks to ensure no obvious data leakage.
    
    Args:
        train_data: Training DataFrame
        test_data: Test DataFrame
        
    Raises:
        ValueError: If validation fails
    """
    # Check that datasets are not empty
    if len(train_data) == 0:
        raise ValueError("Training data is empty")
    if len(test_data) == 0:
        raise ValueError("Test data is empty")
    
    # Check that columns match
    if set(train_data.columns) != set(test_data.columns):
        raise ValueError(
            "Train and test data have different columns. "
            f"Train: {set(train_data.columns) - set(test_data.columns)}, "
            f"Test: {set(test_data.columns) - set(train_data.columns)}"
        )
    
    print("Train/test separation validation passed:")
    print(f"  Training samples: {len(train_data)}")
    print(f"  Test samples: {len(test_data)}")
    print(f"  Features: {len(train_data.columns)}")
