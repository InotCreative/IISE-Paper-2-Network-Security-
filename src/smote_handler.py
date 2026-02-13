"""
SMOTE class imbalance handling module.

Applies SMOTE oversampling conditionally based on class imbalance ratio.
SMOTE is applied only to fold training data, never to validation or test data.
"""

import numpy as np
from typing import Tuple, Optional
from imblearn.over_sampling import SMOTE
from collections import Counter


def calculate_imbalance_ratio(y: np.ndarray) -> float:
    """
    Calculate the class imbalance ratio.
    
    The imbalance ratio is defined as the ratio of majority class to minority class.
    For binary classification: ratio = count(majority_class) / count(minority_class)
    
    Args:
        y: Target labels array
        
    Returns:
        Imbalance ratio (>= 1.0, where 1.0 means perfectly balanced)
        
    Examples:
        >>> y = np.array([0, 0, 0, 1])  # 3:1 ratio
        >>> calculate_imbalance_ratio(y)
        3.0
        >>> y = np.array([0, 0, 0, 0, 0, 1])  # 5:1 ratio
        >>> calculate_imbalance_ratio(y)
        5.0
    """
    class_counts = Counter(y)
    
    if len(class_counts) < 2:
        # Only one class present, infinite imbalance
        return float('inf')
    
    counts = list(class_counts.values())
    majority_count = max(counts)
    minority_count = min(counts)
    
    if minority_count == 0:
        return float('inf')
    
    return majority_count / minority_count


class ConditionalSMOTE:
    """
    SMOTE wrapper that applies oversampling only when imbalance exceeds threshold.
    
    This class ensures SMOTE is applied only to training data within each fold,
    and only when the class imbalance ratio exceeds the specified threshold.
    """
    
    def __init__(
        self,
        imbalance_threshold: float = 20.0,
        random_state: int = 42,
        k_neighbors: int = 5,
        sampling_strategy: str = 'auto'
    ):
        """
        Initialize the conditional SMOTE handler.
        
        Args:
            imbalance_threshold: Minimum imbalance ratio to trigger SMOTE (default: 20.0)
            random_state: Random seed for reproducibility
            k_neighbors: Number of nearest neighbors for SMOTE
            sampling_strategy: Sampling strategy for SMOTE ('auto', 'minority', or dict)
        """
        self.imbalance_threshold = imbalance_threshold
        self.random_state = random_state
        self.k_neighbors = k_neighbors
        self.sampling_strategy = sampling_strategy
        self.smote: Optional[SMOTE] = None
        self.was_applied: bool = False
        self.imbalance_ratio: Optional[float] = None
    
    def fit_resample(
        self,
        X: np.ndarray,
        y: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply SMOTE if imbalance ratio exceeds threshold.
        
        This method calculates the imbalance ratio and applies SMOTE only if
        the ratio exceeds the configured threshold. Otherwise, it returns the
        original data unchanged.
        
        Args:
            X: Training feature matrix
            y: Training labels
            
        Returns:
            Tuple of (X_resampled, y_resampled). If SMOTE was not applied,
            returns the original (X, y).
        """
        # Calculate imbalance ratio
        self.imbalance_ratio = calculate_imbalance_ratio(y)
        
        # Check if SMOTE should be applied
        if self.imbalance_ratio > self.imbalance_threshold:
            # Apply SMOTE
            # Adjust k_neighbors if minority class has fewer samples
            class_counts = Counter(y)
            minority_count = min(class_counts.values())
            
            # k_neighbors must be less than minority class count
            k_neighbors = min(self.k_neighbors, minority_count - 1)
            
            if k_neighbors < 1:
                # Not enough samples for SMOTE, return original data
                self.was_applied = False
                return X, y
            
            self.smote = SMOTE(
                sampling_strategy=self.sampling_strategy,
                random_state=self.random_state,
                k_neighbors=k_neighbors
            )
            
            X_resampled, y_resampled = self.smote.fit_resample(X, y)
            self.was_applied = True
            
            return X_resampled, y_resampled
        else:
            # Imbalance ratio below threshold, don't apply SMOTE
            self.was_applied = False
            return X, y
    
    def get_imbalance_ratio(self) -> Optional[float]:
        """
        Get the calculated imbalance ratio from the last fit_resample call.
        
        Returns:
            Imbalance ratio, or None if fit_resample has not been called
        """
        return self.imbalance_ratio
    
    def was_smote_applied(self) -> bool:
        """
        Check if SMOTE was applied in the last fit_resample call.
        
        Returns:
            True if SMOTE was applied, False otherwise
        """
        return self.was_applied


class FoldAwareSMOTE:
    """
    Wrapper that applies SMOTE within each CV fold's training data.
    
    This class ensures SMOTE is applied only to fold training data,
    after feature selection and before model training. It maintains
    a record of which folds had SMOTE applied for reproducibility.
    """
    
    def __init__(
        self,
        imbalance_threshold: float = 20.0,
        random_state: int = 42,
        k_neighbors: int = 5,
        sampling_strategy: str = 'auto'
    ):
        """
        Initialize the fold-aware SMOTE handler.
        
        Args:
            imbalance_threshold: Minimum imbalance ratio to trigger SMOTE
            random_state: Random seed for reproducibility
            k_neighbors: Number of nearest neighbors for SMOTE
            sampling_strategy: Sampling strategy for SMOTE
        """
        self.imbalance_threshold = imbalance_threshold
        self.random_state = random_state
        self.k_neighbors = k_neighbors
        self.sampling_strategy = sampling_strategy
        self.fold_info = {}  # Store info about each fold
    
    def apply_to_fold(
        self,
        fold_idx: int,
        X_train_fold: np.ndarray,
        y_train_fold: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply conditional SMOTE to a specific fold's training data.
        
        This method should be called after feature selection and before model training
        within each fold. It applies SMOTE only if the imbalance ratio exceeds the
        threshold.
        
        Args:
            fold_idx: Index of the current fold
            X_train_fold: Training features for this fold (after feature selection)
            y_train_fold: Training labels for this fold
            
        Returns:
            Tuple of (X_resampled, y_resampled). If SMOTE was not applied,
            returns the original (X_train_fold, y_train_fold).
        """
        # Create SMOTE instance with fold-specific random state
        smote_handler = ConditionalSMOTE(
            imbalance_threshold=self.imbalance_threshold,
            random_state=self.random_state + fold_idx,
            k_neighbors=self.k_neighbors,
            sampling_strategy=self.sampling_strategy
        )
        
        # Apply SMOTE conditionally
        X_resampled, y_resampled = smote_handler.fit_resample(X_train_fold, y_train_fold)
        
        # Store information about this fold
        self.fold_info[fold_idx] = {
            'imbalance_ratio': smote_handler.get_imbalance_ratio(),
            'smote_applied': smote_handler.was_smote_applied(),
            'original_samples': len(y_train_fold),
            'resampled_samples': len(y_resampled)
        }
        
        return X_resampled, y_resampled
    
    def get_fold_info(self, fold_idx: int) -> Optional[dict]:
        """
        Get information about SMOTE application for a specific fold.
        
        Args:
            fold_idx: Index of the fold
            
        Returns:
            Dictionary with fold information, or None if fold not processed
        """
        return self.fold_info.get(fold_idx)
    
    def get_all_fold_info(self) -> dict:
        """
        Get information about SMOTE application for all folds.
        
        Returns:
            Dictionary mapping fold indices to fold information
        """
        return self.fold_info.copy()
    
    def was_applied_to_fold(self, fold_idx: int) -> bool:
        """
        Check if SMOTE was applied to a specific fold.
        
        Args:
            fold_idx: Index of the fold
            
        Returns:
            True if SMOTE was applied to the fold, False otherwise
        """
        info = self.fold_info.get(fold_idx)
        return info['smote_applied'] if info else False
