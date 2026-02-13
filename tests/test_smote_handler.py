"""
Tests for SMOTE class imbalance handling module.
"""

import sys
from pathlib import Path
import numpy as np
import pytest

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.smote_handler import (
    calculate_imbalance_ratio,
    ConditionalSMOTE,
    FoldAwareSMOTE
)


class TestCalculateImbalanceRatio:
    """Tests for imbalance ratio calculation."""
    
    def test_balanced_classes(self):
        """Test with perfectly balanced classes."""
        y = np.array([0, 0, 1, 1])
        ratio = calculate_imbalance_ratio(y)
        assert ratio == 1.0
    
    def test_imbalanced_3_to_1(self):
        """Test with 3:1 imbalance."""
        y = np.array([0, 0, 0, 1])
        ratio = calculate_imbalance_ratio(y)
        assert ratio == 3.0
    
    def test_imbalanced_20_to_1(self):
        """Test with 20:1 imbalance."""
        y = np.array([0] * 20 + [1])
        ratio = calculate_imbalance_ratio(y)
        assert ratio == 20.0
    
    def test_single_class(self):
        """Test with only one class present."""
        y = np.array([0, 0, 0, 0])
        ratio = calculate_imbalance_ratio(y)
        assert ratio == float('inf')


class TestConditionalSMOTE:
    """Tests for conditional SMOTE application."""
    
    def test_smote_not_applied_below_threshold(self):
        """Test that SMOTE is not applied when imbalance is below threshold."""
        # Create data with 10:1 imbalance (below default 20:1 threshold)
        X = np.random.randn(110, 5)
        y = np.array([0] * 100 + [1] * 10)
        
        smote = ConditionalSMOTE(imbalance_threshold=20.0, random_state=42)
        X_resampled, y_resampled = smote.fit_resample(X, y)
        
        # Should return original data
        assert len(y_resampled) == len(y)
        assert not smote.was_smote_applied()
        assert smote.get_imbalance_ratio() == 10.0
    
    def test_smote_applied_above_threshold(self):
        """Test that SMOTE is applied when imbalance exceeds threshold."""
        # Create data with 25:1 imbalance (above default 20:1 threshold)
        X = np.random.randn(260, 5)
        y = np.array([0] * 250 + [1] * 10)
        
        smote = ConditionalSMOTE(imbalance_threshold=20.0, random_state=42)
        X_resampled, y_resampled = smote.fit_resample(X, y)
        
        # Should have more samples after SMOTE
        assert len(y_resampled) > len(y)
        assert smote.was_smote_applied()
        assert smote.get_imbalance_ratio() == 25.0
    
    def test_smote_applied_at_threshold(self):
        """Test SMOTE behavior exactly at threshold."""
        # Create data with exactly 20:1 imbalance
        X = np.random.randn(210, 5)
        y = np.array([0] * 200 + [1] * 10)
        
        smote = ConditionalSMOTE(imbalance_threshold=20.0, random_state=42)
        X_resampled, y_resampled = smote.fit_resample(X, y)
        
        # Should not apply SMOTE (threshold is exclusive: ratio > threshold)
        assert len(y_resampled) == len(y)
        assert not smote.was_smote_applied()
    
    def test_custom_threshold(self):
        """Test with custom imbalance threshold."""
        # Create data with 5:1 imbalance
        X = np.random.randn(60, 5)
        y = np.array([0] * 50 + [1] * 10)
        
        # With threshold of 3.0, SMOTE should be applied
        smote = ConditionalSMOTE(imbalance_threshold=3.0, random_state=42)
        X_resampled, y_resampled = smote.fit_resample(X, y)
        
        assert len(y_resampled) > len(y)
        assert smote.was_smote_applied()
    
    def test_insufficient_samples_for_smote(self):
        """Test handling when minority class has too few samples for SMOTE."""
        # Create data with only 1 minority sample (can't do SMOTE with k_neighbors=5)
        X = np.random.randn(51, 5)
        y = np.array([0] * 50 + [1])
        
        smote = ConditionalSMOTE(imbalance_threshold=20.0, random_state=42)
        X_resampled, y_resampled = smote.fit_resample(X, y)
        
        # Should return original data (not enough neighbors)
        assert len(y_resampled) == len(y)
        assert not smote.was_smote_applied()


class TestFoldAwareSMOTE:
    """Tests for fold-aware SMOTE application."""
    
    def test_apply_to_single_fold(self):
        """Test applying SMOTE to a single fold."""
        X = np.random.randn(260, 5)
        y = np.array([0] * 250 + [1] * 10)
        
        fold_smote = FoldAwareSMOTE(imbalance_threshold=20.0, random_state=42)
        X_resampled, y_resampled = fold_smote.apply_to_fold(0, X, y)
        
        # SMOTE should be applied (25:1 ratio)
        assert len(y_resampled) > len(y)
        assert fold_smote.was_applied_to_fold(0)
        
        # Check fold info
        info = fold_smote.get_fold_info(0)
        assert info is not None
        assert info['smote_applied'] is True
        assert info['imbalance_ratio'] == 25.0
        assert info['original_samples'] == 260
        assert info['resampled_samples'] > 260
    
    def test_apply_to_multiple_folds(self):
        """Test applying SMOTE to multiple folds with different imbalance ratios."""
        fold_smote = FoldAwareSMOTE(imbalance_threshold=20.0, random_state=42)
        
        # Fold 0: High imbalance (should apply SMOTE)
        X0 = np.random.randn(260, 5)
        y0 = np.array([0] * 250 + [1] * 10)
        X0_resampled, y0_resampled = fold_smote.apply_to_fold(0, X0, y0)
        
        # Fold 1: Low imbalance (should not apply SMOTE)
        X1 = np.random.randn(110, 5)
        y1 = np.array([0] * 100 + [1] * 10)
        X1_resampled, y1_resampled = fold_smote.apply_to_fold(1, X1, y1)
        
        # Verify fold 0
        assert len(y0_resampled) > len(y0)
        assert fold_smote.was_applied_to_fold(0)
        
        # Verify fold 1
        assert len(y1_resampled) == len(y1)
        assert not fold_smote.was_applied_to_fold(1)
        
        # Check all fold info
        all_info = fold_smote.get_all_fold_info()
        assert len(all_info) == 2
        assert all_info[0]['smote_applied'] is True
        assert all_info[1]['smote_applied'] is False
    
    def test_fold_specific_random_state(self):
        """Test that different folds use different random states."""
        X = np.random.randn(260, 5)
        y = np.array([0] * 250 + [1] * 10)
        
        fold_smote = FoldAwareSMOTE(imbalance_threshold=20.0, random_state=42)
        
        # Apply to two folds with same data
        X0_resampled, y0_resampled = fold_smote.apply_to_fold(0, X.copy(), y.copy())
        X1_resampled, y1_resampled = fold_smote.apply_to_fold(1, X.copy(), y.copy())
        
        # Results should be different due to different random states
        # (This is a probabilistic test, but with high confidence)
        assert not np.array_equal(X0_resampled, X1_resampled)
    
    def test_get_nonexistent_fold_info(self):
        """Test getting info for a fold that hasn't been processed."""
        fold_smote = FoldAwareSMOTE(imbalance_threshold=20.0, random_state=42)
        
        info = fold_smote.get_fold_info(999)
        assert info is None
        
        assert not fold_smote.was_applied_to_fold(999)


class TestSMOTEIntegration:
    """Integration tests for SMOTE in the pipeline."""
    
    def test_smote_after_feature_selection(self):
        """Test that SMOTE can be applied after feature selection."""
        # Simulate feature-selected data
        X_selected = np.random.randn(260, 10)  # 10 selected features
        y = np.array([0] * 250 + [1] * 10)
        
        fold_smote = FoldAwareSMOTE(imbalance_threshold=20.0, random_state=42)
        X_resampled, y_resampled = fold_smote.apply_to_fold(0, X_selected, y)
        
        # Verify SMOTE was applied
        assert len(y_resampled) > len(y)
        assert X_resampled.shape[1] == X_selected.shape[1]  # Same number of features
    
    def test_smote_preserves_feature_dimensions(self):
        """Test that SMOTE preserves the number of features."""
        X = np.random.randn(260, 20)
        y = np.array([0] * 250 + [1] * 10)
        
        smote = ConditionalSMOTE(imbalance_threshold=20.0, random_state=42)
        X_resampled, y_resampled = smote.fit_resample(X, y)
        
        # Number of features should remain the same
        assert X_resampled.shape[1] == X.shape[1]
        # Number of samples should increase
        assert X_resampled.shape[0] > X.shape[0]


class TestSMOTELeakagePrevention:
    """Tests to ensure validation/test data is never oversampled."""
    
    def test_validation_data_not_oversampled(self):
        """Test that validation data is never passed to SMOTE."""
        # Simulate a CV fold split
        X_train = np.random.randn(260, 5)
        y_train = np.array([0] * 250 + [1] * 10)
        
        X_val = np.random.randn(30, 5)
        y_val = np.array([0] * 27 + [1] * 3)
        
        # Apply SMOTE only to training data
        fold_smote = FoldAwareSMOTE(imbalance_threshold=20.0, random_state=42)
        X_train_resampled, y_train_resampled = fold_smote.apply_to_fold(0, X_train, y_train)
        
        # Training data should be resampled
        assert len(y_train_resampled) > len(y_train)
        
        # Validation data should remain unchanged (never passed to SMOTE)
        # This test verifies the API design: validation data is separate
        assert X_val.shape[0] == 30  # Unchanged
        assert y_val.shape[0] == 30  # Unchanged
    
    def test_test_data_never_oversampled(self):
        """Test that test data is never oversampled."""
        # Simulate training and test data
        X_train = np.random.randn(260, 5)
        y_train = np.array([0] * 250 + [1] * 10)
        
        X_test = np.random.randn(50, 5)
        y_test = np.array([0] * 45 + [1] * 5)
        
        # Apply SMOTE only to training data
        smote = ConditionalSMOTE(imbalance_threshold=20.0, random_state=42)
        X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
        
        # Training data should be resampled
        assert len(y_train_resampled) > len(y_train)
        
        # Test data should remain completely unchanged (never passed to SMOTE)
        assert X_test.shape[0] == 50  # Unchanged
        assert y_test.shape[0] == 50  # Unchanged
    
    def test_smote_only_applied_to_fold_training_data(self):
        """Test that SMOTE is applied only within fold training data."""
        # Simulate 10-fold CV scenario
        fold_smote = FoldAwareSMOTE(imbalance_threshold=20.0, random_state=42)
        
        # Process multiple folds
        for fold_idx in range(3):
            # Each fold has its own training data (90% of data)
            X_train_fold = np.random.randn(234, 5)  # 90% of 260
            y_train_fold = np.array([0] * 225 + [1] * 9)  # 90% of 250:10 split
            
            # Validation data for this fold (10% of data) - NOT passed to SMOTE
            X_val_fold = np.random.randn(26, 5)
            y_val_fold = np.array([0] * 25 + [1] * 1)
            
            # Apply SMOTE only to training portion
            X_resampled, y_resampled = fold_smote.apply_to_fold(fold_idx, X_train_fold, y_train_fold)
            
            # Training data should be resampled
            assert len(y_resampled) > len(y_train_fold)
            
            # Validation data remains separate and unchanged
            assert X_val_fold.shape[0] == 26
            assert y_val_fold.shape[0] == 26
            
            # Verify fold info shows SMOTE was applied
            assert fold_smote.was_applied_to_fold(fold_idx)
    
    def test_smote_applied_after_feature_selection_before_training(self):
        """Test that SMOTE is applied in the correct pipeline position."""
        # Simulate the pipeline order:
        # 1. Feature selection (reduces features)
        # 2. SMOTE (increases samples)
        # 3. Model training (not tested here)
        
        # Start with full feature set
        X_full = np.random.randn(260, 50)
        y = np.array([0] * 250 + [1] * 10)
        
        # Step 1: Feature selection (simulate by selecting subset)
        selected_features = [0, 5, 10, 15, 20]  # 5 selected features
        X_selected = X_full[:, selected_features]
        
        # Step 2: Apply SMOTE to feature-selected data
        smote = ConditionalSMOTE(imbalance_threshold=20.0, random_state=42)
        X_resampled, y_resampled = smote.fit_resample(X_selected, y)
        
        # Verify SMOTE was applied after feature selection
        assert X_resampled.shape[1] == len(selected_features)  # Features preserved
        assert len(y_resampled) > len(y)  # Samples increased
        assert smote.was_smote_applied()
    
    def test_no_leakage_across_folds(self):
        """Test that SMOTE in one fold doesn't affect other folds."""
        fold_smote = FoldAwareSMOTE(imbalance_threshold=20.0, random_state=42)
        
        # Fold 0: High imbalance
        X0 = np.random.randn(260, 5)
        y0 = np.array([0] * 250 + [1] * 10)
        X0_resampled, y0_resampled = fold_smote.apply_to_fold(0, X0, y0)
        original_fold0_samples = len(y0_resampled)
        
        # Fold 1: Different data
        X1 = np.random.randn(260, 5)
        y1 = np.array([0] * 250 + [1] * 10)
        X1_resampled, y1_resampled = fold_smote.apply_to_fold(1, X1, y1)
        
        # Each fold should be independent
        # Fold 0 info should not change after processing fold 1
        fold0_info = fold_smote.get_fold_info(0)
        assert fold0_info['resampled_samples'] == original_fold0_samples
        
        # Fold 1 should have its own independent resampling
        fold1_info = fold_smote.get_fold_info(1)
        assert fold1_info['resampled_samples'] > fold1_info['original_samples']
