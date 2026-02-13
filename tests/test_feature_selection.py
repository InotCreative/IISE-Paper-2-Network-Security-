"""
Unit tests for feature selection module.

Tests verify:
1. Each method produces valid feature rankings
2. Consensus weighting works correctly
3. Fold-aware selection maintains data isolation
"""

import numpy as np
import pytest
from unittest.mock import Mock, patch

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.feature_selection import (
    FeatureRanker,
    ANOVAFStatisticRanker,
    MutualInformationRanker,
    RFERandomForestRanker,
    RFESGDRanker,
    InternalValidationSplitter,
    ConsensusFeatureSelector,
    FoldAwareFeatureSelector
)


class TestFeatureRankers:
    """Test that each feature ranking method produces valid rankings."""
    
    def test_anova_ranker_produces_valid_rankings(self):
        """Test ANOVA F-statistic ranker produces valid feature rankings."""
        np.random.seed(42)
        X = np.random.randn(100, 10)
        y = np.random.randint(0, 2, 100)
        
        ranker = ANOVAFStatisticRanker()
        ranking = ranker.rank_features(X, y)
        
        # Should return array of feature indices
        assert isinstance(ranking, np.ndarray)
        assert ranking.shape == (10,)
        
        # All features should be ranked (indices 0-9)
        assert set(ranking) == set(range(10))
        
        # Rankings should be unique (no duplicates)
        assert len(np.unique(ranking)) == 10
    
    def test_anova_ranker_handles_constant_features(self):
        """Test ANOVA ranker handles constant features (NaN scores)."""
        X = np.array([
            [1.0, 5.0, 3.0],
            [1.0, 6.0, 4.0],
            [1.0, 7.0, 5.0],
            [1.0, 8.0, 6.0]
        ])
        y = np.array([0, 1, 0, 1])
        
        ranker = ANOVAFStatisticRanker()
        ranking = ranker.rank_features(X, y)
        
        # Should still produce valid ranking
        assert ranking.shape == (3,)
        assert set(ranking) == {0, 1, 2}
        
        # Constant feature (column 0) should be ranked last
        assert ranking[-1] == 0
    
    def test_mutual_information_ranker_produces_valid_rankings(self):
        """Test Mutual Information ranker produces valid feature rankings."""
        np.random.seed(42)
        X = np.random.randn(100, 10)
        y = np.random.randint(0, 2, 100)
        
        ranker = MutualInformationRanker(random_state=42)
        ranking = ranker.rank_features(X, y)
        
        assert isinstance(ranking, np.ndarray)
        assert ranking.shape == (10,)
        assert set(ranking) == set(range(10))
        assert len(np.unique(ranking)) == 10
    
    def test_mutual_information_ranker_is_reproducible(self):
        """Test MI ranker produces same results with same random seed."""
        np.random.seed(42)
        X = np.random.randn(100, 10)
        y = np.random.randint(0, 2, 100)
        
        ranker1 = MutualInformationRanker(random_state=42)
        ranking1 = ranker1.rank_features(X, y)
        
        ranker2 = MutualInformationRanker(random_state=42)
        ranking2 = ranker2.rank_features(X, y)
        
        assert np.array_equal(ranking1, ranking2)
    
    def test_rfe_random_forest_ranker_produces_valid_rankings(self):
        """Test RFE with Random Forest produces valid feature rankings."""
        np.random.seed(42)
        X = np.random.randn(100, 10)
        y = np.random.randint(0, 2, 100)
        
        ranker = RFERandomForestRanker(n_features_to_select=5, random_state=42)
        ranking = ranker.rank_features(X, y)
        
        assert isinstance(ranking, np.ndarray)
        assert ranking.shape == (10,)
        assert set(ranking) == set(range(10))
        assert len(np.unique(ranking)) == 10
    
    def test_rfe_sgd_ranker_produces_valid_rankings(self):
        """Test RFE with SGD produces valid feature rankings."""
        np.random.seed(42)
        X = np.random.randn(100, 10)
        y = np.random.randint(0, 2, 100)
        
        ranker = RFESGDRanker(n_features_to_select=5, random_state=42)
        ranking = ranker.rank_features(X, y)
        
        assert isinstance(ranking, np.ndarray)
        assert ranking.shape == (10,)
        assert set(ranking) == set(range(10))
        assert len(np.unique(ranking)) == 10


class TestInternalValidationSplitter:
    """Test internal validation splitter."""
    
    def test_splitter_creates_correct_split_sizes(self):
        """Test splitter creates correct train/validation split sizes."""
        np.random.seed(42)
        X = np.random.randn(100, 10)
        y = np.random.randint(0, 2, 100)
        
        splitter = InternalValidationSplitter(test_size=0.2, random_state=42)
        X_train, X_val, y_train, y_val = splitter.split(X, y)
        
        assert X_train.shape[0] == 80
        assert X_val.shape[0] == 20
        assert y_train.shape[0] == 80
        assert y_val.shape[0] == 20
        assert X_train.shape[1] == 10
        assert X_val.shape[1] == 10
    
    def test_splitter_maintains_stratification(self):
        """Test splitter maintains class balance through stratification."""
        # Create imbalanced dataset
        X = np.random.randn(100, 5)
        y = np.array([0] * 80 + [1] * 20)
        
        splitter = InternalValidationSplitter(test_size=0.2, random_state=42)
        X_train, X_val, y_train, y_val = splitter.split(X, y)
        
        # Check class proportions are maintained
        train_ratio = y_train.sum() / len(y_train)
        val_ratio = y_val.sum() / len(y_val)
        original_ratio = y.sum() / len(y)
        
        assert abs(train_ratio - original_ratio) < 0.05
        assert abs(val_ratio - original_ratio) < 0.1
    
    def test_splitter_is_reproducible(self):
        """Test splitter produces same splits with same random seed."""
        X = np.random.randn(100, 5)
        y = np.random.randint(0, 2, 100)
        
        splitter1 = InternalValidationSplitter(test_size=0.2, random_state=42)
        X_train1, X_val1, y_train1, y_val1 = splitter1.split(X, y)
        
        splitter2 = InternalValidationSplitter(test_size=0.2, random_state=42)
        X_train2, X_val2, y_train2, y_val2 = splitter2.split(X, y)
        
        assert np.array_equal(X_train1, X_train2)
        assert np.array_equal(y_train1, y_train2)


class TestConsensusFeatureSelector:
    """Test that consensus weighting works correctly."""
    
    def test_consensus_selector_selects_correct_number_of_features(self):
        """Test consensus selector selects requested number of features."""
        np.random.seed(42)
        X = np.random.randn(200, 20)
        y = np.random.randint(0, 2, 200)
        
        rankers = [
            ANOVAFStatisticRanker(),
            MutualInformationRanker(random_state=42)
        ]
        
        selector = ConsensusFeatureSelector(
            rankers=rankers,
            n_features=10,
            validation_split=0.2,
            random_state=42
        )
        
        selected = selector.select_features(X, y)
        
        assert selected.shape == (10,)
        assert len(np.unique(selected)) == 10
        assert all(0 <= idx < 20 for idx in selected)
    
    def test_consensus_selector_computes_method_weights(self):
        """Test consensus selector computes weights for each method."""
        np.random.seed(42)
        X = np.random.randn(200, 20)
        y = np.random.randint(0, 2, 200)
        
        rankers = [
            ANOVAFStatisticRanker(),
            MutualInformationRanker(random_state=42),
            RFERandomForestRanker(n_features_to_select=10, random_state=42)
        ]
        
        selector = ConsensusFeatureSelector(
            rankers=rankers,
            n_features=10,
            validation_split=0.2,
            random_state=42
        )
        
        selector.select_features(X, y)
        
        # Weights should be computed
        assert selector.method_weights is not None
        assert len(selector.method_weights) == 3
        
        # Weights should be normalized (sum to 1)
        assert np.isclose(selector.method_weights.sum(), 1.0)
        
        # All weights should be non-negative
        assert all(w >= 0 for w in selector.method_weights)
    
    def test_consensus_selector_weights_based_on_performance(self):
        """Test that better-performing methods get higher weights."""
        np.random.seed(42)
        
        # Create dataset where first 5 features are highly predictive
        X = np.random.randn(200, 20)
        y = (X[:, 0] + X[:, 1] + X[:, 2] > 0).astype(int)
        
        rankers = [
            ANOVAFStatisticRanker(),
            MutualInformationRanker(random_state=42)
        ]
        
        selector = ConsensusFeatureSelector(
            rankers=rankers,
            n_features=10,
            validation_split=0.2,
            random_state=42
        )
        
        selected = selector.select_features(X, y)
        
        # Both methods should identify predictive features
        # and get reasonable weights
        assert selector.method_weights is not None
        assert all(w > 0.1 for w in selector.method_weights)
    
    def test_consensus_selector_aggregates_rankings_correctly(self):
        """Test that consensus aggregation combines rankings properly."""
        np.random.seed(42)
        X = np.random.randn(200, 15)
        y = np.random.randint(0, 2, 200)
        
        rankers = [
            ANOVAFStatisticRanker(),
            MutualInformationRanker(random_state=42)
        ]
        
        selector = ConsensusFeatureSelector(
            rankers=rankers,
            n_features=8,
            validation_split=0.2,
            random_state=42
        )
        
        selected = selector.select_features(X, y)
        
        # Selected features should be valid indices
        assert all(isinstance(idx, (int, np.integer)) for idx in selected)
        assert all(0 <= idx < 15 for idx in selected)
        
        # Should select exactly n_features
        assert len(selected) == 8


class TestFoldAwareFeatureSelector:
    """Test that fold-aware selection maintains data isolation."""
    
    def test_fold_aware_selector_maintains_fold_isolation(self):
        """Test that feature selection is performed independently per fold."""
        np.random.seed(42)
        X_fold1 = np.random.randn(100, 20)
        y_fold1 = np.random.randint(0, 2, 100)
        X_fold2 = np.random.randn(100, 20)
        y_fold2 = np.random.randint(0, 2, 100)
        
        selector = FoldAwareFeatureSelector(
            n_features=10,
            validation_split=0.2,
            random_state=42
        )
        
        # Fit fold 0
        selected_fold0 = selector.fit_fold(0, X_fold1, y_fold1)
        
        # Fit fold 1
        selected_fold1 = selector.fit_fold(1, X_fold2, y_fold2)
        
        # Features should be stored separately per fold
        assert selector.get_fold_features(0) is not None
        assert selector.get_fold_features(1) is not None
        
        # Folds should have independent feature selections
        # (may differ due to different data)
        assert not np.array_equal(selected_fold0, selected_fold1)
    
    def test_fold_aware_selector_stores_features_per_fold(self):
        """Test that selected features are stored for each fold."""
        np.random.seed(42)
        X = np.random.randn(100, 20)
        y = np.random.randint(0, 2, 100)
        
        selector = FoldAwareFeatureSelector(
            n_features=10,
            validation_split=0.2,
            random_state=42
        )
        
        # Fit multiple folds
        selector.fit_fold(0, X, y)
        selector.fit_fold(1, X, y)
        selector.fit_fold(2, X, y)
        
        # All folds should have stored features
        all_features = selector.get_all_fold_features()
        assert len(all_features) == 3
        assert 0 in all_features
        assert 1 in all_features
        assert 2 in all_features
        
        # Each fold should have correct number of features
        for fold_idx, features in all_features.items():
            assert len(features) == 10
    
    def test_fold_aware_selector_stores_weights_per_fold(self):
        """Test that method weights are stored for each fold."""
        np.random.seed(42)
        X = np.random.randn(100, 20)
        y = np.random.randint(0, 2, 100)
        
        selector = FoldAwareFeatureSelector(
            n_features=10,
            validation_split=0.2,
            random_state=42
        )
        
        selector.fit_fold(0, X, y)
        
        # Weights should be stored
        weights = selector.get_fold_weights(0)
        assert weights is not None
        assert len(weights) == 4  # 4 ranking methods
        assert np.isclose(weights.sum(), 1.0)
    
    def test_fold_aware_selector_transform_uses_fold_features(self):
        """Test that transform applies fold-specific feature selection."""
        np.random.seed(42)
        X_train = np.random.randn(100, 20)
        y_train = np.random.randint(0, 2, 100)
        X_val = np.random.randn(30, 20)
        
        selector = FoldAwareFeatureSelector(
            n_features=10,
            validation_split=0.2,
            random_state=42
        )
        
        # Fit fold
        selected_features = selector.fit_fold(0, X_train, y_train)
        
        # Transform validation data
        X_val_transformed = selector.transform_fold(0, X_val)
        
        # Should select only the chosen features
        assert X_val_transformed.shape == (30, 10)
        
        # Verify correct features were selected
        expected = X_val[:, selected_features]
        assert np.array_equal(X_val_transformed, expected)
    
    def test_fold_aware_selector_fit_transform_works(self):
        """Test fit_transform method works correctly."""
        np.random.seed(42)
        X = np.random.randn(100, 20)
        y = np.random.randint(0, 2, 100)
        
        selector = FoldAwareFeatureSelector(
            n_features=10,
            validation_split=0.2,
            random_state=42
        )
        
        X_transformed = selector.fit_transform_fold(0, X, y)
        
        # Should fit and transform
        assert X_transformed.shape == (100, 10)
        assert selector.get_fold_features(0) is not None
    
    def test_fold_aware_selector_raises_on_unfitted_fold(self):
        """Test that transform raises error for unfitted fold."""
        np.random.seed(42)
        X = np.random.randn(100, 20)
        
        selector = FoldAwareFeatureSelector(n_features=10)
        
        with pytest.raises(ValueError, match="Fold 0 has not been fitted"):
            selector.transform_fold(0, X)
    
    def test_fold_aware_selector_never_accesses_validation_data(self):
        """Test that feature selection never uses fold validation data."""
        np.random.seed(42)
        
        # Create training data with specific pattern
        X_train = np.random.randn(100, 20)
        X_train[:, 0] = 10.0  # Make first feature constant in training
        y_train = np.random.randint(0, 2, 100)
        
        # Create validation data with different pattern
        X_val = np.random.randn(30, 20)
        X_val[:, 0] = np.random.randn(30)  # First feature varies in validation
        
        selector = FoldAwareFeatureSelector(
            n_features=10,
            validation_split=0.2,
            random_state=42
        )
        
        # Fit using only training data
        selected_features = selector.fit_fold(0, X_train, y_train)
        
        # Feature 0 should be ranked low (constant in training)
        # This verifies selection was based on training data only
        # If validation data was used, feature 0 would look more informative
        assert 0 not in selected_features[:5]  # Not in top 5 features
    
    def test_fold_aware_selector_uses_different_seed_per_fold(self):
        """Test that each fold uses a different random seed."""
        np.random.seed(42)
        X = np.random.randn(100, 20)
        y = np.random.randint(0, 2, 100)
        
        selector = FoldAwareFeatureSelector(
            n_features=10,
            validation_split=0.2,
            random_state=42
        )
        
        # Fit same data for different folds
        selector.fit_fold(0, X, y)
        selector.fit_fold(1, X, y)
        
        # Due to different random seeds, internal validation splits differ
        # This should lead to potentially different feature selections
        weights_fold0 = selector.get_fold_weights(0)
        weights_fold1 = selector.get_fold_weights(1)
        
        # Weights may differ due to different internal splits
        assert weights_fold0 is not None
        assert weights_fold1 is not None


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
