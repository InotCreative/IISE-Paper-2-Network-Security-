"""
Basic tests for feature selection module to verify implementation.
"""

import numpy as np
import pytest
from attack_specialist.src.feature_selection import (
    ANOVAFStatisticRanker,
    MutualInformationRanker,
    RFERandomForestRanker,
    RFESGDRanker,
    InternalValidationSplitter,
    ConsensusFeatureSelector,
    FoldAwareFeatureSelector
)


def test_anova_ranker():
    """Test ANOVA F-statistic ranker produces valid rankings."""
    np.random.seed(42)
    X = np.random.randn(100, 10)
    y = np.random.randint(0, 2, 100)
    
    ranker = ANOVAFStatisticRanker()
    ranking = ranker.rank_features(X, y)
    
    assert ranking.shape == (10,)
    assert len(np.unique(ranking)) == 10  # All features ranked uniquely


def test_mutual_information_ranker():
    """Test Mutual Information ranker produces valid rankings."""
    np.random.seed(42)
    X = np.random.randn(100, 10)
    y = np.random.randint(0, 2, 100)
    
    ranker = MutualInformationRanker(random_state=42)
    ranking = ranker.rank_features(X, y)
    
    assert ranking.shape == (10,)
    assert len(np.unique(ranking)) == 10


def test_rfe_random_forest_ranker():
    """Test RFE with Random Forest produces valid rankings."""
    np.random.seed(42)
    X = np.random.randn(100, 10)
    y = np.random.randint(0, 2, 100)
    
    ranker = RFERandomForestRanker(n_features_to_select=5, random_state=42)
    ranking = ranker.rank_features(X, y)
    
    assert ranking.shape == (10,)
    assert len(np.unique(ranking)) == 10


def test_rfe_sgd_ranker():
    """Test RFE with SGD produces valid rankings."""
    np.random.seed(42)
    X = np.random.randn(100, 10)
    y = np.random.randint(0, 2, 100)
    
    ranker = RFESGDRanker(n_features_to_select=5, random_state=42)
    ranking = ranker.rank_features(X, y)
    
    assert ranking.shape == (10,)
    assert len(np.unique(ranking)) == 10


def test_internal_validation_splitter():
    """Test internal validation splitter creates proper splits."""
    np.random.seed(42)
    X = np.random.randn(100, 10)
    y = np.random.randint(0, 2, 100)
    
    splitter = InternalValidationSplitter(test_size=0.2, random_state=42)
    X_train, X_val, y_train, y_val = splitter.split(X, y)
    
    assert X_train.shape[0] == 80
    assert X_val.shape[0] == 20
    assert y_train.shape[0] == 80
    assert y_val.shape[0] == 20


def test_consensus_feature_selector():
    """Test consensus feature selector selects features correctly."""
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
    assert selector.method_weights is not None
    assert len(selector.method_weights) == 2
    assert np.isclose(selector.method_weights.sum(), 1.0)


def test_fold_aware_feature_selector():
    """Test fold-aware feature selector maintains fold isolation."""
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
    assert selected_fold0.shape == (10,)
    
    # Fit fold 1
    selected_fold1 = selector.fit_fold(1, X_fold2, y_fold2)
    assert selected_fold1.shape == (10,)
    
    # Verify features are stored per fold
    assert selector.get_fold_features(0) is not None
    assert selector.get_fold_features(1) is not None
    
    # Transform using fold-specific features
    X_transformed = selector.transform_fold(0, X_fold1)
    assert X_transformed.shape == (100, 10)


def test_fold_aware_selector_raises_on_unfitted_fold():
    """Test that transform raises error for unfitted fold."""
    np.random.seed(42)
    X = np.random.randn(100, 20)
    
    selector = FoldAwareFeatureSelector(n_features=10)
    
    with pytest.raises(ValueError, match="Fold 0 has not been fitted"):
        selector.transform_fold(0, X)


if __name__ == "__main__":
    # Run basic smoke tests
    test_anova_ranker()
    test_mutual_information_ranker()
    test_rfe_random_forest_ranker()
    test_rfe_sgd_ranker()
    test_internal_validation_splitter()
    test_consensus_feature_selector()
    test_fold_aware_feature_selector()
    test_fold_aware_selector_raises_on_unfitted_fold()
    print("All basic tests passed!")
