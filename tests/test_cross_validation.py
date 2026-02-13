"""
Tests for cross-validation orchestrator.
"""

import numpy as np
import pandas as pd
import pytest
from attack_specialist.src.cross_validation import CrossValidationOrchestrator


def test_cross_validation_orchestrator_initialization():
    """Test that CV orchestrator initializes correctly."""
    orchestrator = CrossValidationOrchestrator(
        model_name='random_forest',
        n_splits=5,
        n_features=10,
        smote_threshold=20.0,
        random_state=42
    )
    
    assert orchestrator.model_name == 'random_forest'
    assert orchestrator.n_splits == 5
    assert orchestrator.n_features == 10
    assert orchestrator.smote_threshold == 20.0
    assert orchestrator.random_state == 42


def test_cross_validation_basic_flow():
    """Test basic CV flow with synthetic data."""
    # Create synthetic dataset
    np.random.seed(42)
    n_samples = 200
    n_features = 30
    
    X = np.random.randn(n_samples, n_features)
    y = np.random.randint(0, 2, n_samples)
    
    # Convert to DataFrame for preprocessing
    X_df = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(n_features)])
    
    # Create orchestrator with small number of folds for speed
    orchestrator = CrossValidationOrchestrator(
        model_name='random_forest',
        n_splits=3,
        n_features=10,
        smote_threshold=20.0,
        random_state=42
    )
    
    # Run cross-validation
    results = orchestrator.run_cross_validation(X_df, y)
    
    # Verify results structure
    assert 'oof_predictions' in results
    assert 'oof_indices' in results
    assert 'fold_metrics' in results
    assert 'mean_metrics' in results
    assert 'std_metrics' in results
    
    # Verify OOF predictions
    assert len(results['oof_predictions']) == n_samples
    assert len(results['oof_indices']) == n_samples
    
    # Verify fold metrics
    assert len(results['fold_metrics']) == 3
    
    # Verify mean metrics
    assert 'accuracy' in results['mean_metrics']
    assert 'precision' in results['mean_metrics']
    assert 'recall' in results['mean_metrics']
    assert 'f1' in results['mean_metrics']
    
    # Verify std metrics
    assert 'accuracy' in results['std_metrics']
    assert 'precision' in results['std_metrics']
    assert 'recall' in results['std_metrics']
    assert 'f1' in results['std_metrics']


def test_cross_validation_data_isolation():
    """Test that each fold maintains data isolation."""
    # Create synthetic dataset
    np.random.seed(42)
    n_samples = 150
    n_features = 20
    
    X = np.random.randn(n_samples, n_features)
    y = np.random.randint(0, 2, n_samples)
    
    X_df = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(n_features)])
    
    orchestrator = CrossValidationOrchestrator(
        model_name='random_forest',
        n_splits=3,
        n_features=10,
        smote_threshold=20.0,
        random_state=42
    )
    
    results = orchestrator.run_cross_validation(X_df, y)
    
    # Verify that each sample appears exactly once in OOF predictions
    unique_indices = np.unique(results['oof_indices'])
    assert len(unique_indices) == n_samples
    
    # Verify that all indices are covered
    assert set(unique_indices) == set(range(n_samples))


def test_cross_validation_fold_components():
    """Test that all fold components are stored correctly."""
    np.random.seed(42)
    n_samples = 150
    n_features = 20
    
    X = np.random.randn(n_samples, n_features)
    y = np.random.randint(0, 2, n_samples)
    
    X_df = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(n_features)])
    
    orchestrator = CrossValidationOrchestrator(
        model_name='random_forest',
        n_splits=3,
        n_features=10,
        smote_threshold=20.0,
        random_state=42
    )
    
    results = orchestrator.run_cross_validation(X_df, y)
    
    # Verify fold models are stored
    for fold_idx in range(3):
        model = orchestrator.get_fold_model(fold_idx)
        assert model is not None
        
        preprocessor = orchestrator.get_fold_preprocessor(fold_idx)
        assert preprocessor is not None
        
        metrics = orchestrator.get_fold_metrics(fold_idx)
        assert metrics is not None
        assert 'val_accuracy' in metrics
        assert 'val_f1' in metrics
        assert 'smote_applied' in metrics
        assert 'n_features_selected' in metrics


def test_cross_validation_oof_predictions_retrieval():
    """Test OOF predictions can be retrieved."""
    np.random.seed(42)
    n_samples = 100
    n_features = 15
    
    X = np.random.randn(n_samples, n_features)
    y = np.random.randint(0, 2, n_samples)
    
    X_df = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(n_features)])
    
    orchestrator = CrossValidationOrchestrator(
        model_name='random_forest',
        n_splits=3,
        n_features=8,
        smote_threshold=20.0,
        random_state=42
    )
    
    results = orchestrator.run_cross_validation(X_df, y)
    
    # Get OOF predictions
    oof_preds = orchestrator.get_oof_predictions()
    assert oof_preds is not None
    assert len(oof_preds) == n_samples
    
    # Verify they match results
    np.testing.assert_array_equal(oof_preds, results['oof_predictions'])


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
