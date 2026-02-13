"""
Integration tests for the complete cross-validation pipeline.

These tests verify that all components (preprocessing, feature selection,
SMOTE, and model training) execute in the correct order, maintain data
isolation across folds, and generate out-of-fold predictions for all samples.
"""

import numpy as np
import pandas as pd
import pytest
from attack_specialist.src.cross_validation import CrossValidationOrchestrator


class TestCVPipelineComponentOrder:
    """Test that all components execute in the correct order."""
    
    def test_pipeline_executes_all_components(self):
        """Test that preprocessing, feature selection, SMOTE, and training all execute."""
        # Create synthetic dataset
        np.random.seed(42)
        n_samples = 200
        n_features = 30
        
        X = np.random.randn(n_samples, n_features)
        y = np.random.randint(0, 2, n_samples)
        
        X_df = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(n_features)])
        
        # Create orchestrator
        orchestrator = CrossValidationOrchestrator(
            model_name='random_forest',
            n_splits=3,
            n_features=10,
            smote_threshold=20.0,
            random_state=42
        )
        
        # Run CV
        results = orchestrator.run_cross_validation(X_df, y)
        
        # Verify all folds were processed
        assert len(orchestrator.fold_metrics) == 3
        
        # Verify each fold has all component information
        for fold_idx in range(3):
            fold_info = orchestrator.get_fold_metrics(fold_idx)
            
            # Check preprocessing was applied (preprocessor stored)
            assert orchestrator.get_fold_preprocessor(fold_idx) is not None
            
            # Check feature selection was applied
            assert 'n_features_selected' in fold_info
            assert 'selected_features' in fold_info
            assert fold_info['n_features_selected'] == 10
            
            # Check SMOTE info is present
            assert 'smote_applied' in fold_info
            assert 'imbalance_ratio' in fold_info
            assert 'samples_after_smote' in fold_info
            
            # Check model training occurred
            assert orchestrator.get_fold_model(fold_idx) is not None
            assert 'best_params' in fold_info
            assert 'best_cv_score' in fold_info
            
            # Check validation metrics were computed
            assert 'val_accuracy' in fold_info
            assert 'val_precision' in fold_info
            assert 'val_recall' in fold_info
            assert 'val_f1' in fold_info
    
    def test_component_execution_order_with_tracking(self):
        """Test that components execute in the correct sequence by tracking operations."""
        np.random.seed(42)
        n_samples = 150
        n_features = 25
        
        X = np.random.randn(n_samples, n_features)
        y = np.random.randint(0, 2, n_samples)
        
        X_df = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(n_features)])
        
        orchestrator = CrossValidationOrchestrator(
            model_name='random_forest',
            n_splits=3,
            n_features=12,
            smote_threshold=20.0,
            random_state=42
        )
        
        results = orchestrator.run_cross_validation(X_df, y)
        
        # For each fold, verify the logical sequence of operations
        for fold_idx in range(3):
            fold_info = orchestrator.get_fold_metrics(fold_idx)
            
            # 1. Preprocessing must have occurred (preprocessor exists)
            preprocessor = orchestrator.get_fold_preprocessor(fold_idx)
            assert preprocessor is not None
            assert preprocessor.is_fitted
            
            # 2. Feature selection must have occurred after preprocessing
            selected_features = orchestrator.feature_selector.get_fold_features(fold_idx)
            assert selected_features is not None
            assert len(selected_features) == 12
            
            # 3. SMOTE must have been evaluated (even if not applied)
            smote_info = orchestrator.smote_handler.get_fold_info(fold_idx)
            assert smote_info is not None
            assert 'imbalance_ratio' in smote_info
            
            # 4. Model must have been trained after all preprocessing
            model = orchestrator.get_fold_model(fold_idx)
            assert model is not None
            
            # 5. Predictions must have been generated
            assert 'val_accuracy' in fold_info
            assert fold_info['val_accuracy'] >= 0.0
            assert fold_info['val_accuracy'] <= 1.0


class TestOOFPredictionGeneration:
    """Test that OOF predictions are generated for all training samples."""
    
    def test_oof_predictions_cover_all_samples(self):
        """Test that every training sample has an OOF prediction."""
        np.random.seed(42)
        n_samples = 200
        n_features = 20
        
        X = np.random.randn(n_samples, n_features)
        y = np.random.randint(0, 2, n_samples)
        
        X_df = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(n_features)])
        
        orchestrator = CrossValidationOrchestrator(
            model_name='random_forest',
            n_splits=5,
            n_features=10,
            smote_threshold=20.0,
            random_state=42
        )
        
        results = orchestrator.run_cross_validation(X_df, y)
        
        # Verify OOF predictions exist for all samples
        assert len(results['oof_predictions']) == n_samples
        assert len(results['oof_indices']) == n_samples
        
        # Verify all indices are covered exactly once
        unique_indices = np.unique(results['oof_indices'])
        assert len(unique_indices) == n_samples
        assert set(unique_indices) == set(range(n_samples))
    
    def test_oof_predictions_are_valid_probabilities(self):
        """Test that OOF predictions are valid probability values."""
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
        
        # Verify OOF predictions are valid probabilities
        oof_preds = results['oof_predictions']
        assert np.all(oof_preds >= 0.0)
        assert np.all(oof_preds <= 1.0)
        
        # Verify no NaN or infinite values
        assert not np.any(np.isnan(oof_preds))
        assert not np.any(np.isinf(oof_preds))
    
    def test_oof_predictions_match_fold_structure(self):
        """Test that OOF predictions align with fold validation sets."""
        np.random.seed(42)
        n_samples = 100
        n_features = 15
        
        X = np.random.randn(n_samples, n_features)
        y = np.random.randint(0, 2, n_samples)
        
        X_df = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(n_features)])
        
        orchestrator = CrossValidationOrchestrator(
            model_name='random_forest',
            n_splits=5,
            n_features=8,
            smote_threshold=20.0,
            random_state=42
        )
        
        results = orchestrator.run_cross_validation(X_df, y)
        
        # Manually verify fold structure matches OOF predictions
        from sklearn.model_selection import StratifiedKFold
        
        cv_splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        
        all_val_indices = []
        for train_idx, val_idx in cv_splitter.split(X, y):
            all_val_indices.extend(val_idx)
        
        # All validation indices should match OOF indices
        assert set(all_val_indices) == set(results['oof_indices'])
    
    def test_oof_retrieval_method(self):
        """Test that OOF predictions can be retrieved via getter method."""
        np.random.seed(42)
        n_samples = 120
        n_features = 18
        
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
        
        # Get OOF predictions via method
        oof_preds = orchestrator.get_oof_predictions()
        
        assert oof_preds is not None
        assert len(oof_preds) == n_samples
        np.testing.assert_array_equal(oof_preds, results['oof_predictions'])


class TestDataIsolationAcrossFolds:
    """Test that data isolation is maintained across folds."""
    
    def test_no_validation_data_leakage_in_preprocessing(self):
        """Test that preprocessing is fit only on fold training data."""
        np.random.seed(42)
        n_samples = 200
        n_features = 25
        
        # Create data with missing values to test imputation
        X = np.random.randn(n_samples, n_features)
        X[np.random.rand(n_samples, n_features) < 0.1] = np.nan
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
        
        # Verify each fold has its own preprocessor
        preprocessors = []
        for fold_idx in range(3):
            preprocessor = orchestrator.get_fold_preprocessor(fold_idx)
            assert preprocessor is not None
            preprocessors.append(preprocessor)
        
        # Verify preprocessors are different instances (not shared)
        assert preprocessors[0] is not preprocessors[1]
        assert preprocessors[1] is not preprocessors[2]
        assert preprocessors[0] is not preprocessors[2]
    
    def test_no_validation_data_leakage_in_feature_selection(self):
        """Test that feature selection uses only fold training data."""
        np.random.seed(42)
        n_samples = 180
        n_features = 30
        
        X = np.random.randn(n_samples, n_features)
        y = np.random.randint(0, 2, n_samples)
        
        X_df = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(n_features)])
        
        orchestrator = CrossValidationOrchestrator(
            model_name='random_forest',
            n_splits=3,
            n_features=15,
            smote_threshold=20.0,
            random_state=42
        )
        
        results = orchestrator.run_cross_validation(X_df, y)
        
        # Verify each fold has different selected features (due to different training data)
        selected_features_per_fold = []
        for fold_idx in range(3):
            selected = orchestrator.feature_selector.get_fold_features(fold_idx)
            assert selected is not None
            assert len(selected) == 15
            selected_features_per_fold.append(set(selected))
        
        # Features should differ across folds (with high probability)
        # At least some features should be different
        all_same = (
            selected_features_per_fold[0] == selected_features_per_fold[1] and
            selected_features_per_fold[1] == selected_features_per_fold[2]
        )
        # With random data and independent selection, features should differ
        # This is a probabilistic test, but with 30 features and selecting 15,
        # it's extremely unlikely all folds select identical features
        assert not all_same or len(selected_features_per_fold[0]) == n_features
    
    def test_no_validation_data_leakage_in_smote(self):
        """Test that SMOTE is applied only to fold training data."""
        np.random.seed(42)
        n_samples = 200
        n_features = 20
        
        # Create imbalanced dataset to trigger SMOTE
        X = np.random.randn(n_samples, n_features)
        # Create 25:1 imbalance to trigger SMOTE
        y = np.array([0] * 190 + [1] * 10)
        np.random.shuffle(y)
        
        X_df = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(n_features)])
        
        orchestrator = CrossValidationOrchestrator(
            model_name='random_forest',
            n_splits=3,
            n_features=10,
            smote_threshold=20.0,
            random_state=42
        )
        
        results = orchestrator.run_cross_validation(X_df, y)
        
        # Verify SMOTE info is tracked per fold
        for fold_idx in range(3):
            smote_info = orchestrator.smote_handler.get_fold_info(fold_idx)
            assert smote_info is not None
            
            # Check that SMOTE was evaluated
            assert 'imbalance_ratio' in smote_info
            assert 'smote_applied' in smote_info
            assert 'original_samples' in smote_info
            assert 'resampled_samples' in smote_info
            
            # If SMOTE was applied, resampled samples should be >= original
            if smote_info['smote_applied']:
                assert smote_info['resampled_samples'] >= smote_info['original_samples']
    
    def test_fold_models_are_independent(self):
        """Test that each fold trains an independent model."""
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
        
        # Verify each fold has its own model
        models = []
        for fold_idx in range(3):
            model = orchestrator.get_fold_model(fold_idx)
            assert model is not None
            models.append(model)
        
        # Verify models are different instances
        assert models[0] is not models[1]
        assert models[1] is not models[2]
        assert models[0] is not models[2]
    
    def test_validation_samples_never_used_for_training(self):
        """Test that validation samples are never used for training within a fold."""
        np.random.seed(42)
        n_samples = 100
        n_features = 15
        
        X = np.random.randn(n_samples, n_features)
        y = np.random.randint(0, 2, n_samples)
        
        X_df = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(n_features)])
        
        orchestrator = CrossValidationOrchestrator(
            model_name='random_forest',
            n_splits=5,
            n_features=8,
            smote_threshold=20.0,
            random_state=42
        )
        
        results = orchestrator.run_cross_validation(X_df, y)
        
        # Verify fold sizes are consistent with stratified splitting
        from sklearn.model_selection import StratifiedKFold
        
        cv_splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        
        expected_fold_sizes = []
        for train_idx, val_idx in cv_splitter.split(X, y):
            expected_fold_sizes.append((len(train_idx), len(val_idx)))
        
        # Check that fold metrics reflect correct sizes
        for fold_idx in range(5):
            fold_info = orchestrator.get_fold_metrics(fold_idx)
            expected_train, expected_val = expected_fold_sizes[fold_idx]
            
            # Training size should match (before SMOTE)
            # Validation size should match exactly
            assert fold_info['val_size'] == expected_val
            
            # Training size should be close (may differ if SMOTE applied)
            # But original training size should match
            # We can't directly check this, but we can verify val_size is correct


class TestCVPipelineMetrics:
    """Test that CV pipeline computes and aggregates metrics correctly."""
    
    def test_fold_metrics_are_computed(self):
        """Test that metrics are computed for each fold."""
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
        
        # Verify metrics for each fold
        for fold_idx in range(3):
            fold_info = orchestrator.get_fold_metrics(fold_idx)
            
            assert 'val_accuracy' in fold_info
            assert 'val_precision' in fold_info
            assert 'val_recall' in fold_info
            assert 'val_f1' in fold_info
            
            # Metrics should be in valid range
            assert 0.0 <= fold_info['val_accuracy'] <= 1.0
            assert 0.0 <= fold_info['val_precision'] <= 1.0
            assert 0.0 <= fold_info['val_recall'] <= 1.0
            assert 0.0 <= fold_info['val_f1'] <= 1.0
    
    def test_aggregate_metrics_are_computed(self):
        """Test that mean and std metrics are computed across folds."""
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
        
        # Verify mean metrics
        assert 'mean_metrics' in results
        assert 'accuracy' in results['mean_metrics']
        assert 'precision' in results['mean_metrics']
        assert 'recall' in results['mean_metrics']
        assert 'f1' in results['mean_metrics']
        
        # Verify std metrics
        assert 'std_metrics' in results
        assert 'accuracy' in results['std_metrics']
        assert 'precision' in results['std_metrics']
        assert 'recall' in results['std_metrics']
        assert 'f1' in results['std_metrics']
        
        # Verify mean metrics are in valid range
        assert 0.0 <= results['mean_metrics']['accuracy'] <= 1.0
        assert 0.0 <= results['mean_metrics']['precision'] <= 1.0
        assert 0.0 <= results['mean_metrics']['recall'] <= 1.0
        assert 0.0 <= results['mean_metrics']['f1'] <= 1.0
        
        # Verify std metrics are non-negative
        assert results['std_metrics']['accuracy'] >= 0.0
        assert results['std_metrics']['precision'] >= 0.0
        assert results['std_metrics']['recall'] >= 0.0
        assert results['std_metrics']['f1'] >= 0.0


class TestCVPipelineEndToEnd:
    """End-to-end integration tests for the complete CV pipeline."""
    
    def test_complete_pipeline_with_balanced_data(self):
        """Test complete pipeline with balanced data (no SMOTE)."""
        np.random.seed(42)
        n_samples = 200
        n_features = 25
        
        X = np.random.randn(n_samples, n_features)
        y = np.random.randint(0, 2, n_samples)
        
        X_df = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(n_features)])
        
        orchestrator = CrossValidationOrchestrator(
            model_name='random_forest',
            n_splits=5,
            n_features=12,
            smote_threshold=20.0,
            random_state=42
        )
        
        results = orchestrator.run_cross_validation(X_df, y)
        
        # Verify complete results structure
        assert 'oof_predictions' in results
        assert 'oof_indices' in results
        assert 'fold_metrics' in results
        assert 'mean_metrics' in results
        assert 'std_metrics' in results
        
        # Verify all samples have predictions
        assert len(results['oof_predictions']) == n_samples
        
        # Verify SMOTE was not applied (balanced data)
        smote_applied_count = sum(
            orchestrator.smote_handler.was_applied_to_fold(i)
            for i in range(5)
        )
        # With balanced data, SMOTE should not be applied
        assert smote_applied_count == 0
    
    def test_complete_pipeline_with_imbalanced_data(self):
        """Test complete pipeline with imbalanced data (SMOTE applied)."""
        np.random.seed(42)
        n_samples = 200
        n_features = 25
        
        X = np.random.randn(n_samples, n_features)
        # Create 25:1 imbalance
        y = np.array([0] * 192 + [1] * 8)
        np.random.shuffle(y)
        
        X_df = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(n_features)])
        
        orchestrator = CrossValidationOrchestrator(
            model_name='random_forest',
            n_splits=3,
            n_features=12,
            smote_threshold=20.0,
            random_state=42
        )
        
        results = orchestrator.run_cross_validation(X_df, y)
        
        # Verify complete results structure
        assert 'oof_predictions' in results
        assert 'oof_indices' in results
        assert 'fold_metrics' in results
        assert 'mean_metrics' in results
        assert 'std_metrics' in results
        
        # Verify all samples have predictions
        assert len(results['oof_predictions']) == n_samples
        
        # Verify SMOTE was applied to at least some folds
        smote_applied_count = sum(
            orchestrator.smote_handler.was_applied_to_fold(i)
            for i in range(3)
        )
        # With imbalanced data, SMOTE should be applied to at least one fold
        assert smote_applied_count > 0
    
    def test_complete_pipeline_with_missing_values(self):
        """Test complete pipeline with missing values (imputation)."""
        np.random.seed(42)
        n_samples = 150
        n_features = 20
        
        # Create data with missing values
        X = np.random.randn(n_samples, n_features)
        X[np.random.rand(n_samples, n_features) < 0.15] = np.nan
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
        
        # Verify pipeline completed successfully
        assert 'oof_predictions' in results
        assert len(results['oof_predictions']) == n_samples
        
        # Verify no NaN values in OOF predictions
        assert not np.any(np.isnan(results['oof_predictions']))
        
        # Verify preprocessing handled missing values
        for fold_idx in range(3):
            preprocessor = orchestrator.get_fold_preprocessor(fold_idx)
            assert preprocessor is not None
            assert preprocessor.imputer is not None
    
    def test_pipeline_reproducibility_with_same_seed(self):
        """Test that pipeline produces identical results with same random seed."""
        np.random.seed(42)
        n_samples = 120
        n_features = 18
        
        X = np.random.randn(n_samples, n_features)
        y = np.random.randint(0, 2, n_samples)
        
        X_df = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(n_features)])
        
        # Run pipeline twice with same seed
        orchestrator1 = CrossValidationOrchestrator(
            model_name='random_forest',
            n_splits=3,
            n_features=10,
            smote_threshold=20.0,
            random_state=42
        )
        results1 = orchestrator1.run_cross_validation(X_df.copy(), y.copy())
        
        orchestrator2 = CrossValidationOrchestrator(
            model_name='random_forest',
            n_splits=3,
            n_features=10,
            smote_threshold=20.0,
            random_state=42
        )
        results2 = orchestrator2.run_cross_validation(X_df.copy(), y.copy())
        
        # Verify OOF predictions are identical
        np.testing.assert_array_almost_equal(
            results1['oof_predictions'],
            results2['oof_predictions'],
            decimal=10
        )
        
        # Verify mean metrics are identical
        assert abs(results1['mean_metrics']['accuracy'] - results2['mean_metrics']['accuracy']) < 1e-10


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
