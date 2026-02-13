"""
Integration tests for test_evaluator module.

This module tests the complete test evaluation pipeline including:
- Pipeline application to test set without refitting
- Single-use test evaluation enforcement
- Final metrics report generation
"""

import numpy as np
import pandas as pd
import tempfile
import shutil
import json
from pathlib import Path
import pytest

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.test_evaluator import (
    TestEvaluationLock,
    TestEvaluator,
    apply_pipeline_to_test_set,
    check_test_evaluation_status
)
from src.ensemble import StackedEnsemble
from src.preprocessing import PreprocessingPipeline


class TestTestEvaluatorIntegration:
    """Integration tests for test evaluator functionality."""
    
    @pytest.fixture
    def temp_dir(self):
        """Create a temporary directory for test files."""
        temp_dir = tempfile.mkdtemp()
        yield temp_dir
        shutil.rmtree(temp_dir)
    
    @pytest.fixture
    def synthetic_data(self):
        """Create synthetic training and test data."""
        np.random.seed(42)
        n_train, n_test = 200, 50
        n_features = 20
        
        X_train = np.random.randn(n_train, n_features)
        y_train = np.random.randint(0, 2, n_train)
        X_test = np.random.randn(n_test, n_features)
        y_test = np.random.randint(0, 2, n_test)
        
        feature_names = [f"feature_{i}" for i in range(n_features)]
        X_train_df = pd.DataFrame(X_train, columns=feature_names)
        X_test_df = pd.DataFrame(X_test, columns=feature_names)
        
        return X_train_df, y_train, X_test_df, y_test
    
    @pytest.fixture
    def fitted_ensemble(self, synthetic_data):
        """Create and fit an ensemble on synthetic data."""
        X_train_df, y_train, _, _ = synthetic_data
        
        ensemble = StackedEnsemble(
            model_names=['xgboost'],
            n_splits=3,
            n_features=10,
            smote_threshold=20.0,
            random_state=42,
            categorical_columns=[]
        )
        
        ensemble.fit(X_train_df, y_train)
        return ensemble
    
    def test_pipeline_applies_without_refitting(self, fitted_ensemble, synthetic_data, temp_dir):
        """
        Test that pipeline applies to test set without refitting.
        
        Requirements: 9.1, 9.2
        """
        _, _, X_test_df, y_test = synthetic_data
        lock_path = Path(temp_dir) / "test.lock"
        
        # Store original component references
        original_preprocessor = fitted_ensemble.retrainer.preprocessor
        original_feature_selector = fitted_ensemble.retrainer.feature_selector
        original_retrained_models = fitted_ensemble.retrainer.retrained_models
        original_meta_learner = fitted_ensemble.meta_learner
        
        # Create evaluator and evaluate
        evaluator = TestEvaluator(fitted_ensemble, lock_file_path=str(lock_path))
        test_results = evaluator.evaluate_test_set(X_test_df, y_test, attack_type="TestAttack")
        
        # Verify that components were not refitted (same object references)
        assert fitted_ensemble.retrainer.preprocessor is original_preprocessor, \
            "Preprocessing pipeline should not be refitted"
        assert fitted_ensemble.retrainer.feature_selector is original_feature_selector, \
            "Feature selector should not be refitted"
        assert fitted_ensemble.retrainer.retrained_models is original_retrained_models, \
            "Base models should not be refitted"
        assert fitted_ensemble.meta_learner is original_meta_learner, \
            "Meta learner should not be refitted"
        
        # Verify predictions were generated
        assert test_results is not None, "Test results should be generated"
        assert 'test_metrics' in test_results, "Test metrics should be present"
        
        print("✓ Pipeline applied to test set without refitting")
    
    def test_single_use_evaluation_enforcement(self, fitted_ensemble, synthetic_data, temp_dir):
        """
        Test that test evaluation can only run once.
        
        Requirements: 9.2, 9.3
        """
        _, _, X_test_df, y_test = synthetic_data
        lock_path = Path(temp_dir) / "single_use.lock"
        
        evaluator = TestEvaluator(fitted_ensemble, lock_file_path=str(lock_path))
        
        # First evaluation should succeed
        test_results_1 = evaluator.evaluate_test_set(X_test_df, y_test)
        assert test_results_1 is not None, "First evaluation should succeed"
        
        # Lock should exist
        assert evaluator.lock.is_locked(), "Lock should exist after first evaluation"
        
        # Second evaluation should fail
        with pytest.raises(RuntimeError) as exc_info:
            evaluator.evaluate_test_set(X_test_df, y_test)
        
        assert "already been evaluated" in str(exc_info.value), \
            "Error message should indicate test set was already evaluated"
        
        # Creating new evaluator with same lock should also fail
        evaluator_2 = TestEvaluator(fitted_ensemble, lock_file_path=str(lock_path))
        with pytest.raises(RuntimeError) as exc_info:
            evaluator_2.evaluate_test_set(X_test_df, y_test)
        
        assert "already been evaluated" in str(exc_info.value), \
            "New evaluator should also detect existing lock"
        
        print("✓ Single-use evaluation enforcement works correctly")
    
    def test_final_metrics_report_generation(self, fitted_ensemble, synthetic_data, temp_dir):
        """
        Test final metrics report generation.
        
        Requirements: 9.1, 9.3
        """
        _, _, X_test_df, y_test = synthetic_data
        lock_path = Path(temp_dir) / "metrics.lock"
        results_path = Path(temp_dir) / "test_results.json"
        
        evaluator = TestEvaluator(fitted_ensemble, lock_file_path=str(lock_path))
        
        # Evaluate test set
        test_results = evaluator.evaluate_test_set(
            X_test_df,
            y_test,
            attack_type="MetricsTest"
        )
        
        # Verify all required fields in test results
        assert 'attack_type' in test_results, "Attack type should be in results"
        assert test_results['attack_type'] == "MetricsTest", "Attack type should match"
        
        assert 'timestamp' in test_results, "Timestamp should be in results"
        assert 'n_test_samples' in test_results, "Sample count should be in results"
        assert test_results['n_test_samples'] == len(y_test), "Sample count should match"
        
        # Verify test metrics
        assert 'test_metrics' in test_results, "Test metrics should be present"
        required_metrics = ['accuracy', 'precision', 'recall', 'f1_score']
        for metric in required_metrics:
            assert metric in test_results['test_metrics'], f"{metric} should be in test metrics"
            assert 0 <= test_results['test_metrics'][metric] <= 1, \
                f"{metric} should be between 0 and 1"
        
        # Verify class distribution
        assert 'class_distribution' in test_results, "Class distribution should be present"
        assert 'positive' in test_results['class_distribution'], "Positive count should be present"
        assert 'negative' in test_results['class_distribution'], "Negative count should be present"
        total_samples = (test_results['class_distribution']['positive'] + 
                        test_results['class_distribution']['negative'])
        assert total_samples == len(y_test), "Class distribution should sum to total samples"
        
        # Verify prediction statistics
        assert 'predictions' in test_results, "Prediction statistics should be present"
        assert 'mean_predicted_proba' in test_results['predictions'], \
            "Mean predicted probability should be present"
        assert 'std_predicted_proba' in test_results['predictions'], \
            "Std predicted probability should be present"
        assert 'n_predicted_positive' in test_results['predictions'], \
            "Predicted positive count should be present"
        
        # Save results and verify file
        evaluator.save_test_results(str(results_path))
        assert results_path.exists(), "Results file should be created"
        
        # Load and verify saved results
        with open(results_path, 'r') as f:
            saved_results = json.load(f)
        
        assert saved_results['attack_type'] == test_results['attack_type'], \
            "Saved results should match in-memory results"
        assert saved_results['test_metrics'] == test_results['test_metrics'], \
            "Saved metrics should match in-memory metrics"
        
        print("✓ Final metrics report generated correctly")
    
    def test_lock_metadata_persistence(self, fitted_ensemble, synthetic_data, temp_dir):
        """
        Test that lock file stores and retrieves metadata correctly.
        
        Requirements: 9.2
        """
        _, _, X_test_df, y_test = synthetic_data
        lock_path = Path(temp_dir) / "metadata.lock"
        
        evaluator = TestEvaluator(fitted_ensemble, lock_file_path=str(lock_path))
        
        # Evaluate test set
        test_results = evaluator.evaluate_test_set(
            X_test_df,
            y_test,
            attack_type="MetadataTest"
        )
        
        # Check lock info
        lock_info = evaluator.lock.get_lock_info()
        assert lock_info is not None, "Lock info should be available"
        assert 'timestamp' in lock_info, "Timestamp should be in lock info"
        assert 'metadata' in lock_info, "Metadata should be in lock info"
        
        # Verify metadata content
        metadata = lock_info['metadata']
        assert metadata['attack_type'] == "MetadataTest", "Attack type should be in metadata"
        assert metadata['n_test_samples'] == len(y_test), "Sample count should be in metadata"
        assert 'test_accuracy' in metadata, "Test accuracy should be in metadata"
        
        # Verify status check function
        status = check_test_evaluation_status(str(lock_path))
        assert status['evaluated'] == True, "Status should show evaluated"
        assert status['timestamp'] == lock_info['timestamp'], "Timestamp should match"
        assert status['metadata'] == metadata, "Metadata should match"
        
        print("✓ Lock metadata persisted correctly")
    
    def test_convenience_function_integration(self, fitted_ensemble, synthetic_data, temp_dir):
        """
        Test the apply_pipeline_to_test_set convenience function.
        
        Requirements: 9.1, 9.2, 9.3
        """
        _, _, X_test_df, y_test = synthetic_data
        lock_path = Path(temp_dir) / "convenience.lock"
        results_path = Path(temp_dir) / "convenience_results.json"
        
        # Use convenience function
        test_results = apply_pipeline_to_test_set(
            fitted_ensemble,
            X_test_df,
            y_test,
            attack_type="ConvenienceTest",
            lock_file_path=str(lock_path),
            save_results_path=str(results_path)
        )
        
        # Verify results
        assert test_results is not None, "Results should be returned"
        assert 'test_metrics' in test_results, "Test metrics should be present"
        assert test_results['attack_type'] == "ConvenienceTest", "Attack type should match"
        
        # Verify lock was created
        assert Path(lock_path).exists(), "Lock file should be created"
        
        # Verify results were saved
        assert results_path.exists(), "Results file should be created"
        
        # Verify cannot evaluate again
        with pytest.raises(RuntimeError):
            apply_pipeline_to_test_set(
                fitted_ensemble,
                X_test_df,
                y_test,
                lock_file_path=str(lock_path)
            )
        
        print("✓ Convenience function works correctly")
    
    def test_evaluation_status_check(self, temp_dir):
        """
        Test the check_test_evaluation_status function.
        
        Requirements: 9.2
        """
        lock_path = Path(temp_dir) / "status.lock"
        
        # Check status before evaluation
        status_before = check_test_evaluation_status(str(lock_path))
        assert status_before['evaluated'] == False, "Should show not evaluated initially"
        assert 'message' in status_before, "Should have message when not evaluated"
        
        # Create lock manually
        lock = TestEvaluationLock(str(lock_path))
        test_metadata = {
            'attack_type': 'StatusTest',
            'n_test_samples': 100,
            'test_accuracy': 0.85
        }
        lock.create_lock(metadata=test_metadata)
        
        # Check status after evaluation
        status_after = check_test_evaluation_status(str(lock_path))
        assert status_after['evaluated'] == True, "Should show evaluated after lock creation"
        assert 'timestamp' in status_after, "Should have timestamp"
        assert status_after['metadata'] == test_metadata, "Metadata should match"
        
        print("✓ Evaluation status check works correctly")
    
    def test_unfitted_ensemble_rejection(self, synthetic_data, temp_dir):
        """
        Test that unfitted ensemble is rejected.
        
        Requirements: 9.1
        """
        _, _, X_test_df, y_test = synthetic_data
        lock_path = Path(temp_dir) / "unfitted.lock"
        
        # Create unfitted ensemble
        unfitted_ensemble = StackedEnsemble(
            model_names=['xgboost'],
            n_splits=3,
            n_features=10,
            smote_threshold=20.0,
            random_state=42,
            categorical_columns=[]
        )
        
        # Should raise error when creating evaluator with unfitted ensemble
        with pytest.raises(ValueError) as exc_info:
            TestEvaluator(unfitted_ensemble, lock_file_path=str(lock_path))
        
        assert "must be fitted" in str(exc_info.value).lower(), \
            "Error message should indicate ensemble must be fitted"
        
        print("✓ Unfitted ensemble correctly rejected")


def run_integration_tests():
    """Run all integration tests manually (without pytest)."""
    print("\n" + "="*70)
    print("TEST EVALUATOR INTEGRATION TESTS")
    print("="*70)
    
    test_suite = TestTestEvaluatorIntegration()
    
    # Create fixtures manually
    temp_dir = tempfile.mkdtemp()
    
    try:
        # Create synthetic data
        np.random.seed(42)
        n_train, n_test = 200, 50
        n_features = 20
        
        X_train = np.random.randn(n_train, n_features)
        y_train = np.random.randint(0, 2, n_train)
        X_test = np.random.randn(n_test, n_features)
        y_test = np.random.randint(0, 2, n_test)
        
        feature_names = [f"feature_{i}" for i in range(n_features)]
        X_train_df = pd.DataFrame(X_train, columns=feature_names)
        X_test_df = pd.DataFrame(X_test, columns=feature_names)
        
        synthetic_data = (X_train_df, y_train, X_test_df, y_test)
        
        # Fit ensemble
        print("\nFitting ensemble for tests...")
        ensemble = StackedEnsemble(
            model_names=['xgboost'],
            n_splits=3,
            n_features=10,
            smote_threshold=20.0,
            random_state=42,
            categorical_columns=[]
        )
        ensemble.fit(X_train_df, y_train)
        print("✓ Ensemble fitted\n")
        
        # Run tests
        print("Running integration tests...\n")
        
        test_suite.test_pipeline_applies_without_refitting(ensemble, synthetic_data, temp_dir)
        
        # Create new temp dir for each test to avoid lock conflicts
        temp_dir_2 = tempfile.mkdtemp()
        test_suite.test_single_use_evaluation_enforcement(ensemble, synthetic_data, temp_dir_2)
        shutil.rmtree(temp_dir_2)
        
        temp_dir_3 = tempfile.mkdtemp()
        test_suite.test_final_metrics_report_generation(ensemble, synthetic_data, temp_dir_3)
        shutil.rmtree(temp_dir_3)
        
        temp_dir_4 = tempfile.mkdtemp()
        test_suite.test_lock_metadata_persistence(ensemble, synthetic_data, temp_dir_4)
        shutil.rmtree(temp_dir_4)
        
        temp_dir_5 = tempfile.mkdtemp()
        test_suite.test_convenience_function_integration(ensemble, synthetic_data, temp_dir_5)
        shutil.rmtree(temp_dir_5)
        
        temp_dir_6 = tempfile.mkdtemp()
        test_suite.test_evaluation_status_check(temp_dir_6)
        shutil.rmtree(temp_dir_6)
        
        temp_dir_7 = tempfile.mkdtemp()
        test_suite.test_unfitted_ensemble_rejection(synthetic_data, temp_dir_7)
        shutil.rmtree(temp_dir_7)
        
        print("\n" + "="*70)
        print("ALL INTEGRATION TESTS PASSED!")
        print("="*70 + "\n")
        
    except Exception as e:
        print(f"\n❌ TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        return 1
    finally:
        shutil.rmtree(temp_dir)
    
    return 0


if __name__ == "__main__":
    exit(run_integration_tests())
