"""
End-to-end integration tests for the complete training and evaluation pipeline.

These tests verify that:
1. The full training pipeline (main.py) works correctly on synthetic data
2. All components integrate properly from data loading through model saving
3. The final evaluation script (evaluate.py) works correctly
4. The single-use test evaluation safeguards function properly

Requirements tested: 1.1, 1.2, 1.3, 1.4, 9.1, 9.2
"""

import numpy as np
import pandas as pd
import pytest
import tempfile
import shutil
from pathlib import Path
import pickle
import json

from attack_specialist.src.data_loader import DataLoader, filter_for_binary_classification, ATTACK_CATEGORIES
from attack_specialist.src.ensemble import StackedEnsemble
from attack_specialist.src.test_evaluator import TestEvaluator


class TestEndToEndTrainingPipeline:
    """Test the complete training pipeline on synthetic data."""
    
    @pytest.fixture
    def synthetic_dataset(self):
        """Create synthetic train and test datasets."""
        np.random.seed(42)
        
        # Create synthetic training data
        n_train = 300
        n_test = 100
        n_features = 25
        
        # Generate features
        X_train = np.random.randn(n_train, n_features)
        X_test = np.random.randn(n_test, n_features)
        
        # Create feature names
        feature_names = [f'feature_{i}' for i in range(n_features)]
        
        # Generate labels with imbalance (to test SMOTE)
        # 80% Normal, 20% DoS attack
        y_train = np.random.choice(['Normal', 'DoS'], size=n_train, p=[0.8, 0.2])
        y_test = np.random.choice(['Normal', 'DoS'], size=n_test, p=[0.8, 0.2])
        
        # Create DataFrames
        train_df = pd.DataFrame(X_train, columns=feature_names)
        train_df['attack_cat'] = y_train
        
        test_df = pd.DataFrame(X_test, columns=feature_names)
        test_df['attack_cat'] = y_test
        
        # Create temporary directory for CSV files
        temp_dir = tempfile.mkdtemp()
        train_path = Path(temp_dir) / 'train.csv'
        test_path = Path(temp_dir) / 'test.csv'
        
        train_df.to_csv(train_path, index=False)
        test_df.to_csv(test_path, index=False)
        
        yield {
            'train_path': str(train_path),
            'test_path': str(test_path),
            'temp_dir': temp_dir,
            'n_features': n_features,
            'attack_type': 'DoS'
        }
        
        # Cleanup
        shutil.rmtree(temp_dir)
    
    def test_full_training_pipeline_executes(self, synthetic_dataset):
        """Test that the full training pipeline executes without errors."""
        # Load data
        data_loader = DataLoader(
            synthetic_dataset['train_path'],
            synthetic_dataset['test_path']
        )
        train_data = data_loader.load_train_data()
        
        # Filter for binary classification
        X_train, y_train = filter_for_binary_classification(
            train_data,
            synthetic_dataset['attack_type'],
            label_column='attack_cat'
        )
        
        # Verify data was filtered correctly
        assert len(X_train) > 0
        assert len(y_train) > 0
        assert len(X_train) == len(y_train)
        assert set(y_train.unique()) == {0, 1}
        
        # Train stacked ensemble
        ensemble = StackedEnsemble(
            model_names=['random_forest', 'extra_trees'],
            n_splits=3,
            n_features=10,
            smote_threshold=20.0,
            random_state=42,
            categorical_columns=[]
        )
        
        ensemble.fit(X_train, y_train)
        
        # Verify ensemble was trained
        assert ensemble.is_fitted
        
        # Verify CV results are available
        cv_results = ensemble.get_cv_results()
        assert len(cv_results) == 2  # Two models
        assert 'random_forest' in cv_results
        assert 'extra_trees' in cv_results
        
        # Verify each model has proper CV results
        for model_name, results in cv_results.items():
            assert 'mean_metrics' in results
            assert 'std_metrics' in results
            assert 'fold_metrics' in results
            
            # Check metrics
            assert 'accuracy' in results['mean_metrics']
            assert 'precision' in results['mean_metrics']
            assert 'recall' in results['mean_metrics']
            assert 'f1' in results['mean_metrics']
            
            # Verify metrics are in valid range
            assert 0.0 <= results['mean_metrics']['accuracy'] <= 1.0
            assert 0.0 <= results['mean_metrics']['f1'] <= 1.0
        
        # Verify OOF predictions
        oof_matrix = ensemble.get_oof_matrix()
        assert oof_matrix is not None
        assert oof_matrix.shape[0] == len(y_train)
        assert oof_matrix.shape[1] == 2  # Two base models
    
    def test_training_pipeline_saves_artifacts(self, synthetic_dataset):
        """Test that training pipeline saves all required artifacts."""
        # Create temporary output directory
        output_dir = tempfile.mkdtemp()
        
        try:
            # Load and prepare data
            data_loader = DataLoader(
                synthetic_dataset['train_path'],
                synthetic_dataset['test_path']
            )
            train_data = data_loader.load_train_data()
            X_train, y_train = filter_for_binary_classification(
                train_data,
                synthetic_dataset['attack_type'],
                label_column='attack_cat'
            )
            
            # Train ensemble
            ensemble = StackedEnsemble(
                model_names=['random_forest'],
                n_splits=3,
                n_features=10,
                smote_threshold=20.0,
                random_state=42,
                categorical_columns=[]
            )
            ensemble.fit(X_train, y_train)
            
            # Setup output directory structure
            attack_dir = Path(output_dir) / synthetic_dataset['attack_type'].lower()
            (attack_dir / 'models').mkdir(parents=True, exist_ok=True)
            (attack_dir / 'predictions').mkdir(parents=True, exist_ok=True)
            (attack_dir / 'reports').mkdir(parents=True, exist_ok=True)
            
            # Save ensemble model
            ensemble_path = attack_dir / 'models' / 'ensemble.pkl'
            with open(ensemble_path, 'wb') as f:
                pickle.dump(ensemble, f)
            
            # Save OOF predictions
            oof_predictions = ensemble.get_oof_matrix()
            oof_path = attack_dir / 'predictions' / 'oof_predictions.npy'
            np.save(oof_path, oof_predictions)
            
            # Save CV results
            cv_results = ensemble.get_cv_results()
            cv_results_serializable = {}
            for model_name, results in cv_results.items():
                cv_results_serializable[model_name] = {
                    'mean_metrics': {k: float(v) for k, v in results['mean_metrics'].items()},
                    'std_metrics': {k: float(v) for k, v in results['std_metrics'].items()},
                    'fold_count': len(results['fold_metrics'])
                }
            
            cv_results_path = attack_dir / 'reports' / 'cv_results.json'
            with open(cv_results_path, 'w') as f:
                json.dump(cv_results_serializable, f, indent=2)
            
            # Verify all artifacts were saved
            assert ensemble_path.exists()
            assert oof_path.exists()
            assert cv_results_path.exists()
            
            # Verify artifacts can be loaded
            with open(ensemble_path, 'rb') as f:
                loaded_ensemble = pickle.load(f)
            assert loaded_ensemble.is_fitted
            
            loaded_oof = np.load(oof_path)
            assert loaded_oof.shape == oof_predictions.shape
            
            with open(cv_results_path, 'r') as f:
                loaded_cv_results = json.load(f)
            assert 'random_forest' in loaded_cv_results
            
        finally:
            # Cleanup
            shutil.rmtree(output_dir)
    
    def test_training_pipeline_with_multiple_models(self, synthetic_dataset):
        """Test training pipeline with multiple base models."""
        # Load and prepare data
        data_loader = DataLoader(
            synthetic_dataset['train_path'],
            synthetic_dataset['test_path']
        )
        train_data = data_loader.load_train_data()
        X_train, y_train = filter_for_binary_classification(
            train_data,
            synthetic_dataset['attack_type'],
            label_column='attack_cat'
        )
        
        # Train ensemble with multiple models
        ensemble = StackedEnsemble(
            model_names=['random_forest', 'extra_trees', 'xgboost'],
            n_splits=3,
            n_features=10,
            smote_threshold=20.0,
            random_state=42,
            categorical_columns=[]
        )
        ensemble.fit(X_train, y_train)
        
        # Verify all models were trained
        cv_results = ensemble.get_cv_results()
        assert len(cv_results) == 3
        assert 'random_forest' in cv_results
        assert 'extra_trees' in cv_results
        assert 'xgboost' in cv_results
        
        # Verify OOF matrix has correct shape
        oof_matrix = ensemble.get_oof_matrix()
        assert oof_matrix.shape[1] == 3  # Three base models
    
    def test_training_pipeline_handles_imbalanced_data(self, synthetic_dataset):
        """Test that training pipeline handles imbalanced data with SMOTE."""
        # Create highly imbalanced dataset
        np.random.seed(42)
        n_samples = 300
        n_features = 20
        
        X = np.random.randn(n_samples, n_features)
        # Create 30:1 imbalance to trigger SMOTE
        y = np.array([0] * 290 + [1] * 10)
        np.random.shuffle(y)
        
        X_df = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(n_features)])
        
        # Train ensemble
        ensemble = StackedEnsemble(
            model_names=['random_forest'],
            n_splits=3,
            n_features=10,
            smote_threshold=20.0,
            random_state=42,
            categorical_columns=[]
        )
        ensemble.fit(X_df, y)
        
        # Verify training completed
        assert ensemble.is_fitted
        
        # Verify SMOTE was applied (check fold info)
        cv_results = ensemble.get_cv_results()
        assert 'random_forest' in cv_results
        
        # Check that at least one fold applied SMOTE
        fold_metrics = cv_results['random_forest']['fold_metrics']
        smote_applied_count = sum(
            1 for fold_info in fold_metrics.values()
            if fold_info.get('smote_applied', False)
        )
        assert smote_applied_count > 0


class TestEndToEndEvaluationPipeline:
    """Test the complete evaluation pipeline on synthetic data."""
    
    @pytest.fixture
    def trained_ensemble_setup(self):
        """Create a trained ensemble and test data for evaluation."""
        np.random.seed(42)
        
        # Create synthetic training data
        n_train = 200
        n_test = 80
        n_features = 20
        
        X_train = np.random.randn(n_train, n_features)
        X_test = np.random.randn(n_test, n_features)
        
        feature_names = [f'feature_{i}' for i in range(n_features)]
        
        y_train = np.random.choice(['Normal', 'DoS'], size=n_train, p=[0.75, 0.25])
        y_test = np.random.choice(['Normal', 'DoS'], size=n_test, p=[0.75, 0.25])
        
        # Create DataFrames
        train_df = pd.DataFrame(X_train, columns=feature_names)
        train_df['attack_cat'] = y_train
        
        test_df = pd.DataFrame(X_test, columns=feature_names)
        test_df['attack_cat'] = y_test
        
        # Create temporary directory
        temp_dir = tempfile.mkdtemp()
        train_path = Path(temp_dir) / 'train.csv'
        test_path = Path(temp_dir) / 'test.csv'
        
        train_df.to_csv(train_path, index=False)
        test_df.to_csv(test_path, index=False)
        
        # Train ensemble
        data_loader = DataLoader(str(train_path), str(test_path))
        train_data = data_loader.load_train_data()
        X_train_filtered, y_train_filtered = filter_for_binary_classification(
            train_data, 'DoS', label_column='attack_cat'
        )
        
        ensemble = StackedEnsemble(
            model_names=['random_forest', 'extra_trees'],
            n_splits=3,
            n_features=10,
            smote_threshold=20.0,
            random_state=42,
            categorical_columns=[]
        )
        ensemble.fit(X_train_filtered, y_train_filtered)
        
        # Setup output directory
        output_dir = Path(temp_dir) / 'results'
        attack_dir = output_dir / 'dos'
        (attack_dir / 'models').mkdir(parents=True, exist_ok=True)
        (attack_dir / 'reports').mkdir(parents=True, exist_ok=True)
        
        # Save ensemble
        ensemble_path = attack_dir / 'models' / 'ensemble.pkl'
        with open(ensemble_path, 'wb') as f:
            pickle.dump(ensemble, f)
        
        yield {
            'train_path': str(train_path),
            'test_path': str(test_path),
            'temp_dir': temp_dir,
            'output_dir': str(output_dir),
            'attack_dir': str(attack_dir),
            'ensemble': ensemble,
            'attack_type': 'DoS'
        }
        
        # Cleanup
        shutil.rmtree(temp_dir)
    
    def test_evaluation_pipeline_executes(self, trained_ensemble_setup):
        """Test that evaluation pipeline executes without errors."""
        # Load test data
        data_loader = DataLoader(
            trained_ensemble_setup['train_path'],
            trained_ensemble_setup['test_path']
        )
        test_data = data_loader.load_test_data()
        
        # Filter for binary classification
        X_test, y_test = filter_for_binary_classification(
            test_data,
            trained_ensemble_setup['attack_type'],
            label_column='attack_cat'
        )
        
        # Create test evaluator
        lock_file = Path(trained_ensemble_setup['attack_dir']) / '.test_evaluation.lock'
        evaluator = TestEvaluator(
            ensemble=trained_ensemble_setup['ensemble'],
            lock_file_path=str(lock_file)
        )
        
        # Evaluate test set
        test_results = evaluator.evaluate_test_set(
            X_test=X_test,
            y_test=y_test,
            attack_type=trained_ensemble_setup['attack_type']
        )
        
        # Verify results structure
        assert 'attack_type' in test_results
        assert 'timestamp' in test_results
        assert 'test_metrics' in test_results
        assert 'predictions' in test_results
        
        # Verify metrics
        metrics = test_results['test_metrics']
        assert 'accuracy' in metrics
        assert 'precision' in metrics
        assert 'recall' in metrics
        assert 'f1_score' in metrics
        
        # Verify metrics are in valid range
        assert 0.0 <= metrics['accuracy'] <= 1.0
        assert 0.0 <= metrics['precision'] <= 1.0
        assert 0.0 <= metrics['recall'] <= 1.0
        assert 0.0 <= metrics['f1_score'] <= 1.0
        
        # Verify lock file was created
        assert lock_file.exists()
    
    def test_evaluation_single_use_enforcement(self, trained_ensemble_setup):
        """Test that test evaluation can only be performed once."""
        # Load test data
        data_loader = DataLoader(
            trained_ensemble_setup['train_path'],
            trained_ensemble_setup['test_path']
        )
        test_data = data_loader.load_test_data()
        X_test, y_test = filter_for_binary_classification(
            test_data,
            trained_ensemble_setup['attack_type'],
            label_column='attack_cat'
        )
        
        # Create test evaluator
        lock_file = Path(trained_ensemble_setup['attack_dir']) / '.test_evaluation.lock'
        evaluator = TestEvaluator(
            ensemble=trained_ensemble_setup['ensemble'],
            lock_file_path=str(lock_file)
        )
        
        # First evaluation should succeed
        test_results = evaluator.evaluate_test_set(
            X_test=X_test,
            y_test=y_test,
            attack_type=trained_ensemble_setup['attack_type']
        )
        assert test_results is not None
        
        # Second evaluation should fail
        with pytest.raises(RuntimeError, match="already been evaluated"):
            evaluator.evaluate_test_set(
                X_test=X_test,
                y_test=y_test,
                attack_type=trained_ensemble_setup['attack_type']
            )
    
    def test_evaluation_saves_results(self, trained_ensemble_setup):
        """Test that evaluation saves results correctly."""
        # Load test data
        data_loader = DataLoader(
            trained_ensemble_setup['train_path'],
            trained_ensemble_setup['test_path']
        )
        test_data = data_loader.load_test_data()
        X_test, y_test = filter_for_binary_classification(
            test_data,
            trained_ensemble_setup['attack_type'],
            label_column='attack_cat'
        )
        
        # Create test evaluator
        lock_file = Path(trained_ensemble_setup['attack_dir']) / '.test_evaluation.lock'
        results_file = Path(trained_ensemble_setup['attack_dir']) / 'reports' / 'test_results.json'
        
        evaluator = TestEvaluator(
            ensemble=trained_ensemble_setup['ensemble'],
            lock_file_path=str(lock_file)
        )
        
        # Evaluate and save
        test_results = evaluator.evaluate_test_set(
            X_test=X_test,
            y_test=y_test,
            attack_type=trained_ensemble_setup['attack_type']
        )
        evaluator.save_test_results(str(results_file))
        
        # Verify results file was created
        assert results_file.exists()
        
        # Verify results can be loaded
        with open(results_file, 'r') as f:
            loaded_results = json.load(f)
        
        assert loaded_results['attack_type'] == trained_ensemble_setup['attack_type']
        assert 'test_metrics' in loaded_results
        assert 'accuracy' in loaded_results['test_metrics']


class TestEndToEndComponentIntegration:
    """Test that all components work together correctly."""
    
    def test_all_components_integrate_correctly(self):
        """Test complete integration from data loading through evaluation."""
        np.random.seed(42)
        
        # Create synthetic dataset
        n_train = 250
        n_test = 100
        n_features = 20
        
        X_train = np.random.randn(n_train, n_features)
        X_test = np.random.randn(n_test, n_features)
        
        feature_names = [f'feature_{i}' for i in range(n_features)]
        
        y_train = np.random.choice(['Normal', 'Fuzzers'], size=n_train, p=[0.7, 0.3])
        y_test = np.random.choice(['Normal', 'Fuzzers'], size=n_test, p=[0.7, 0.3])
        
        train_df = pd.DataFrame(X_train, columns=feature_names)
        train_df['attack_cat'] = y_train
        
        test_df = pd.DataFrame(X_test, columns=feature_names)
        test_df['attack_cat'] = y_test
        
        # Create temporary directory
        temp_dir = tempfile.mkdtemp()
        
        try:
            train_path = Path(temp_dir) / 'train.csv'
            test_path = Path(temp_dir) / 'test.csv'
            
            train_df.to_csv(train_path, index=False)
            test_df.to_csv(test_path, index=False)
            
            # Step 1: Load data
            data_loader = DataLoader(str(train_path), str(test_path))
            train_data = data_loader.load_train_data()
            
            # Step 2: Filter for binary classification
            X_train_filtered, y_train_filtered = filter_for_binary_classification(
                train_data, 'Fuzzers', label_column='attack_cat'
            )
            
            # Step 3: Train ensemble
            ensemble = StackedEnsemble(
                model_names=['random_forest', 'extra_trees'],
                n_splits=3,
                n_features=10,
                smote_threshold=20.0,
                random_state=42,
                categorical_columns=[]
            )
            ensemble.fit(X_train_filtered, y_train_filtered)
            
            # Step 4: Get training results
            cv_results = ensemble.get_cv_results()
            oof_matrix = ensemble.get_oof_matrix()
            
            # Verify training results
            assert len(cv_results) == 2
            assert oof_matrix.shape[0] == len(y_train_filtered)
            
            # Step 5: Evaluate on test set
            test_data = data_loader.load_test_data()
            X_test_filtered, y_test_filtered = filter_for_binary_classification(
                test_data, 'Fuzzers', label_column='attack_cat'
            )
            
            # Step 6: Create evaluator and evaluate
            lock_file = Path(temp_dir) / '.test_evaluation.lock'
            evaluator = TestEvaluator(
                ensemble=ensemble,
                lock_file_path=str(lock_file)
            )
            
            test_results = evaluator.evaluate_test_set(
                X_test=X_test_filtered,
                y_test=y_test_filtered,
                attack_type='Fuzzers'
            )
            
            # Verify complete pipeline results
            assert test_results is not None
            assert 'test_metrics' in test_results
            assert lock_file.exists()
            
            # Verify test metrics are reasonable
            assert 0.0 <= test_results['test_metrics']['accuracy'] <= 1.0
            
        finally:
            # Cleanup
            shutil.rmtree(temp_dir)
    
    def test_pipeline_reproducibility(self):
        """Test that pipeline produces reproducible results with same seed."""
        np.random.seed(42)
        
        # Create synthetic dataset
        n_samples = 200
        n_features = 15
        
        X = np.random.randn(n_samples, n_features)
        y = np.random.randint(0, 2, n_samples)
        
        X_df = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(n_features)])
        
        # Train ensemble twice with same seed
        ensemble1 = StackedEnsemble(
            model_names=['random_forest'],
            n_splits=3,
            n_features=8,
            smote_threshold=20.0,
            random_state=42,
            categorical_columns=[]
        )
        ensemble1.fit(X_df.copy(), y.copy())
        
        ensemble2 = StackedEnsemble(
            model_names=['random_forest'],
            n_splits=3,
            n_features=8,
            smote_threshold=20.0,
            random_state=42,
            categorical_columns=[]
        )
        ensemble2.fit(X_df.copy(), y.copy())
        
        # Verify OOF predictions are identical
        oof1 = ensemble1.get_oof_matrix()
        oof2 = ensemble2.get_oof_matrix()
        
        np.testing.assert_array_almost_equal(oof1, oof2, decimal=10)
        
        # Verify CV metrics are identical
        cv1 = ensemble1.get_cv_results()
        cv2 = ensemble2.get_cv_results()
        
        assert abs(cv1['random_forest']['mean_metrics']['accuracy'] - 
                   cv2['random_forest']['mean_metrics']['accuracy']) < 1e-10


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
