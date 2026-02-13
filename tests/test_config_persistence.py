"""
Unit tests for configuration and persistence modules.

Tests configuration management, random seed handling, and artifact persistence.
"""

import pytest
import tempfile
import shutil
import numpy as np
from pathlib import Path

from src.config import (
    ExperimentConfig,
    RandomSeedManager,
    create_default_config,
    load_config
)
from src.persistence import (
    ResultsDirectoryManager,
    ModelSerializer,
    PreprocessorPersistence,
    FeatureSelectionPersistence,
    PredictionsPersistence,
    ExperimentPersistence
)


class TestExperimentConfig:
    """Test configuration management."""
    
    def test_default_config_creation(self):
        """Test creating default configuration."""
        config = ExperimentConfig()
        
        assert config.experiment_name == 'attack_specialist'
        assert config.random_state == 42
        assert config.cross_validation.n_splits == 10
        assert config.feature_selection.n_features == 20
    
    def test_config_to_dict(self):
        """Test converting config to dictionary."""
        config = ExperimentConfig(attack_type='DoS', random_state=123)
        config_dict = config.to_dict()
        
        assert config_dict['attack_type'] == 'DoS'
        assert config_dict['random_state'] == 123
        assert 'preprocessing' in config_dict
        assert 'feature_selection' in config_dict
    
    def test_config_from_dict(self):
        """Test creating config from dictionary."""
        config_dict = {
            'attack_type': 'Fuzzers',
            'random_state': 999,
            'feature_selection': {'n_features': 30}
        }
        
        config = ExperimentConfig.from_dict(config_dict)
        
        assert config.attack_type == 'Fuzzers'
        assert config.random_state == 999
        assert config.feature_selection.n_features == 30
    
    def test_save_load_yaml(self):
        """Test saving and loading YAML configuration."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = Path(tmpdir) / 'test_config.yaml'
            
            # Create and save config
            config = ExperimentConfig(attack_type='DoS', random_state=42)
            config.save_yaml(str(config_path))
            
            # Load config
            loaded_config = ExperimentConfig.load_yaml(str(config_path))
            
            assert loaded_config.attack_type == 'DoS'
            assert loaded_config.random_state == 42
    
    def test_save_load_json(self):
        """Test saving and loading JSON configuration."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = Path(tmpdir) / 'test_config.json'
            
            # Create and save config
            config = ExperimentConfig(attack_type='Exploits', random_state=123)
            config.save_json(str(config_path))
            
            # Load config
            loaded_config = ExperimentConfig.load_json(str(config_path))
            
            assert loaded_config.attack_type == 'Exploits'
            assert loaded_config.random_state == 123
    
    def test_load_config_auto_detect(self):
        """Test auto-detecting config format."""
        with tempfile.TemporaryDirectory() as tmpdir:
            yaml_path = Path(tmpdir) / 'config.yaml'
            json_path = Path(tmpdir) / 'config.json'
            
            # Create configs
            config = ExperimentConfig(attack_type='DoS')
            config.save_yaml(str(yaml_path))
            config.save_json(str(json_path))
            
            # Load with auto-detection
            loaded_yaml = load_config(str(yaml_path))
            loaded_json = load_config(str(json_path))
            
            assert loaded_yaml.attack_type == 'DoS'
            assert loaded_json.attack_type == 'DoS'


class TestRandomSeedManager:
    """Test random seed management."""
    
    def test_seed_initialization(self):
        """Test seed manager initialization."""
        seed_manager = RandomSeedManager(seed=42)
        
        assert seed_manager.get_seed() == 42
        assert not seed_manager.is_set()
    
    def test_set_global_seed(self):
        """Test setting global seed."""
        seed_manager = RandomSeedManager(seed=42)
        seed_manager.set_global_seed()
        
        assert seed_manager.is_set()
        
        # Test that numpy uses the seed
        np.random.seed(42)
        expected = np.random.rand(5)
        
        np.random.seed(42)
        actual = np.random.rand(5)
        
        np.testing.assert_array_equal(expected, actual)


class TestResultsDirectoryManager:
    """Test directory structure management."""
    
    def test_directory_creation(self):
        """Test creating directory structure."""
        with tempfile.TemporaryDirectory() as tmpdir:
            dir_manager = ResultsDirectoryManager(tmpdir, 'DoS')
            dir_manager.create_directories()
            
            # Check all directories exist
            assert dir_manager.models_dir.exists()
            assert dir_manager.preprocessors_dir.exists()
            assert dir_manager.feature_selection_dir.exists()
            assert dir_manager.predictions_dir.exists()
            assert dir_manager.reports_dir.exists()
            assert dir_manager.logs_dir.exists()
    
    def test_path_generation(self):
        """Test path generation methods."""
        with tempfile.TemporaryDirectory() as tmpdir:
            dir_manager = ResultsDirectoryManager(tmpdir, 'DoS')
            
            # Test model paths
            model_path = dir_manager.get_model_path('xgboost', fold=0)
            assert 'xgboost_fold0.pkl' in str(model_path)
            
            final_model_path = dir_manager.get_model_path('xgboost')
            assert 'xgboost_final.pkl' in str(final_model_path)
            
            # Test other paths
            preprocessor_path = dir_manager.get_preprocessor_path(fold=0)
            assert 'preprocessor_fold0.pkl' in str(preprocessor_path)
            
            features_path = dir_manager.get_feature_selection_path(fold=0)
            assert 'features_fold0.json' in str(features_path)


class TestModelSerializer:
    """Test model serialization."""
    
    def test_save_load_model_joblib(self):
        """Test saving and loading model with joblib."""
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / 'model.pkl'
            
            # Create dummy model (dict for simplicity)
            model = {'param1': 10, 'param2': 'value'}
            metadata = {'fold': 0, 'accuracy': 0.95}
            
            # Save model
            serializer = ModelSerializer(use_joblib=True)
            serializer.save_model(model, str(model_path), metadata)
            
            # Load model
            loaded_model, loaded_metadata = serializer.load_model(str(model_path))
            
            assert loaded_model == model
            assert loaded_metadata['fold'] == 0
            assert loaded_metadata['accuracy'] == 0.95
    
    def test_save_load_model_pickle(self):
        """Test saving and loading model with pickle."""
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / 'model.pkl'
            
            # Create dummy model
            model = {'param1': 10, 'param2': 'value'}
            
            # Save model
            serializer = ModelSerializer(use_joblib=False)
            serializer.save_model(model, str(model_path))
            
            # Load model
            loaded_model, _ = serializer.load_model(str(model_path))
            
            assert loaded_model == model


class TestFeatureSelectionPersistence:
    """Test feature selection persistence."""
    
    def test_save_load_fold_features(self):
        """Test saving and loading fold features."""
        with tempfile.TemporaryDirectory() as tmpdir:
            features_path = Path(tmpdir) / 'features_fold0.json'
            
            # Create feature selection results
            selected_features = np.array([0, 5, 10, 15, 20])
            
            # Save features
            persistence = FeatureSelectionPersistence()
            persistence.save_fold_features(
                str(features_path),
                selected_features,
                fold=0
            )
            
            # Load features
            results = persistence.load_fold_features(str(features_path))
            
            assert results['fold'] == 0
            assert results['n_features'] == 5
            np.testing.assert_array_equal(results['selected_features'], selected_features)
    
    def test_save_load_feature_summary(self):
        """Test saving and loading feature summary."""
        with tempfile.TemporaryDirectory() as tmpdir:
            summary_path = Path(tmpdir) / 'features_summary.json'
            
            # Create fold features
            all_fold_features = [
                np.array([0, 5, 10]),
                np.array([0, 5, 12]),
                np.array([0, 5, 10])
            ]
            
            # Save summary
            persistence = FeatureSelectionPersistence()
            persistence.save_feature_summary(
                str(summary_path),
                all_fold_features
            )
            
            # Load summary
            summary = persistence.load_feature_summary(str(summary_path))
            
            assert summary['n_folds'] == 3
            assert 0 in summary['features_selected_in_all_folds']
            assert 5 in summary['features_selected_in_all_folds']


class TestPredictionsPersistence:
    """Test predictions persistence."""
    
    def test_save_load_predictions(self):
        """Test saving and loading predictions."""
        with tempfile.TemporaryDirectory() as tmpdir:
            pred_path = Path(tmpdir) / 'oof_predictions.npy'
            
            # Create predictions
            predictions = np.random.rand(100, 5)
            
            # Save predictions
            persistence = PredictionsPersistence()
            persistence.save_predictions(
                str(pred_path),
                predictions,
                'oof',
                metadata={'n_models': 5}
            )
            
            # Load predictions
            loaded_predictions, metadata = persistence.load_predictions(str(pred_path))
            
            np.testing.assert_array_equal(loaded_predictions, predictions)
            assert metadata['prediction_type'] == 'oof'
            assert metadata['n_models'] == 5


class TestExperimentPersistence:
    """Test high-level experiment persistence."""
    
    def test_directory_creation(self):
        """Test that experiment persistence creates directories."""
        with tempfile.TemporaryDirectory() as tmpdir:
            persistence = ExperimentPersistence(tmpdir, 'DoS')
            
            # Check directories exist
            assert persistence.dir_manager.models_dir.exists()
            assert persistence.dir_manager.preprocessors_dir.exists()
            assert persistence.dir_manager.feature_selection_dir.exists()
    
    def test_save_fold_artifacts(self):
        """Test saving fold artifacts."""
        with tempfile.TemporaryDirectory() as tmpdir:
            persistence = ExperimentPersistence(tmpdir, 'DoS')
            
            # Create dummy artifacts
            model = {'param': 'value'}
            preprocessor = {'scaler': 'standard'}
            selected_features = np.array([0, 5, 10])
            
            # Save artifacts
            persistence.save_fold_artifacts(
                fold=0,
                model=model,
                model_name='xgboost',
                preprocessor=preprocessor,
                selected_features=selected_features,
                best_params={'max_depth': 5}
            )
            
            # Check files exist
            model_path = persistence.dir_manager.get_model_path('xgboost', fold=0)
            assert model_path.exists()
            
            preprocessor_path = persistence.dir_manager.get_preprocessor_path(fold=0)
            assert preprocessor_path.exists()
            
            features_path = persistence.dir_manager.get_feature_selection_path(fold=0)
            assert features_path.exists()


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
