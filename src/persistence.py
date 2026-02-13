"""
Model and results persistence module.

This module provides utilities for:
- Model serialization (pickle/joblib)
- Preprocessing transformer persistence
- Feature selection results storage
- Organized results directory structure
"""

import pickle
import joblib
import json
import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional, List
from datetime import datetime


class ResultsDirectoryManager:
    """
    Manages organized directory structure for experiment results.
    
    Creates and maintains a consistent directory structure:
    results/
    ├── {attack_type}/
    │   ├── models/           # Trained models
    │   ├── preprocessors/    # Preprocessing transformers
    │   ├── feature_selection/ # Feature selection results
    │   ├── predictions/      # OOF and test predictions
    │   ├── reports/          # Training and evaluation reports
    │   └── logs/             # Log files
    """
    
    def __init__(self, base_dir: str, attack_type: str):
        """
        Initialize the directory manager.
        
        Args:
            base_dir: Base output directory
            attack_type: Attack type being trained
        """
        self.base_dir = Path(base_dir)
        self.attack_type = attack_type.lower()
        self.attack_dir = self.base_dir / self.attack_type
        
        # Subdirectories
        self.models_dir = self.attack_dir / 'models'
        self.preprocessors_dir = self.attack_dir / 'preprocessors'
        self.feature_selection_dir = self.attack_dir / 'feature_selection'
        self.predictions_dir = self.attack_dir / 'predictions'
        self.reports_dir = self.attack_dir / 'reports'
        self.logs_dir = self.attack_dir / 'logs'
    
    def create_directories(self) -> None:
        """Create all necessary directories."""
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.preprocessors_dir.mkdir(parents=True, exist_ok=True)
        self.feature_selection_dir.mkdir(parents=True, exist_ok=True)
        self.predictions_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
    
    def get_model_path(self, model_name: str, fold: Optional[int] = None) -> Path:
        """
        Get path for saving/loading a model.
        
        Args:
            model_name: Name of the model
            fold: Fold number (None for final retrained model)
            
        Returns:
            Path to model file
        """
        if fold is not None:
            return self.models_dir / f'{model_name}_fold{fold}.pkl'
        return self.models_dir / f'{model_name}_final.pkl'
    
    def get_preprocessor_path(self, fold: Optional[int] = None) -> Path:
        """
        Get path for saving/loading preprocessor.
        
        Args:
            fold: Fold number (None for final preprocessor)
            
        Returns:
            Path to preprocessor file
        """
        if fold is not None:
            return self.preprocessors_dir / f'preprocessor_fold{fold}.pkl'
        return self.preprocessors_dir / 'preprocessor_final.pkl'
    
    def get_feature_selection_path(self, fold: Optional[int] = None) -> Path:
        """
        Get path for saving/loading feature selection results.
        
        Args:
            fold: Fold number (None for aggregated results)
            
        Returns:
            Path to feature selection file
        """
        if fold is not None:
            return self.feature_selection_dir / f'features_fold{fold}.json'
        return self.feature_selection_dir / 'features_summary.json'
    
    def get_predictions_path(self, prediction_type: str) -> Path:
        """
        Get path for saving/loading predictions.
        
        Args:
            prediction_type: Type of predictions ('oof', 'test', etc.)
            
        Returns:
            Path to predictions file
        """
        return self.predictions_dir / f'{prediction_type}_predictions.npy'
    
    def get_report_path(self, report_type: str) -> Path:
        """
        Get path for saving/loading reports.
        
        Args:
            report_type: Type of report ('training', 'test', etc.)
            
        Returns:
            Path to report file
        """
        return self.reports_dir / f'{report_type}_report.json'
    
    def get_log_path(self, log_name: str = 'training.log') -> Path:
        """
        Get path for log file.
        
        Args:
            log_name: Name of log file
            
        Returns:
            Path to log file
        """
        return self.logs_dir / log_name


class ModelSerializer:
    """
    Handles model serialization using pickle or joblib.
    
    Provides methods to save and load trained models with metadata.
    """
    
    def __init__(self, use_joblib: bool = True):
        """
        Initialize the model serializer.
        
        Args:
            use_joblib: Whether to use joblib (True) or pickle (False)
        """
        self.use_joblib = use_joblib
    
    def save_model(
        self,
        model: Any,
        path: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """
        Save a model to disk with optional metadata.
        
        Args:
            model: Model instance to save
            path: Path to save model
            metadata: Optional metadata dictionary
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        # Create save object
        save_obj = {
            'model': model,
            'metadata': metadata or {},
            'timestamp': datetime.now().isoformat()
        }
        
        # Save using joblib or pickle
        if self.use_joblib:
            joblib.dump(save_obj, path, compress=3)
        else:
            with open(path, 'wb') as f:
                pickle.dump(save_obj, f)
    
    def load_model(self, path: str) -> tuple[Any, Dict[str, Any]]:
        """
        Load a model from disk.
        
        Args:
            path: Path to model file
            
        Returns:
            Tuple of (model, metadata)
            
        Raises:
            FileNotFoundError: If model file doesn't exist
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")
        
        # Load using joblib or pickle
        if self.use_joblib:
            save_obj = joblib.load(path)
        else:
            with open(path, 'rb') as f:
                save_obj = pickle.load(f)
        
        return save_obj['model'], save_obj.get('metadata', {})


class PreprocessorPersistence:
    """
    Handles persistence of preprocessing transformers.
    
    Saves fitted preprocessing pipelines for test-time reuse.
    """
    
    def __init__(self, serializer: Optional[ModelSerializer] = None):
        """
        Initialize preprocessor persistence.
        
        Args:
            serializer: ModelSerializer instance (creates default if None)
        """
        self.serializer = serializer or ModelSerializer(use_joblib=True)
    
    def save_preprocessor(
        self,
        preprocessor: Any,
        path: str,
        fold: Optional[int] = None
    ) -> None:
        """
        Save a preprocessing pipeline.
        
        Args:
            preprocessor: Preprocessing pipeline instance
            path: Path to save preprocessor
            fold: Fold number (for metadata)
        """
        metadata = {
            'fold': fold,
            'type': 'preprocessing_pipeline'
        }
        self.serializer.save_model(preprocessor, path, metadata)
    
    def load_preprocessor(self, path: str) -> Any:
        """
        Load a preprocessing pipeline.
        
        Args:
            path: Path to preprocessor file
            
        Returns:
            Loaded preprocessing pipeline
        """
        preprocessor, _ = self.serializer.load_model(path)
        return preprocessor


class FeatureSelectionPersistence:
    """
    Handles persistence of feature selection results.
    
    Saves selected feature indices and rankings per fold.
    """
    
    def save_fold_features(
        self,
        path: str,
        selected_features: np.ndarray,
        feature_rankings: Optional[Dict[str, np.ndarray]] = None,
        fold: Optional[int] = None
    ) -> None:
        """
        Save feature selection results for a fold.
        
        Args:
            path: Path to save results
            selected_features: Array of selected feature indices
            feature_rankings: Dictionary of method rankings (optional)
            fold: Fold number
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        results = {
            'fold': fold,
            'selected_features': selected_features.tolist(),
            'n_features': len(selected_features),
            'timestamp': datetime.now().isoformat()
        }
        
        if feature_rankings is not None:
            results['feature_rankings'] = {
                method: ranking.tolist()
                for method, ranking in feature_rankings.items()
            }
        
        with open(path, 'w') as f:
            json.dump(results, f, indent=2)
    
    def load_fold_features(self, path: str) -> Dict[str, Any]:
        """
        Load feature selection results for a fold.
        
        Args:
            path: Path to results file
            
        Returns:
            Dictionary containing feature selection results
            
        Raises:
            FileNotFoundError: If results file doesn't exist
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Feature selection file not found: {path}")
        
        with open(path, 'r') as f:
            results = json.load(f)
        
        # Convert lists back to numpy arrays
        results['selected_features'] = np.array(results['selected_features'])
        if 'feature_rankings' in results:
            results['feature_rankings'] = {
                method: np.array(ranking)
                for method, ranking in results['feature_rankings'].items()
            }
        
        return results
    
    def save_feature_summary(
        self,
        path: str,
        all_fold_features: List[np.ndarray],
        feature_names: Optional[List[str]] = None
    ) -> None:
        """
        Save summary of feature selection across all folds.
        
        Args:
            path: Path to save summary
            all_fold_features: List of selected features per fold
            feature_names: Optional list of feature names
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        # Calculate feature selection frequency
        n_folds = len(all_fold_features)
        all_features = np.concatenate(all_fold_features)
        unique_features, counts = np.unique(all_features, return_counts=True)
        
        # Create frequency dictionary
        feature_frequency = {
            int(feat): int(count) for feat, count in zip(unique_features, counts)
        }
        
        summary = {
            'n_folds': n_folds,
            'feature_frequency': feature_frequency,
            'features_selected_in_all_folds': [
                int(feat) for feat in unique_features[counts == n_folds]
            ],
            'timestamp': datetime.now().isoformat()
        }
        
        if feature_names is not None:
            summary['feature_names'] = feature_names
        
        with open(path, 'w') as f:
            json.dump(summary, f, indent=2)
    
    def load_feature_summary(self, path: str) -> Dict[str, Any]:
        """
        Load feature selection summary.
        
        Args:
            path: Path to summary file
            
        Returns:
            Dictionary containing feature selection summary
            
        Raises:
            FileNotFoundError: If summary file doesn't exist
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Feature summary file not found: {path}")
        
        with open(path, 'r') as f:
            return json.load(f)


class PredictionsPersistence:
    """
    Handles persistence of predictions (OOF, test, etc.).
    
    Saves prediction arrays with metadata.
    """
    
    def save_predictions(
        self,
        path: str,
        predictions: np.ndarray,
        prediction_type: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """
        Save predictions to disk.
        
        Args:
            path: Path to save predictions
            predictions: Prediction array
            prediction_type: Type of predictions ('oof', 'test', etc.)
            metadata: Optional metadata dictionary
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        # Save predictions as numpy array
        np.save(path, predictions)
        
        # Save metadata as JSON
        metadata_path = path.with_suffix('.json')
        meta = {
            'prediction_type': prediction_type,
            'shape': predictions.shape,
            'dtype': str(predictions.dtype),
            'timestamp': datetime.now().isoformat()
        }
        if metadata:
            meta.update(metadata)
        
        with open(metadata_path, 'w') as f:
            json.dump(meta, f, indent=2)
    
    def load_predictions(self, path: str) -> tuple[np.ndarray, Dict[str, Any]]:
        """
        Load predictions from disk.
        
        Args:
            path: Path to predictions file
            
        Returns:
            Tuple of (predictions, metadata)
            
        Raises:
            FileNotFoundError: If predictions file doesn't exist
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Predictions file not found: {path}")
        
        # Load predictions
        predictions = np.load(path)
        
        # Load metadata if available
        metadata_path = path.with_suffix('.json')
        metadata = {}
        if metadata_path.exists():
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
        
        return predictions, metadata


class ExperimentPersistence:
    """
    High-level interface for persisting all experiment artifacts.
    
    Combines all persistence utilities for convenient saving/loading.
    """
    
    def __init__(self, base_dir: str, attack_type: str):
        """
        Initialize experiment persistence.
        
        Args:
            base_dir: Base output directory
            attack_type: Attack type being trained
        """
        self.dir_manager = ResultsDirectoryManager(base_dir, attack_type)
        self.model_serializer = ModelSerializer(use_joblib=True)
        self.preprocessor_persistence = PreprocessorPersistence(self.model_serializer)
        self.feature_persistence = FeatureSelectionPersistence()
        self.predictions_persistence = PredictionsPersistence()
        
        # Create directories
        self.dir_manager.create_directories()
    
    def save_fold_artifacts(
        self,
        fold: int,
        model: Any,
        model_name: str,
        preprocessor: Any,
        selected_features: np.ndarray,
        best_params: Optional[Dict[str, Any]] = None
    ) -> None:
        """
        Save all artifacts for a single fold.
        
        Args:
            fold: Fold number
            model: Trained model
            model_name: Name of the model
            preprocessor: Fitted preprocessor
            selected_features: Selected feature indices
            best_params: Best hyperparameters (optional)
        """
        # Save model
        model_path = self.dir_manager.get_model_path(model_name, fold)
        metadata = {'fold': fold, 'model_name': model_name}
        if best_params:
            metadata['best_params'] = best_params
        self.model_serializer.save_model(model, model_path, metadata)
        
        # Save preprocessor
        preprocessor_path = self.dir_manager.get_preprocessor_path(fold)
        self.preprocessor_persistence.save_preprocessor(preprocessor, preprocessor_path, fold)
        
        # Save feature selection
        features_path = self.dir_manager.get_feature_selection_path(fold)
        self.feature_persistence.save_fold_features(features_path, selected_features, fold=fold)
    
    def save_final_artifacts(
        self,
        ensemble: Any,
        oof_predictions: np.ndarray,
        cv_results: Dict[str, Any]
    ) -> None:
        """
        Save final training artifacts.
        
        Args:
            ensemble: Trained ensemble model
            oof_predictions: Out-of-fold predictions
            cv_results: Cross-validation results
        """
        # Save ensemble
        ensemble_path = self.dir_manager.models_dir / 'ensemble.pkl'
        self.model_serializer.save_model(ensemble, ensemble_path, {'type': 'stacked_ensemble'})
        
        # Save OOF predictions
        oof_path = self.dir_manager.get_predictions_path('oof')
        self.predictions_persistence.save_predictions(
            oof_path, oof_predictions, 'oof', {'n_models': oof_predictions.shape[1]}
        )
        
        # Save CV results
        cv_results_path = self.dir_manager.get_report_path('cv_results')
        with open(cv_results_path, 'w') as f:
            json.dump(cv_results, f, indent=2)
    
    def load_ensemble(self) -> Any:
        """
        Load trained ensemble model.
        
        Returns:
            Loaded ensemble model
        """
        ensemble_path = self.dir_manager.models_dir / 'ensemble.pkl'
        ensemble, _ = self.model_serializer.load_model(ensemble_path)
        return ensemble
    
    def get_directory_manager(self) -> ResultsDirectoryManager:
        """Get the directory manager."""
        return self.dir_manager
