"""
Configuration management module for attack specialist detection.

This module provides centralized configuration management with support for:
- YAML/JSON configuration files
- Random seed management for reproducibility
- Logging configuration for experiment tracking
- Default hyperparameters and settings
"""

import json
import yaml
import logging
from pathlib import Path
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, asdict, field


@dataclass
class PreprocessingConfig:
    """Configuration for preprocessing pipeline."""
    n_neighbors: int = 5  # KNN imputer neighbors
    handle_unknown: str = 'use_encoded_value'  # How to handle unseen categories
    unknown_value: int = -1  # Value for unseen categories
    

@dataclass
class FeatureSelectionConfig:
    """Configuration for feature selection."""
    n_features: int = 20  # Number of features to select
    methods: List[str] = field(default_factory=lambda: [
        'anova', 'mutual_info', 'rfe_rf', 'rfe_sgd'
    ])
    internal_val_size: float = 0.2  # Internal validation split size


@dataclass
class SMOTEConfig:
    """Configuration for SMOTE class imbalance handling."""
    imbalance_threshold: float = 20.0  # Ratio threshold for applying SMOTE
    k_neighbors: int = 5  # Number of neighbors for SMOTE
    

@dataclass
class CrossValidationConfig:
    """Configuration for cross-validation."""
    n_splits: int = 10  # Number of CV folds
    shuffle: bool = True  # Whether to shuffle before splitting
    

@dataclass
class ModelConfig:
    """Configuration for base models."""
    models: List[str] = field(default_factory=lambda: [
        'xgboost', 'extra_trees', 'random_forest', 'catboost', 'gradient_boosting'
    ])
    hyperparameter_tuning: bool = True  # Whether to perform grid search
    cv_folds_for_tuning: int = 3  # CV folds for hyperparameter tuning
    

@dataclass
class EnsembleConfig:
    """Configuration for ensemble learning."""
    meta_learner: str = 'logistic_regression'  # Meta-learner type
    meta_learner_max_iter: int = 1000  # Max iterations for meta-learner
    

@dataclass
class LoggingConfig:
    """Configuration for logging."""
    level: str = 'INFO'  # Logging level
    format: str = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    log_to_file: bool = True  # Whether to log to file
    log_file: str = 'training.log'  # Log file name
    

@dataclass
class ExperimentConfig:
    """Complete experiment configuration."""
    # Experiment metadata
    experiment_name: str = 'attack_specialist'
    attack_type: str = 'DoS'
    
    # Random seed for reproducibility
    random_state: int = 42
    
    # Data paths
    train_path: str = 'data/train.csv'
    test_path: str = 'data/test.csv'
    label_column: str = 'attack_cat'
    
    # Output configuration
    output_dir: str = 'results'
    save_models: bool = True
    save_predictions: bool = True
    save_feature_selection: bool = True
    
    # Component configurations
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    feature_selection: FeatureSelectionConfig = field(default_factory=FeatureSelectionConfig)
    smote: SMOTEConfig = field(default_factory=SMOTEConfig)
    cross_validation: CrossValidationConfig = field(default_factory=CrossValidationConfig)
    models: ModelConfig = field(default_factory=ModelConfig)
    ensemble: EnsembleConfig = field(default_factory=EnsembleConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return asdict(self)
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'ExperimentConfig':
        """Create configuration from dictionary."""
        # Extract nested configs
        preprocessing = PreprocessingConfig(**config_dict.get('preprocessing', {}))
        feature_selection = FeatureSelectionConfig(**config_dict.get('feature_selection', {}))
        smote = SMOTEConfig(**config_dict.get('smote', {}))
        cross_validation = CrossValidationConfig(**config_dict.get('cross_validation', {}))
        models = ModelConfig(**config_dict.get('models', {}))
        ensemble = EnsembleConfig(**config_dict.get('ensemble', {}))
        logging_config = LoggingConfig(**config_dict.get('logging', {}))
        
        # Create main config
        return cls(
            experiment_name=config_dict.get('experiment_name', 'attack_specialist'),
            attack_type=config_dict.get('attack_type', 'DoS'),
            random_state=config_dict.get('random_state', 42),
            train_path=config_dict.get('train_path', 'data/train.csv'),
            test_path=config_dict.get('test_path', 'data/test.csv'),
            label_column=config_dict.get('label_column', 'attack_cat'),
            output_dir=config_dict.get('output_dir', 'results'),
            save_models=config_dict.get('save_models', True),
            save_predictions=config_dict.get('save_predictions', True),
            save_feature_selection=config_dict.get('save_feature_selection', True),
            preprocessing=preprocessing,
            feature_selection=feature_selection,
            smote=smote,
            cross_validation=cross_validation,
            models=models,
            ensemble=ensemble,
            logging=logging_config
        )
    
    def save_yaml(self, path: str) -> None:
        """
        Save configuration to YAML file.
        
        Args:
            path: Path to save YAML file
        """
        config_dict = self.to_dict()
        with open(path, 'w') as f:
            yaml.dump(config_dict, f, default_flow_style=False, sort_keys=False)
    
    def save_json(self, path: str) -> None:
        """
        Save configuration to JSON file.
        
        Args:
            path: Path to save JSON file
        """
        config_dict = self.to_dict()
        with open(path, 'w') as f:
            json.dump(config_dict, f, indent=2)
    
    @classmethod
    def load_yaml(cls, path: str) -> 'ExperimentConfig':
        """
        Load configuration from YAML file.
        
        Args:
            path: Path to YAML file
            
        Returns:
            ExperimentConfig instance
        """
        with open(path, 'r') as f:
            config_dict = yaml.safe_load(f)
        return cls.from_dict(config_dict)
    
    @classmethod
    def load_json(cls, path: str) -> 'ExperimentConfig':
        """
        Load configuration from JSON file.
        
        Args:
            path: Path to JSON file
            
        Returns:
            ExperimentConfig instance
        """
        with open(path, 'r') as f:
            config_dict = json.load(f)
        return cls.from_dict(config_dict)


class RandomSeedManager:
    """
    Manages random seeds for reproducibility across all components.
    
    This class ensures that all random number generators (numpy, sklearn, etc.)
    are seeded consistently for reproducible experiments.
    """
    
    def __init__(self, seed: int = 42):
        """
        Initialize the random seed manager.
        
        Args:
            seed: Master random seed
        """
        self.seed = seed
        self._is_set = False
    
    def set_global_seed(self) -> None:
        """Set random seed for all libraries."""
        import random
        import numpy as np
        
        # Set Python random seed
        random.seed(self.seed)
        
        # Set NumPy random seed
        np.random.seed(self.seed)
        
        # Set environment variable for hash seed (Python 3.3+)
        import os
        os.environ['PYTHONHASHSEED'] = str(self.seed)
        
        self._is_set = True
    
    def get_seed(self) -> int:
        """Get the current seed value."""
        return self.seed
    
    def is_set(self) -> bool:
        """Check if global seed has been set."""
        return self._is_set


class ExperimentLogger:
    """
    Configures logging for experiment tracking.
    
    This class sets up logging to both console and file, with configurable
    log levels and formats.
    """
    
    def __init__(self, config: LoggingConfig, output_dir: Optional[str] = None):
        """
        Initialize the experiment logger.
        
        Args:
            config: Logging configuration
            output_dir: Directory for log files (if log_to_file is True)
        """
        self.config = config
        self.output_dir = output_dir
        self.logger: Optional[logging.Logger] = None
    
    def setup_logging(self, logger_name: str = 'attack_specialist') -> logging.Logger:
        """
        Set up logging configuration.
        
        Args:
            logger_name: Name for the logger
            
        Returns:
            Configured logger instance
        """
        # Create logger
        self.logger = logging.getLogger(logger_name)
        self.logger.setLevel(getattr(logging, self.config.level.upper()))
        
        # Remove existing handlers
        self.logger.handlers.clear()
        
        # Create formatter
        formatter = logging.Formatter(self.config.format)
        
        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(getattr(logging, self.config.level.upper()))
        console_handler.setFormatter(formatter)
        self.logger.addHandler(console_handler)
        
        # File handler (if enabled)
        if self.config.log_to_file and self.output_dir:
            log_dir = Path(self.output_dir) / 'logs'
            log_dir.mkdir(parents=True, exist_ok=True)
            log_file = log_dir / self.config.log_file
            
            file_handler = logging.FileHandler(log_file)
            file_handler.setLevel(getattr(logging, self.config.level.upper()))
            file_handler.setFormatter(formatter)
            self.logger.addHandler(file_handler)
        
        return self.logger
    
    def get_logger(self) -> Optional[logging.Logger]:
        """Get the configured logger."""
        return self.logger


def load_config(config_path: str) -> ExperimentConfig:
    """
    Load configuration from file (auto-detects YAML or JSON).
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        ExperimentConfig instance
        
    Raises:
        ValueError: If file format is not supported
    """
    path = Path(config_path)
    
    if path.suffix in ['.yaml', '.yml']:
        return ExperimentConfig.load_yaml(config_path)
    elif path.suffix == '.json':
        return ExperimentConfig.load_json(config_path)
    else:
        raise ValueError(f"Unsupported config format: {path.suffix}. Use .yaml, .yml, or .json")


def create_default_config(output_path: str, format: str = 'yaml') -> None:
    """
    Create a default configuration file.
    
    Args:
        output_path: Path to save configuration file
        format: Format to use ('yaml' or 'json')
    """
    config = ExperimentConfig()
    
    if format == 'yaml':
        config.save_yaml(output_path)
    elif format == 'json':
        config.save_json(output_path)
    else:
        raise ValueError(f"Unsupported format: {format}. Use 'yaml' or 'json'")
