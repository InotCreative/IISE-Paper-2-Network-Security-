"""
Base model definitions and hyperparameter grids for attack specialist detection.

This module defines the base classifiers and their hyperparameter search spaces
for the ensemble learning system.
"""

from typing import Dict, Any, List, Tuple
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import make_scorer, f1_score
from sklearn.ensemble import (
    ExtraTreesClassifier,
    RandomForestClassifier,
    GradientBoostingClassifier
)
from xgboost import XGBClassifier
from catboost import CatBoostClassifier


class SklearnCatBoostClassifier(BaseEstimator, ClassifierMixin):
    """Sklearn-compatible wrapper for CatBoostClassifier."""
    
    def __init__(self, iterations=100, depth=6, learning_rate=0.1, 
                 l2_leaf_reg=3, random_state=42, verbose=0):
        self.iterations = iterations
        self.depth = depth
        self.learning_rate = learning_rate
        self.l2_leaf_reg = l2_leaf_reg
        self.random_state = random_state
        self.verbose = verbose
        
    def fit(self, X, y):
        self._model = CatBoostClassifier(
            iterations=self.iterations,
            depth=self.depth,
            learning_rate=self.learning_rate,
            l2_leaf_reg=self.l2_leaf_reg,
            random_state=self.random_state,
            verbose=self.verbose,
            allow_writing_files=False
        )
        self._model.fit(X, y)
        self.classes_ = self._model.classes_
        return self
        
    def predict(self, X):
        return self._model.predict(X)
        
    def predict_proba(self, X):
        return self._model.predict_proba(X)


def get_base_models() -> Dict[str, Any]:
    """
    Get base model instances with default parameters.
    
    Returns:
        Dictionary mapping model names to instantiated classifiers
    """
    models = {
        'xgboost': XGBClassifier(
            random_state=42,
            eval_metric='logloss'
        ),
        'extra_trees': ExtraTreesClassifier(
            random_state=42,
            n_jobs=-1
        ),
        'random_forest': RandomForestClassifier(
            random_state=42,
            n_jobs=-1
        ),
        'catboost': SklearnCatBoostClassifier(
            random_state=42,
            verbose=0
        ),
        'gradient_boosting': GradientBoostingClassifier(
            random_state=42
        )
    }
    return models


def get_hyperparameter_grids() -> Dict[str, Dict[str, List[Any]]]:
    """
    Get hyperparameter grids for each base model.
    
    Returns:
        Dictionary mapping model names to their hyperparameter grids
    """
    grids = {
        'xgboost': {
            'n_estimators': [100, 200],
            'max_depth': [3, 5, 7],
            'learning_rate': [0.01, 0.1, 0.3],
            'subsample': [0.8, 1.0],
            'colsample_bytree': [0.8, 1.0]
        },
        'extra_trees': {
            'n_estimators': [100, 200, 300],
            'max_depth': [10, 20, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'max_features': ['sqrt', 'log2']
        },
        'random_forest': {
            'n_estimators': [100, 200, 300],
            'max_depth': [10, 20, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'max_features': ['sqrt', 'log2']
        },
        'catboost': {
            'iterations': [100, 200],
            'depth': [4, 6, 8],
            'learning_rate': [0.01, 0.1, 0.3],
            'l2_leaf_reg': [1, 3, 5]
        },
        'gradient_boosting': {
            'n_estimators': [100, 200],
            'max_depth': [3, 5, 7],
            'learning_rate': [0.01, 0.1, 0.3],
            'subsample': [0.8, 1.0],
            'min_samples_split': [2, 5],
            'min_samples_leaf': [1, 2]
        }
    }
    return grids


def get_model_and_grid(model_name: str) -> Tuple[Any, Dict[str, List[Any]]]:
    """
    Get a specific model instance and its hyperparameter grid.
    
    Args:
        model_name: Name of the model ('xgboost', 'extra_trees', etc.)
        
    Returns:
        Tuple of (model_instance, hyperparameter_grid)
        
    Raises:
        ValueError: If model_name is not recognized
    """
    models = get_base_models()
    grids = get_hyperparameter_grids()
    
    if model_name not in models:
        raise ValueError(
            f"Unknown model: {model_name}. "
            f"Available models: {list(models.keys())}"
        )
    
    return models[model_name], grids[model_name]


class FoldIsolatedGridSearchCV:
    """
    Wrapper for GridSearchCV that maintains fold isolation.
    
    This class ensures that hyperparameter tuning occurs inside each fold's
    training data, preventing validation folds from being used for hyperparameter
    selection. Best hyperparameters are stored per fold for reproducibility.
    """
    
    def __init__(
        self,
        model_name: str,
        cv: int = 5,
        scoring: str = 'f1',
        n_jobs: int = -1
    ):
        """
        Initialize the fold-isolated grid search wrapper.
        
        Args:
            model_name: Name of the model to tune
            cv: Number of cross-validation folds for inner grid search
            scoring: Scoring metric for hyperparameter selection
            n_jobs: Number of parallel jobs (-1 for all cores)
        """
        self.model_name = model_name
        self.cv = cv
        # Use make_scorer with zero_division=0 to suppress warnings
        # when a model predicts all one class during inner CV
        if scoring == 'f1':
            self.scoring = make_scorer(f1_score, zero_division=0)
        else:
            self.scoring = scoring
        self.n_jobs = n_jobs
        self.best_params_per_fold_ = {}
        self.best_scores_per_fold_ = {}
        
    def fit_fold(
        self,
        X_train_fold: Any,
        y_train_fold: Any,
        fold_idx: int
    ) -> Any:
        """
        Fit GridSearchCV on a single fold's training data.
        
        This method runs hyperparameter tuning using only the training data
        from the current fold, ensuring validation data is never used for
        hyperparameter selection.
        
        Args:
            X_train_fold: Training features for this fold
            y_train_fold: Training labels for this fold
            fold_idx: Index of the current fold
            
        Returns:
            Best estimator fitted on the fold's training data
        """
        from sklearn.model_selection import GridSearchCV
        
        # Get base model and hyperparameter grid
        base_model, param_grid = get_model_and_grid(self.model_name)
        
        # Create GridSearchCV instance
        grid_search = GridSearchCV(
            estimator=base_model,
            param_grid=param_grid,
            cv=self.cv,
            scoring=self.scoring,
            n_jobs=self.n_jobs,
            refit=True
        )
        
        # Fit on fold's training data only
        grid_search.fit(X_train_fold, y_train_fold)
        
        # Store best parameters and score for this fold
        self.best_params_per_fold_[fold_idx] = grid_search.best_params_
        self.best_scores_per_fold_[fold_idx] = grid_search.best_score_
        
        # Return the best estimator
        return grid_search.best_estimator_
    
    def get_best_params(self, fold_idx: int) -> Dict[str, Any]:
        """
        Get the best hyperparameters for a specific fold.
        
        Args:
            fold_idx: Index of the fold
            
        Returns:
            Dictionary of best hyperparameters for the fold
        """
        return self.best_params_per_fold_.get(fold_idx, {})
    
    def get_best_score(self, fold_idx: int) -> float:
        """
        Get the best cross-validation score for a specific fold.
        
        Args:
            fold_idx: Index of the fold
            
        Returns:
            Best CV score for the fold
        """
        return self.best_scores_per_fold_.get(fold_idx, 0.0)
    
    def get_all_best_params(self) -> Dict[int, Dict[str, Any]]:
        """
        Get best hyperparameters for all folds.
        
        Returns:
            Dictionary mapping fold indices to best hyperparameters
        """
        return self.best_params_per_fold_.copy()
    
    def get_all_best_scores(self) -> Dict[int, float]:
        """
        Get best cross-validation scores for all folds.
        
        Returns:
            Dictionary mapping fold indices to best CV scores
        """
        return self.best_scores_per_fold_.copy()
