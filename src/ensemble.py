"""
Stacked ensemble learning module using out-of-fold predictions.

This module implements a leakage-safe stacked ensemble that trains a meta-learner
on out-of-fold predictions from base models. The meta-learner never sees predictions
from models trained on the same samples.
"""

import numpy as np
from typing import Dict, List, Any, Tuple, Optional
from sklearn.linear_model import LogisticRegression

from .cross_validation import CrossValidationOrchestrator
from .preprocessing import PreprocessingPipeline
from .feature_selection import FoldAwareFeatureSelector
from .smote_handler import FoldAwareSMOTE
from .models import get_model_and_grid


class OOFMatrixBuilder:
    """
    Builds out-of-fold prediction matrix from multiple base models.
    
    This class concatenates OOF predictions from each base model into a matrix
    that can be used to train a meta-learner without leakage.
    """
    
    def __init__(self):
        """Initialize the OOF matrix builder."""
        self.oof_matrix: Optional[np.ndarray] = None
        self.model_names: List[str] = []
        self.n_samples: Optional[int] = None
    
    def add_model_predictions(
        self,
        model_name: str,
        oof_predictions: np.ndarray
    ) -> None:
        """
        Add OOF predictions from a base model.
        
        Args:
            model_name: Name of the base model
            oof_predictions: Out-of-fold predictions (1D array of probabilities)
            
        Raises:
            ValueError: If predictions have inconsistent length
        """
        # Ensure predictions are 1D
        if oof_predictions.ndim != 1:
            raise ValueError(f"OOF predictions must be 1D, got shape {oof_predictions.shape}")
        
        # Check consistency
        if self.n_samples is None:
            self.n_samples = len(oof_predictions)
        elif len(oof_predictions) != self.n_samples:
            raise ValueError(
                f"Inconsistent prediction length: expected {self.n_samples}, "
                f"got {len(oof_predictions)}"
            )
        
        # Add to matrix
        if self.oof_matrix is None:
            self.oof_matrix = oof_predictions.reshape(-1, 1)
        else:
            self.oof_matrix = np.column_stack([self.oof_matrix, oof_predictions])
        
        self.model_names.append(model_name)
    
    def get_oof_matrix(self) -> np.ndarray:
        """
        Get the concatenated OOF prediction matrix.
        
        Returns:
            OOF matrix of shape (n_samples, n_models)
            
        Raises:
            ValueError: If no predictions have been added
        """
        if self.oof_matrix is None:
            raise ValueError("No OOF predictions have been added")
        
        return self.oof_matrix
    
    def get_model_names(self) -> List[str]:
        """
        Get the names of models in the OOF matrix.
        
        Returns:
            List of model names in order
        """
        return self.model_names.copy()


class MetaLearner:
    """
    Logistic regression meta-learner trained on OOF predictions.
    
    This class trains a meta-learner exclusively on out-of-fold predictions,
    ensuring it never sees predictions from models trained on the same samples.
    """
    
    def __init__(
        self,
        random_state: int = 42,
        max_iter: int = 1000,
        **kwargs
    ):
        """
        Initialize the meta-learner.
        
        Args:
            random_state: Random seed for reproducibility
            max_iter: Maximum iterations for logistic regression
            **kwargs: Additional arguments for LogisticRegression
        """
        self.random_state = random_state
        self.max_iter = max_iter
        self.kwargs = kwargs
        self.model: Optional[LogisticRegression] = None
        self.is_fitted = False
    
    def fit(
        self,
        oof_matrix: np.ndarray,
        y_true: np.ndarray
    ) -> 'MetaLearner':
        """
        Train the meta-learner on OOF predictions.
        
        Args:
            oof_matrix: Matrix of OOF predictions (n_samples, n_models)
            y_true: True labels for training samples
            
        Returns:
            self
        """
        self.model = LogisticRegression(
            random_state=self.random_state,
            max_iter=self.max_iter,
            **self.kwargs
        )
        self.model.fit(oof_matrix, y_true)
        self.is_fitted = True
        
        return self
    
    def predict(self, base_predictions: np.ndarray) -> np.ndarray:
        """
        Make predictions using the meta-learner.
        
        Args:
            base_predictions: Matrix of base model predictions (n_samples, n_models)
            
        Returns:
            Meta-learner predictions
            
        Raises:
            ValueError: If meta-learner has not been fitted
        """
        if not self.is_fitted:
            raise ValueError("Meta-learner must be fitted before predict")
        
        return self.model.predict(base_predictions)
    
    def predict_proba(self, base_predictions: np.ndarray) -> np.ndarray:
        """
        Make probability predictions using the meta-learner.
        
        Args:
            base_predictions: Matrix of base model predictions (n_samples, n_models)
            
        Returns:
            Meta-learner probability predictions
            
        Raises:
            ValueError: If meta-learner has not been fitted
        """
        if not self.is_fitted:
            raise ValueError("Meta-learner must be fitted before predict_proba")
        
        return self.model.predict_proba(base_predictions)
    
    def get_coefficients(self) -> Optional[np.ndarray]:
        """
        Get the meta-learner coefficients.
        
        Returns:
            Coefficient array, or None if not fitted
        """
        if self.is_fitted:
            return self.model.coef_
        return None




class FullTrainingSetRetrainer:
    """
    Retrains base models on the full training set for inference.
    
    After ensemble training, each base model is retrained once on the full
    training set with consistent preprocessing, feature selection, and SMOTE.
    These retrained models are used for test set inference.
    """
    
    def __init__(
        self,
        n_features: Optional[int] = 20,
        smote_threshold: float = 20.0,
        random_state: int = 42,
        categorical_columns: Optional[List[str]] = None,
        feature_candidates: Optional[List[int]] = None
    ):
        """
        Initialize the retrainer.
        
        Args:
            n_features: Number of features to select. If None and feature_candidates
                        is provided, k is determined on the full training set.
            smote_threshold: Imbalance ratio threshold for SMOTE
            random_state: Random seed for reproducibility
            categorical_columns: List of categorical column names
            feature_candidates: List of candidate k values for k-search.
        """
        self.n_features = n_features
        self.smote_threshold = smote_threshold
        self.random_state = random_state
        self.categorical_columns = categorical_columns or []
        self.feature_candidates = feature_candidates
        self.auto_k = (n_features is None and feature_candidates is not None)
        
        # Storage for retrained components
        self.retrained_models: Dict[str, Any] = {}
        self.preprocessor: Optional[PreprocessingPipeline] = None
        self.feature_selector: Optional[FoldAwareFeatureSelector] = None
        self.selected_features: Optional[np.ndarray] = None
        self.smote_applied: bool = False
        self.determined_k: Optional[int] = None
    
    def retrain_model(
        self,
        model_name: str,
        X_train: np.ndarray,
        y_train: np.ndarray,
        best_params: Optional[Dict[str, Any]] = None
    ) -> Any:
        """
        Retrain a single base model on the full training set.
        
        This method applies the complete pipeline:
        1. Fit preprocessing on full training set
        2. Perform feature selection on full training set
        3. Apply SMOTE if needed
        4. Train model with best hyperparameters
        
        Args:
            model_name: Name of the model to retrain
            X_train: Full training feature matrix
            y_train: Full training labels
            best_params: Best hyperparameters from CV (optional)
            
        Returns:
            Retrained model instance
        """
        # Step 1: Preprocessing (fit on full training set)
        if self.preprocessor is None:
            self.preprocessor = PreprocessingPipeline()
            X_processed = self.preprocessor.fit_transform(
                X_train,
                categorical_columns=self.categorical_columns
            )
        else:
            X_processed = self.preprocessor.transform(X_train)
        
        # Convert to numpy array
        X_np = X_processed.values if hasattr(X_processed, 'values') else X_processed
        
        # Step 2: Feature selection (fit on full training set)
        if self.feature_selector is None:
            # Determine k if auto mode
            k = self.n_features
            if self.auto_k:
                from .optimal_features import OptimalFeatureCounter
                counter = OptimalFeatureCounter(
                    feature_candidates=self.feature_candidates,
                    random_state=self.random_state,
                    categorical_columns=self.categorical_columns
                )
                k = counter.find_optimal_k(X_np, y_train)
                self.determined_k = k
                print(f"  Retrainer determined k={k} on full training set")
            
            self.feature_selector = FoldAwareFeatureSelector(
                n_features=k,
                random_state=self.random_state
            )
            # Use fold_idx=0 for full training set
            self.selected_features = self.feature_selector.fit_fold(0, X_np, y_train)
        
        X_selected = self.feature_selector.transform_fold(0, X_np)
        
        # Step 3: Apply SMOTE if needed
        from .smote_handler import ConditionalSMOTE
        smote_handler = ConditionalSMOTE(
            imbalance_threshold=self.smote_threshold,
            random_state=self.random_state
        )
        X_resampled, y_resampled = smote_handler.fit_resample(X_selected, y_train)
        self.smote_applied = smote_handler.was_smote_applied()
        
        # Step 4: Train model
        base_model, _ = get_model_and_grid(model_name)
        
        # Apply best hyperparameters if provided
        if best_params is not None:
            base_model.set_params(**best_params)
        
        base_model.fit(X_resampled, y_resampled)
        
        # Store retrained model
        self.retrained_models[model_name] = base_model
        
        return base_model
    
    def get_retrained_model(self, model_name: str) -> Optional[Any]:
        """
        Get a retrained model.
        
        Args:
            model_name: Name of the model
            
        Returns:
            Retrained model instance, or None if not available
        """
        return self.retrained_models.get(model_name)
    
    def get_all_retrained_models(self) -> Dict[str, Any]:
        """
        Get all retrained models.
        
        Returns:
            Dictionary mapping model names to retrained instances
        """
        return self.retrained_models.copy()
    
    def get_preprocessor(self) -> Optional[PreprocessingPipeline]:
        """
        Get the fitted preprocessor.
        
        Returns:
            Fitted preprocessor, or None if not available
        """
        return self.preprocessor
    
    def get_selected_features(self) -> Optional[np.ndarray]:
        """
        Get the selected feature indices.
        
        Returns:
            Array of selected feature indices, or None if not available
        """
        return self.selected_features


class StackedEnsemble:
    """
    Complete stacked ensemble system with OOF-based meta-learner.
    
    This class orchestrates the entire ensemble learning process:
    1. Train multiple base models with cross-validation
    2. Collect out-of-fold predictions
    3. Train meta-learner on OOF predictions
    4. Retrain base models on full training set
    5. Make predictions using retrained models and meta-learner
    """
    
    def __init__(
        self,
        model_names: List[str],
        n_splits: int = 10,
        n_features: Optional[int] = 20,
        smote_threshold: float = 20.0,
        random_state: int = 42,
        categorical_columns: Optional[List[str]] = None,
        feature_candidates: Optional[List[int]] = None
    ):
        """
        Initialize the stacked ensemble.
        
        Args:
            model_names: List of base model names to use
            n_splits: Number of CV folds
            n_features: Number of features to select. If None and feature_candidates
                        is provided, k is determined per fold.
            smote_threshold: Imbalance ratio threshold for SMOTE
            random_state: Random seed for reproducibility
            categorical_columns: List of categorical column names
            feature_candidates: List of candidate k values for per-fold k-search.
                                Only used when n_features is None.
        """
        self.model_names = model_names
        self.n_splits = n_splits
        self.n_features = n_features
        self.smote_threshold = smote_threshold
        self.random_state = random_state
        self.categorical_columns = categorical_columns or []
        self.feature_candidates = feature_candidates
        
        # Components
        self.cv_orchestrators: Dict[str, CrossValidationOrchestrator] = {}
        self.oof_builder = OOFMatrixBuilder()
        self.meta_learner = MetaLearner(random_state=random_state)
        self.retrainer = FullTrainingSetRetrainer(
            n_features=n_features,
            smote_threshold=smote_threshold,
            random_state=random_state,
            categorical_columns=categorical_columns,
            feature_candidates=feature_candidates
        )
        
        # Results storage
        self.cv_results: Dict[str, Dict[str, Any]] = {}
        self.is_fitted = False
    
    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray
    ) -> 'StackedEnsemble':
        """
        Train the stacked ensemble.
        
        This method:
        1. Runs cross-validation for each base model
        2. Collects OOF predictions
        3. Trains meta-learner on OOF matrix
        4. Retrains base models on full training set
        
        Args:
            X_train: Full training feature matrix
            y_train: Full training labels
            
        Returns:
            self
        """
        print(f"\n{'='*60}")
        print("Training Stacked Ensemble")
        print(f"{'='*60}")
        print(f"Base models: {', '.join(self.model_names)}")
        print(f"CV folds: {self.n_splits}")
        if self.n_features is not None:
            print(f"Features per fold: {self.n_features} (fixed)")
        else:
            print(f"Features per fold: auto (per-fold k-search)")
        print(f"Scoring: F1")
        print(f"{'='*60}\n")
        
        # Step 1: Run cross-validation for each base model
        for model_name in self.model_names:
            print(f"\n{'='*60}")
            print(f"Training base model: {model_name}")
            print(f"{'='*60}")
            
            orchestrator = CrossValidationOrchestrator(
                model_name=model_name,
                n_splits=self.n_splits,
                n_features=self.n_features,
                smote_threshold=self.smote_threshold,
                random_state=self.random_state,
                categorical_columns=self.categorical_columns,
                feature_candidates=self.feature_candidates
            )
            
            cv_results = orchestrator.run_cross_validation(X_train, y_train)
            
            # Store results
            self.cv_orchestrators[model_name] = orchestrator
            self.cv_results[model_name] = cv_results
            
            # Add OOF predictions to matrix
            oof_predictions = cv_results['oof_predictions']
            self.oof_builder.add_model_predictions(model_name, oof_predictions)
        
        # Step 2: Train meta-learner on OOF matrix
        print(f"\n{'='*60}")
        print("Training Meta-Learner")
        print(f"{'='*60}")
        
        oof_matrix = self.oof_builder.get_oof_matrix()
        print(f"OOF matrix shape: {oof_matrix.shape}")
        
        self.meta_learner.fit(oof_matrix, y_train)
        
        # Calculate meta-learner performance on OOF predictions
        from sklearn.metrics import accuracy_score, f1_score
        meta_predictions = self.meta_learner.predict(oof_matrix)
        meta_accuracy = accuracy_score(y_train, meta_predictions)
        meta_f1 = f1_score(y_train, meta_predictions)
        
        print(f"Meta-learner OOF Accuracy: {meta_accuracy:.4f}")
        print(f"Meta-learner OOF F1: {meta_f1:.4f}")
        print(f"{'='*60}\n")
        
        # Step 3: Retrain base models on full training set
        print(f"\n{'='*60}")
        print("Retraining Base Models on Full Training Set")
        print(f"{'='*60}")
        
        for model_name in self.model_names:
            print(f"Retraining {model_name}...")
            
            # Select the most frequently chosen full hyperparameter configuration
            # across all outer folds. Ties broken by highest mean inner-CV F1.
            orchestrator = self.cv_orchestrators[model_name]
            all_fold_metrics = orchestrator.get_all_fold_metrics()
            
            # Collect (params_tuple, inner_cv_f1) from all folds
            from collections import Counter
            config_records = []  # list of (params_frozen, inner_f1, params_dict)
            for fold_idx, metrics in all_fold_metrics.items():
                params = metrics.get('best_params', None)
                inner_f1 = metrics.get('best_cv_score', 0.0)  # GridSearchCV best_score_
                if params is not None:
                    # Freeze the dict into a hashable tuple for counting
                    frozen = tuple(sorted((k, str(v)) for k, v in params.items()))
                    config_records.append((frozen, inner_f1, params))
            
            if config_records:
                # Count occurrences of each full configuration
                config_counts = Counter(r[0] for r in config_records)
                max_count = config_counts.most_common(1)[0][1]
                
                # Among configs with max count, pick the one with highest mean inner-CV F1
                candidates = [r for r in config_records if config_counts[r[0]] == max_count]
                # Group by config and compute mean F1
                from collections import defaultdict
                config_f1s = defaultdict(list)
                for frozen, f1_val, params_dict in candidates:
                    config_f1s[frozen].append((f1_val, params_dict))
                
                best_config = None
                best_mean_f1 = -1.0
                for frozen, entries in config_f1s.items():
                    mean_f1 = sum(e[0] for e in entries) / len(entries)
                    if mean_f1 > best_mean_f1:
                        best_mean_f1 = mean_f1
                        best_config = entries[0][1]  # original params dict
                
                best_params = best_config
                print(f"  Selected full config (appeared {max_count}x across {len(config_records)} folds)")
            else:
                best_params = None
                print(f"  No tuned params available, using defaults")
            
            self.retrainer.retrain_model(
                model_name,
                X_train,
                y_train,
                best_params=best_params
            )
        
        print(f"{'='*60}\n")
        
        self.is_fitted = True
        return self
    
    def predict(self, X_test: np.ndarray) -> np.ndarray:
        """
        Make predictions on test data using the ensemble.
        
        Args:
            X_test: Test feature matrix
            
        Returns:
            Ensemble predictions
            
        Raises:
            ValueError: If ensemble has not been fitted
        """
        if not self.is_fitted:
            raise ValueError("Ensemble must be fitted before predict")
        
        # Get predictions from all retrained base models
        base_predictions = self._get_base_predictions(X_test)
        
        # Use meta-learner to make final predictions
        return self.meta_learner.predict(base_predictions)
    
    def predict_proba(self, X_test: np.ndarray) -> np.ndarray:
        """
        Make probability predictions on test data using the ensemble.
        
        Args:
            X_test: Test feature matrix
            
        Returns:
            Ensemble probability predictions
            
        Raises:
            ValueError: If ensemble has not been fitted
        """
        if not self.is_fitted:
            raise ValueError("Ensemble must be fitted before predict_proba")
        
        # Get predictions from all retrained base models
        base_predictions = self._get_base_predictions(X_test)
        
        # Use meta-learner to make final probability predictions
        return self.meta_learner.predict_proba(base_predictions)
    
    def _get_base_predictions(self, X: np.ndarray) -> np.ndarray:
        """
        Get predictions from all retrained base models.
        
        Args:
            X: Feature matrix
            
        Returns:
            Matrix of base model predictions (n_samples, n_models)
        """
        # Apply preprocessing
        preprocessor = self.retrainer.get_preprocessor()
        X_processed = preprocessor.transform(X)
        
        # Convert to numpy array
        X_np = X_processed.values if hasattr(X_processed, 'values') else X_processed
        
        # Apply feature selection
        X_selected = self.retrainer.feature_selector.transform_fold(0, X_np)
        
        # Get predictions from each retrained model
        predictions_list = []
        for model_name in self.model_names:
            model = self.retrainer.get_retrained_model(model_name)
            pred_proba = model.predict_proba(X_selected)[:, 1]
            predictions_list.append(pred_proba)
        
        # Stack predictions into matrix
        return np.column_stack(predictions_list)
    
    def get_cv_results(self) -> Dict[str, Dict[str, Any]]:
        """
        Get cross-validation results for all base models.
        
        Returns:
            Dictionary mapping model names to CV results
        """
        return self.cv_results.copy()
    
    def get_oof_matrix(self) -> np.ndarray:
        """
        Get the out-of-fold prediction matrix.
        
        Returns:
            OOF matrix of shape (n_samples, n_models)
        """
        return self.oof_builder.get_oof_matrix()
    
    def get_meta_learner_coefficients(self) -> Optional[np.ndarray]:
        """
        Get the meta-learner coefficients.
        
        Returns:
            Coefficient array, or None if not fitted
        """
        return self.meta_learner.get_coefficients()
