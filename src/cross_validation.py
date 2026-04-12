"""
Stratified cross-validation orchestrator with out-of-fold predictions.

This module implements the complete fold processing pipeline:
preprocess → feature select → SMOTE → train → predict

All operations maintain strict data isolation to prevent leakage.
"""

import numpy as np
from typing import Dict, Any, List, Tuple, Optional
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score as sklearn_f1_score

from .preprocessing import PreprocessingPipeline
from .feature_selection import FoldAwareFeatureSelector
from .smote_handler import FoldAwareSMOTE
from .models import FoldIsolatedGridSearchCV


class CrossValidationOrchestrator:
    """
    Orchestrates stratified 10-fold cross-validation with out-of-fold predictions.
    
    This class manages the complete fold processing pipeline while maintaining
    strict data isolation. Each fold follows the sequence:
    1. Fit preprocessing on fold training data
    2. Transform fold training and validation data
    3. Perform feature selection on fold training data
    4. Apply SMOTE to fold training data (if needed)
    5. Train model on processed fold training data
    6. Generate predictions on fold validation data
    
    Out-of-fold predictions are stored for every training sample.
    """
    
    def __init__(
        self,
        model_name: str,
        n_splits: int = 10,
        n_features: Optional[int] = 20,
        smote_threshold: float = 20.0,
        random_state: int = 42,
        categorical_columns: Optional[list] = None,
        feature_candidates: Optional[List[int]] = None
    ):
        """
        Initialize the cross-validation orchestrator.
        
        Args:
            model_name: Name of the model to train ('xgboost', 'random_forest', etc.)
            n_splits: Number of CV folds (default: 10)
            n_features: Number of features to select per fold. If None and
                        feature_candidates is provided, k is determined per fold.
            smote_threshold: Imbalance ratio threshold for SMOTE application
            random_state: Random seed for reproducibility
            categorical_columns: List of categorical column names for preprocessing
            feature_candidates: List of candidate k values for per-fold k-search.
                                Only used when n_features is None.
        """
        self.model_name = model_name
        self.n_splits = n_splits
        self.n_features = n_features
        self.smote_threshold = smote_threshold
        self.random_state = random_state
        self.categorical_columns = categorical_columns or []
        self.feature_candidates = feature_candidates
        self.auto_k = (n_features is None and feature_candidates is not None)
        
        # Initialize components
        self.cv_splitter = StratifiedKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=random_state
        )
        self.feature_selector = FoldAwareFeatureSelector(
            n_features=n_features or 20,  # placeholder if auto_k
            random_state=random_state
        )
        self.smote_handler = FoldAwareSMOTE(
            imbalance_threshold=smote_threshold,
            random_state=random_state
        )
        self.grid_search = FoldIsolatedGridSearchCV(
            model_name=model_name,
            cv=5,
            scoring='f1'
        )
        
        # Storage for results
        self.oof_predictions = None
        self.oof_indices = None
        self.fold_models = {}
        self.fold_preprocessors = {}
        self.fold_metrics = {}
        
    def _determine_fold_k(
        self,
        fold_idx: int,
        X_train_np: np.ndarray,
        y_train_fold: np.ndarray
    ) -> int:
        """
        Determine optimal feature count k for this fold using only its training data.
        
        Uses an 80/20 holdout within the fold's training data, tries each candidate k,
        and picks the best with a 0.5% diminishing-returns threshold.
        
        Args:
            fold_idx: Index of the current fold
            X_train_np: Preprocessed training features for this fold
            y_train_fold: Training labels for this fold
            
        Returns:
            Optimal k for this fold
        """
        IMPROVEMENT_THRESHOLD = 0.005  # 0.5%
        
        # Inner 80/20 split for k-search
        X_inner_train, X_inner_val, y_inner_train, y_inner_val = train_test_split(
            X_train_np, y_train_fold,
            test_size=0.2,
            random_state=self.random_state + fold_idx,
            stratify=y_train_fold
        )
        
        best_k = self.feature_candidates[0]
        best_f1 = 0.0
        
        for k in self.feature_candidates:
            if k > X_inner_train.shape[1]:
                continue
            
            # Select k features using consensus on inner training data
            temp_selector = FoldAwareFeatureSelector(
                n_features=k,
                random_state=self.random_state + fold_idx
            )
            temp_selector.fit_fold(0, X_inner_train, y_inner_train)
            X_train_sel = temp_selector.transform_fold(0, X_inner_train)
            X_val_sel = temp_selector.transform_fold(0, X_inner_val)
            
            # Train RF and evaluate using F1 (consistent scoring)
            clf = RandomForestClassifier(
                n_estimators=100,
                random_state=self.random_state,
                n_jobs=-1
            )
            clf.fit(X_train_sel, y_inner_train)
            val_f1 = sklearn_f1_score(y_inner_val, clf.predict(X_val_sel), zero_division=0)
            
            # Diminishing returns check
            improvement = val_f1 - best_f1
            if improvement > IMPROVEMENT_THRESHOLD:
                best_f1 = val_f1
                best_k = k
            elif improvement > 0 and improvement <= IMPROVEMENT_THRESHOLD:
                pass  # diminishing returns, keep current best_k
        
        print(f"    Fold {fold_idx}: optimal k={best_k} (val_f1={best_f1:.4f})")
        return best_k
    
    def _process_fold(
        self,
        fold_idx: int,
        X_train_fold: np.ndarray,
        y_train_fold: np.ndarray,
        X_val_fold: np.ndarray,
        y_val_fold: np.ndarray,
        train_indices: np.ndarray,
        val_indices: np.ndarray
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Process a single fold through the complete pipeline.
        
        Args:
            fold_idx: Index of the current fold
            X_train_fold: Training features for this fold
            y_train_fold: Training labels for this fold
            X_val_fold: Validation features for this fold
            y_val_fold: Validation labels for this fold
            train_indices: Original indices of training samples
            val_indices: Original indices of validation samples
            
        Returns:
            Tuple of (validation_predictions, fold_info_dict)
        """
        fold_info = {
            'fold_idx': fold_idx,
            'train_size': len(y_train_fold),
            'val_size': len(y_val_fold)
        }
        
        # Step 1: Preprocessing (fit on training, transform both)
        preprocessor = PreprocessingPipeline()
        X_train_processed = preprocessor.fit_transform(
            X_train_fold,
            categorical_columns=self.categorical_columns
        )
        X_val_processed = preprocessor.transform(X_val_fold)
        
        # Store preprocessor for this fold
        self.fold_preprocessors[fold_idx] = preprocessor
        
        # Convert to numpy arrays for feature selection
        X_train_np = X_train_processed.values if hasattr(X_train_processed, 'values') else X_train_processed
        X_val_np = X_val_processed.values if hasattr(X_val_processed, 'values') else X_val_processed
        
        # Step 2a: Determine optimal k for this fold (if auto_k)
        fold_k = None
        if self.auto_k:
            fold_k = self._determine_fold_k(fold_idx, X_train_np, y_train_fold)
            fold_info['fold_optimal_k'] = fold_k
        
        # Step 2b: Feature selection (fit on training, transform both)
        selected_features = self.feature_selector.fit_fold(
            fold_idx,
            X_train_np,
            y_train_fold,
            n_features_override=fold_k
        )
        X_train_selected = self.feature_selector.transform_fold(fold_idx, X_train_np)
        X_val_selected = self.feature_selector.transform_fold(fold_idx, X_val_np)
        
        fold_info['n_features_selected'] = len(selected_features)
        fold_info['selected_features'] = selected_features
        
        # Step 3: SMOTE (apply only to training data)
        X_train_resampled, y_train_resampled = self.smote_handler.apply_to_fold(
            fold_idx,
            X_train_selected,
            y_train_fold
        )
        
        smote_info = self.smote_handler.get_fold_info(fold_idx)
        fold_info['smote_applied'] = smote_info['smote_applied']
        fold_info['imbalance_ratio'] = smote_info['imbalance_ratio']
        fold_info['samples_after_smote'] = smote_info['resampled_samples']
        
        # Step 4: Model training with hyperparameter tuning
        best_model = self.grid_search.fit_fold(
            X_train_resampled,
            y_train_resampled,
            fold_idx
        )
        
        # Store model for this fold
        self.fold_models[fold_idx] = best_model
        
        fold_info['best_params'] = self.grid_search.get_best_params(fold_idx)
        fold_info['best_cv_score'] = self.grid_search.get_best_score(fold_idx)
        
        # Step 5: Generate predictions on validation data
        val_predictions = best_model.predict(X_val_selected)
        val_predictions_proba = best_model.predict_proba(X_val_selected)[:, 1]
        
        # Calculate validation metrics
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
        
        fold_info['val_accuracy'] = accuracy_score(y_val_fold, val_predictions)
        fold_info['val_precision'] = precision_score(y_val_fold, val_predictions, zero_division=0)
        fold_info['val_recall'] = recall_score(y_val_fold, val_predictions, zero_division=0)
        fold_info['val_f1'] = f1_score(y_val_fold, val_predictions, zero_division=0)
        
        return val_predictions_proba, fold_info
    
    def run_cross_validation(
        self,
        X: np.ndarray,
        y: np.ndarray
    ) -> Dict[str, Any]:
        """
        Run stratified cross-validation and generate out-of-fold predictions.
        
        This method processes all folds sequentially, maintaining strict data
        isolation. Out-of-fold predictions are stored for every training sample.
        
        Args:
            X: Full training feature matrix
            y: Full training labels
            
        Returns:
            Dictionary containing:
                - 'oof_predictions': Out-of-fold predictions for all samples
                - 'oof_indices': Indices corresponding to OOF predictions
                - 'fold_metrics': Metrics for each fold
                - 'mean_metrics': Average metrics across folds
                - 'std_metrics': Standard deviation of metrics across folds
        """
        n_samples = len(y)
        self.oof_predictions = np.zeros(n_samples)
        self.oof_indices = np.zeros(n_samples, dtype=int)
        
        fold_accuracies = []
        fold_precisions = []
        fold_recalls = []
        fold_f1s = []
        
        # Process each fold
        for fold_idx, (train_idx, val_idx) in enumerate(self.cv_splitter.split(X, y)):
            print(f"\nProcessing fold {fold_idx + 1}/{self.n_splits}...")
            
            # Split data for this fold
            # Handle both DataFrame and ndarray
            if hasattr(X, 'iloc'):
                X_train_fold = X.iloc[train_idx]
                X_val_fold = X.iloc[val_idx]
            else:
                X_train_fold = X[train_idx]
                X_val_fold = X[val_idx]
            
            # Use iloc for positional indexing (works for both Series and ndarray)
            if hasattr(y, 'iloc'):
                y_train_fold = y.iloc[train_idx]
                y_val_fold = y.iloc[val_idx]
            else:
                y_train_fold = y[train_idx]
                y_val_fold = y[val_idx]
            
            # Process fold through complete pipeline
            val_predictions, fold_info = self._process_fold(
                fold_idx,
                X_train_fold,
                y_train_fold,
                X_val_fold,
                y_val_fold,
                train_idx,
                val_idx
            )
            
            # Store out-of-fold predictions
            self.oof_predictions[val_idx] = val_predictions
            self.oof_indices[val_idx] = val_idx
            
            # Store fold metrics
            self.fold_metrics[fold_idx] = fold_info
            
            # Collect metrics for aggregation
            fold_accuracies.append(fold_info['val_accuracy'])
            fold_precisions.append(fold_info['val_precision'])
            fold_recalls.append(fold_info['val_recall'])
            fold_f1s.append(fold_info['val_f1'])
            
            print(f"Fold {fold_idx + 1} - Accuracy: {fold_info['val_accuracy']:.4f}, "
                  f"F1: {fold_info['val_f1']:.4f}, "
                  f"SMOTE: {fold_info['smote_applied']}")
            print(f"  Best params: {fold_info['best_params']}")
        
        # Calculate aggregate metrics
        results = {
            'oof_predictions': self.oof_predictions,
            'oof_indices': self.oof_indices,
            'fold_metrics': self.fold_metrics,
            'mean_metrics': {
                'accuracy': np.mean(fold_accuracies),
                'precision': np.mean(fold_precisions),
                'recall': np.mean(fold_recalls),
                'f1': np.mean(fold_f1s)
            },
            'std_metrics': {
                'accuracy': np.std(fold_accuracies),
                'precision': np.std(fold_precisions),
                'recall': np.std(fold_recalls),
                'f1': np.std(fold_f1s)
            }
        }
        
        print(f"\n{'='*60}")
        print(f"Cross-Validation Results for {self.model_name}")
        print(f"{'='*60}")
        print(f"Mean Accuracy: {results['mean_metrics']['accuracy']:.4f} "
              f"(±{results['std_metrics']['accuracy']:.4f})")
        print(f"Mean Precision: {results['mean_metrics']['precision']:.4f} "
              f"(±{results['std_metrics']['precision']:.4f})")
        print(f"Mean Recall: {results['mean_metrics']['recall']:.4f} "
              f"(±{results['std_metrics']['recall']:.4f})")
        print(f"Mean F1: {results['mean_metrics']['f1']:.4f} "
              f"(±{results['std_metrics']['f1']:.4f})")
        print(f"{'='*60}\n")
        
        return results
    
    def get_oof_predictions(self) -> Optional[np.ndarray]:
        """
        Get out-of-fold predictions for all training samples.
        
        Returns:
            Array of OOF predictions, or None if CV has not been run
        """
        return self.oof_predictions
    
    def get_fold_model(self, fold_idx: int) -> Optional[Any]:
        """
        Get the trained model for a specific fold.
        
        Args:
            fold_idx: Index of the fold
            
        Returns:
            Trained model for the fold, or None if not available
        """
        return self.fold_models.get(fold_idx)
    
    def get_fold_preprocessor(self, fold_idx: int) -> Optional[PreprocessingPipeline]:
        """
        Get the fitted preprocessor for a specific fold.
        
        Args:
            fold_idx: Index of the fold
            
        Returns:
            Fitted preprocessor for the fold, or None if not available
        """
        return self.fold_preprocessors.get(fold_idx)
    
    def get_fold_metrics(self, fold_idx: int) -> Optional[Dict[str, Any]]:
        """
        Get metrics for a specific fold.
        
        Args:
            fold_idx: Index of the fold
            
        Returns:
            Dictionary of fold metrics, or None if not available
        """
        return self.fold_metrics.get(fold_idx)
    
    def get_all_fold_metrics(self) -> Dict[int, Dict[str, Any]]:
        """
        Get metrics for all folds.
        
        Returns:
            Dictionary mapping fold indices to fold metrics
        """
        return self.fold_metrics.copy()
