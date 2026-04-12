"""
Fold-aware consensus feature selection module.

All feature selection methods are applied within each CV fold using only
that fold's training data to prevent leakage.
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional
from sklearn.feature_selection import f_classif, mutual_info_classif, RFE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import train_test_split


class FeatureRanker:
    """Base class for feature ranking methods."""
    
    def rank_features(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """
        Rank features by importance.
        
        Args:
            X: Feature matrix
            y: Target labels
            
        Returns:
            Array of feature indices sorted by importance (most important first)
        """
        raise NotImplementedError


class ANOVAFStatisticRanker(FeatureRanker):
    """
    Feature ranker using ANOVA F-statistic.
    
    Measures the linear dependency between features and target.
    """
    
    def rank_features(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """
        Rank features using ANOVA F-statistic.
        
        Args:
            X: Feature matrix
            y: Target labels
            
        Returns:
            Array of feature indices sorted by F-statistic (highest first)
        """
        f_scores, _ = f_classif(X, y)
        # Handle NaN scores (can occur with constant features)
        f_scores = np.nan_to_num(f_scores, nan=0.0)
        return np.argsort(f_scores)[::-1]


class MutualInformationRanker(FeatureRanker):
    """
    Feature ranker using Mutual Information.
    
    Measures both linear and non-linear dependency between features and target.
    """
    
    def __init__(self, random_state: int = 42):
        """
        Initialize the ranker.
        
        Args:
            random_state: Random seed for reproducibility
        """
        self.random_state = random_state
    
    def rank_features(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """
        Rank features using Mutual Information.
        
        Args:
            X: Feature matrix
            y: Target labels
            
        Returns:
            Array of feature indices sorted by MI score (highest first)
        """
        mi_scores = mutual_info_classif(X, y, random_state=self.random_state)
        return np.argsort(mi_scores)[::-1]


class RFERandomForestRanker(FeatureRanker):
    """
    Feature ranker using Recursive Feature Elimination with Random Forest.
    
    Uses feature importances from Random Forest for ranking.
    """
    
    def __init__(self, n_features_to_select: int = 10, random_state: int = 42):
        """
        Initialize the ranker.
        
        Args:
            n_features_to_select: Number of features to select with RFE
            random_state: Random seed for reproducibility
        """
        self.n_features_to_select = n_features_to_select
        self.random_state = random_state
    
    def rank_features(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """
        Rank features using RFE with Random Forest.
        
        Args:
            X: Feature matrix
            y: Target labels
            
        Returns:
            Array of feature indices sorted by RFE ranking (best first)
        """
        n_features = min(self.n_features_to_select, X.shape[1])
        estimator = RandomForestClassifier(
            n_estimators=50,
            max_depth=10,
            random_state=self.random_state,
            n_jobs=-1
        )
        rfe = RFE(estimator=estimator, n_features_to_select=n_features, step=1)
        rfe.fit(X, y)
        
        # RFE ranking: 1 is best, higher numbers are worse
        # Convert to indices sorted by ranking
        rankings = rfe.ranking_
        return np.argsort(rankings)


class RFESGDRanker(FeatureRanker):
    """
    Feature ranker using Recursive Feature Elimination with SGDClassifier.
    
    Uses linear model coefficients for ranking.
    """
    
    def __init__(self, n_features_to_select: int = 10, random_state: int = 42):
        """
        Initialize the ranker.
        
        Args:
            n_features_to_select: Number of features to select with RFE
            random_state: Random seed for reproducibility
        """
        self.n_features_to_select = n_features_to_select
        self.random_state = random_state
    
    def rank_features(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """
        Rank features using RFE with SGDClassifier.
        
        Args:
            X: Feature matrix
            y: Target labels
            
        Returns:
            Array of feature indices sorted by RFE ranking (best first)
        """
        n_features = min(self.n_features_to_select, X.shape[1])
        estimator = SGDClassifier(
            loss='log_loss',
            penalty='l2',
            max_iter=1000,
            random_state=self.random_state,
            n_jobs=-1
        )
        rfe = RFE(estimator=estimator, n_features_to_select=n_features, step=1)
        rfe.fit(X, y)
        
        # RFE ranking: 1 is best, higher numbers are worse
        rankings = rfe.ranking_
        return np.argsort(rankings)


class InternalValidationSplitter:
    """
    Creates internal train/validation splits for method validation.
    
    Used to evaluate feature selection methods within a fold's training data.
    """
    
    def __init__(self, test_size: float = 0.2, random_state: int = 42):
        """
        Initialize the splitter.
        
        Args:
            test_size: Proportion of data to use for validation
            random_state: Random seed for reproducibility
        """
        self.test_size = test_size
        self.random_state = random_state
    
    def split(
        self,
        X: np.ndarray,
        y: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Split data into internal train and validation sets.
        
        Args:
            X: Feature matrix
            y: Target labels
            
        Returns:
            Tuple of (X_train, X_val, y_train, y_val)
        """
        return train_test_split(
            X, y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y
        )



class ConsensusFeatureSelector:
    """
    Aggregates multiple feature selection methods using weighted consensus.
    
    Methods are weighted based on their internal validation performance,
    and rankings are aggregated to select the top features.
    """
    
    def __init__(
        self,
        rankers: List[FeatureRanker],
        n_features: int = 20,
        validation_split: float = 0.2,
        random_state: int = 42
    ):
        """
        Initialize the consensus selector.
        
        Args:
            rankers: List of FeatureRanker instances to use
            n_features: Number of top features to select
            validation_split: Proportion of data for internal validation
            random_state: Random seed for reproducibility
        """
        self.rankers = rankers
        self.n_features = n_features
        self.validation_split = validation_split
        self.random_state = random_state
        self.splitter = InternalValidationSplitter(
            test_size=validation_split,
            random_state=random_state
        )
        self.method_weights: Optional[np.ndarray] = None
        self.selected_features: Optional[np.ndarray] = None
    
    def _evaluate_method_on_validation(
        self,
        ranker: FeatureRanker,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray
    ) -> float:
        """
        Evaluate a feature selection method on internal validation data.
        
        Args:
            ranker: Feature ranker to evaluate
            X_train: Internal training features
            y_train: Internal training labels
            X_val: Internal validation features
            y_val: Internal validation labels
            
        Returns:
            Validation accuracy score
        """
        from sklearn.metrics import f1_score
        
        # Rank features on internal training data
        feature_ranking = ranker.rank_features(X_train, y_train)
        
        # Select top n_features
        n_select = min(self.n_features, len(feature_ranking))
        selected_indices = feature_ranking[:n_select]
        
        # Train a simple classifier on selected features
        from sklearn.ensemble import RandomForestClassifier
        clf = RandomForestClassifier(
            n_estimators=50,
            max_depth=10,
            random_state=self.random_state,
            n_jobs=-1
        )
        clf.fit(X_train[:, selected_indices], y_train)
        
        # Evaluate on validation set using F1 (consistent with all other scoring)
        y_val_pred = clf.predict(X_val[:, selected_indices])
        score = f1_score(y_val, y_val_pred, zero_division=0)
        return score
    
    def _compute_method_weights(
        self,
        X: np.ndarray,
        y: np.ndarray
    ) -> np.ndarray:
        """
        Compute weights for each method based on internal validation performance.
        
        Args:
            X: Feature matrix
            y: Target labels
            
        Returns:
            Array of normalized weights for each method
        """
        # Split into internal train/validation
        X_train, X_val, y_train, y_val = self.splitter.split(X, y)
        
        # Evaluate each method
        scores = []
        for ranker in self.rankers:
            score = self._evaluate_method_on_validation(
                ranker, X_train, y_train, X_val, y_val
            )
            scores.append(score)
        
        scores = np.array(scores)
        
        # Normalize scores to weights (softmax-like)
        # Add small epsilon to avoid division by zero
        weights = scores / (scores.sum() + 1e-10)
        
        return weights
    
    def _aggregate_rankings(
        self,
        rankings: List[np.ndarray],
        weights: np.ndarray
    ) -> np.ndarray:
        """
        Aggregate feature rankings using weighted consensus.
        
        Args:
            rankings: List of feature ranking arrays (indices sorted by importance)
            weights: Weight for each ranking method
            
        Returns:
            Consensus ranking of feature indices
        """
        n_features = rankings[0].shape[0]
        
        # Convert rankings to scores (higher rank = higher score)
        # For each method, assign scores: best feature gets n_features, worst gets 1
        consensus_scores = np.zeros(n_features)
        
        for ranking, weight in zip(rankings, weights):
            # Create score array: position 0 (best) gets n_features, last gets 1
            scores = np.zeros(n_features)
            for position, feature_idx in enumerate(ranking):
                scores[feature_idx] = (n_features - position) * weight
            
            consensus_scores += scores
        
        # Return features sorted by consensus score (highest first)
        return np.argsort(consensus_scores)[::-1]
    
    def select_features(
        self,
        X: np.ndarray,
        y: np.ndarray
    ) -> np.ndarray:
        """
        Select top-n features based on weighted consensus.
        
        Args:
            X: Feature matrix
            y: Target labels
            
        Returns:
            Array of selected feature indices
        """
        # Compute method weights based on internal validation
        self.method_weights = self._compute_method_weights(X, y)
        
        # Get rankings from each method on full training data
        rankings = []
        for ranker in self.rankers:
            ranking = ranker.rank_features(X, y)
            rankings.append(ranking)
        
        # Aggregate rankings using weights
        consensus_ranking = self._aggregate_rankings(rankings, self.method_weights)
        
        # Select top n features
        n_select = min(self.n_features, len(consensus_ranking))
        self.selected_features = consensus_ranking[:n_select]
        
        return self.selected_features



class FoldAwareFeatureSelector:
    """
    Wrapper that runs feature selection within each CV fold.
    
    Ensures feature selection never accesses fold validation data and
    stores selected features per fold for reproducibility.
    """
    
    def __init__(
        self,
        n_features: int = 20,
        validation_split: float = 0.2,
        random_state: int = 42
    ):
        """
        Initialize the fold-aware selector.
        
        Args:
            n_features: Number of features to select per fold
            validation_split: Proportion for internal validation
            random_state: Random seed for reproducibility
        """
        self.n_features = n_features
        self.validation_split = validation_split
        self.random_state = random_state
        self.fold_features: Dict[int, np.ndarray] = {}
        self.fold_weights: Dict[int, np.ndarray] = {}
    
    def _create_rankers(self) -> List[FeatureRanker]:
        """
        Create instances of all feature ranking methods.
        
        Returns:
            List of FeatureRanker instances
        """
        return [
            ANOVAFStatisticRanker(),
            MutualInformationRanker(random_state=self.random_state),
            RFERandomForestRanker(
                n_features_to_select=self.n_features,
                random_state=self.random_state
            ),
            RFESGDRanker(
                n_features_to_select=self.n_features,
                random_state=self.random_state
            )
        ]
    
    def fit_fold(
        self,
        fold_idx: int,
        X_train_fold: np.ndarray,
        y_train_fold: np.ndarray,
        n_features_override: int = None
    ) -> np.ndarray:
        """
        Run feature selection for a specific fold using only that fold's training data.
        
        Args:
            fold_idx: Index of the current fold
            X_train_fold: Training features for this fold (validation data excluded)
            y_train_fold: Training labels for this fold (validation data excluded)
            n_features_override: If provided, use this k instead of self.n_features.
                                 This supports per-fold optimal k determination.
            
        Returns:
            Array of selected feature indices for this fold
        """
        k = n_features_override if n_features_override is not None else self.n_features
        
        # Create rankers with the effective k
        rankers = [
            ANOVAFStatisticRanker(),
            MutualInformationRanker(random_state=self.random_state),
            RFERandomForestRanker(
                n_features_to_select=k,
                random_state=self.random_state
            ),
            RFESGDRanker(
                n_features_to_select=k,
                random_state=self.random_state
            )
        ]
        
        # Create consensus selector with (possibly overridden) k
        selector = ConsensusFeatureSelector(
            rankers=rankers,
            n_features=k,
            validation_split=self.validation_split,
            random_state=self.random_state + fold_idx  # Different seed per fold
        )
        
        # Select features using only this fold's training data
        selected_features = selector.select_features(X_train_fold, y_train_fold)
        
        # Store results for this fold
        self.fold_features[fold_idx] = selected_features
        self.fold_weights[fold_idx] = selector.method_weights
        
        return selected_features
    
    def transform_fold(
        self,
        fold_idx: int,
        X: np.ndarray
    ) -> np.ndarray:
        """
        Apply feature selection for a specific fold.
        
        Args:
            fold_idx: Index of the fold
            X: Feature matrix to transform
            
        Returns:
            Transformed feature matrix with selected features only
            
        Raises:
            ValueError: If fold has not been fitted
        """
        if fold_idx not in self.fold_features:
            raise ValueError(f"Fold {fold_idx} has not been fitted")
        
        selected_features = self.fold_features[fold_idx]
        return X[:, selected_features]
    
    def fit_transform_fold(
        self,
        fold_idx: int,
        X_train_fold: np.ndarray,
        y_train_fold: np.ndarray
    ) -> np.ndarray:
        """
        Fit and transform for a specific fold.
        
        Args:
            fold_idx: Index of the current fold
            X_train_fold: Training features for this fold
            y_train_fold: Training labels for this fold
            
        Returns:
            Transformed training features with selected features only
        """
        self.fit_fold(fold_idx, X_train_fold, y_train_fold)
        return self.transform_fold(fold_idx, X_train_fold)
    
    def get_fold_features(self, fold_idx: int) -> Optional[np.ndarray]:
        """
        Get selected features for a specific fold.
        
        Args:
            fold_idx: Index of the fold
            
        Returns:
            Array of selected feature indices, or None if fold not fitted
        """
        return self.fold_features.get(fold_idx)
    
    def get_fold_weights(self, fold_idx: int) -> Optional[np.ndarray]:
        """
        Get method weights for a specific fold.
        
        Args:
            fold_idx: Index of the fold
            
        Returns:
            Array of method weights, or None if fold not fitted
        """
        return self.fold_weights.get(fold_idx)
    
    def get_all_fold_features(self) -> Dict[int, np.ndarray]:
        """
        Get selected features for all fitted folds.
        
        Returns:
            Dictionary mapping fold index to selected feature indices
        """
        return self.fold_features.copy()
