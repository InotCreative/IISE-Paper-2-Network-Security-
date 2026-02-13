"""
Optimal feature count determination through grid search.

This module implements Stage 1 of the feature selection process:
determining the optimal number of features through internal validation.
"""

import numpy as np
from typing import Tuple, Dict, List
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

from .preprocessing import PreprocessingPipeline
from .feature_selection import FoldAwareFeatureSelector


class OptimalFeatureCounter:
    """
    Determines optimal feature count through grid search.
    
    Uses stratified 80-20 holdout validation to evaluate different
    feature counts and selects the one with highest validation accuracy.
    """
    
    def __init__(
        self,
        feature_candidates: List[int] = None,
        random_state: int = 42,
        val_size: float = 0.2,
        categorical_columns: List[str] = None
    ):
        """
        Initialize the optimal feature counter.
        
        Args:
            feature_candidates: List of feature counts to try (default: [6, 10, 14, ..., 50])
            random_state: Random seed for reproducibility
            val_size: Validation set size (default: 0.2 for 80-20 split)
            categorical_columns: List of categorical column names
        """
        if feature_candidates is None:
            # Default: 6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50
            feature_candidates = list(range(6, 51, 4))
        
        self.feature_candidates = feature_candidates
        self.random_state = random_state
        self.val_size = val_size
        self.categorical_columns = categorical_columns or []
        
        self.optimal_k = None
        self.search_results = {}
    
    def find_optimal_k(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray
    ) -> int:
        """
        Find optimal feature count through grid search.
        
        Args:
            X_train: Training feature matrix
            y_train: Training labels
            
        Returns:
            Optimal number of features
        """
        print("\n" + "="*60)
        print("STAGE 1: OPTIMAL FEATURE COUNT DETERMINATION")
        print("="*60)
        print(f"Candidates: {self.feature_candidates}")
        print(f"Validation split: {int((1-self.val_size)*100)}-{int(self.val_size*100)}")
        print("="*60 + "\n")
        
        # Create internal train-validation split
        # Preserve DataFrame structure if X_train is a DataFrame
        import pandas as pd
        is_dataframe = isinstance(X_train, pd.DataFrame)
        
        if is_dataframe:
            X_internal_train, X_internal_val, y_internal_train, y_internal_val = train_test_split(
                X_train,
                y_train,
                test_size=self.val_size,
                random_state=self.random_state,
                stratify=y_train
            )
        else:
            # Convert to DataFrame if needed for preprocessing
            X_train_df = pd.DataFrame(X_train)
            X_internal_train, X_internal_val, y_internal_train, y_internal_val = train_test_split(
                X_train_df,
                y_train,
                test_size=self.val_size,
                random_state=self.random_state,
                stratify=y_train
            )
        
        print(f"Internal train size: {X_internal_train.shape[0]}")
        print(f"Internal validation size: {X_internal_val.shape[0]}")
        print()
        
        # If X_train is DataFrame, auto-detect categorical columns if not specified
        if is_dataframe and not self.categorical_columns:
            self.categorical_columns = X_internal_train.select_dtypes(
                include=['object', 'category']
            ).columns.tolist()
            if self.categorical_columns:
                print(f"Auto-detected categorical columns: {self.categorical_columns}")
        
        # Fit preprocessing on internal training set
        preprocessor = PreprocessingPipeline()
        X_internal_train_processed = preprocessor.fit_transform(
            X_internal_train,
            categorical_columns=self.categorical_columns
        )
        X_internal_val_processed = preprocessor.transform(X_internal_val)
        
        # Convert to numpy
        X_train_np = X_internal_train_processed.values if hasattr(X_internal_train_processed, 'values') else X_internal_train_processed
        X_val_np = X_internal_val_processed.values if hasattr(X_internal_val_processed, 'values') else X_internal_val_processed
        
        # Grid search over feature counts
        best_k = None
        best_accuracy = -1
        IMPROVEMENT_THRESHOLD = 0.005  # 0.5% minimum improvement for diminishing returns
        
        for k in self.feature_candidates:
            # Skip if k is larger than available features
            if k > X_train_np.shape[1]:
                print(f"k={k:2d}: Skipped (exceeds available features)")
                continue
            
            # Select k features
            feature_selector = FoldAwareFeatureSelector(
                n_features=k,
                random_state=self.random_state
            )
            
            # Fit on internal training set
            selected_features = feature_selector.fit_fold(0, X_train_np, y_internal_train)
            X_train_selected = feature_selector.transform_fold(0, X_train_np)
            X_val_selected = feature_selector.transform_fold(0, X_val_np)
            
            # Train simple Random Forest classifier
            clf = RandomForestClassifier(
                n_estimators=100,
                random_state=self.random_state,
                n_jobs=-1
            )
            clf.fit(X_train_selected, y_internal_train)
            
            # Evaluate on validation set
            y_val_pred = clf.predict(X_val_selected)
            val_accuracy = accuracy_score(y_internal_val, y_val_pred)
            
            # Store results
            self.search_results[k] = {
                'val_accuracy': val_accuracy,
                'selected_features': selected_features
            }
            
            print(f"k={k:2d}: Validation Accuracy = {val_accuracy:.4f}")
            
            # Check for diminishing returns
            improvement = val_accuracy - best_accuracy
            if improvement > IMPROVEMENT_THRESHOLD:
                best_accuracy = val_accuracy
                best_k = k
            elif improvement > 0 and improvement <= IMPROVEMENT_THRESHOLD:
                print(f"  → Diminishing returns (Δ={improvement:.4f}), keeping k={best_k}")
            elif improvement > 0:
                # Still update if improvement is positive but below threshold
                best_accuracy = val_accuracy
                best_k = k
        
        self.optimal_k = best_k
        
        print("\n" + "="*60)
        print(f"OPTIMAL FEATURE COUNT: k = {self.optimal_k}")
        print(f"Best Validation Accuracy: {best_accuracy:.4f}")
        print("="*60 + "\n")
        
        return self.optimal_k
    
    def get_optimal_k(self) -> int:
        """
        Get the optimal feature count.
        
        Returns:
            Optimal number of features
            
        Raises:
            ValueError: If optimal k has not been determined yet
        """
        if self.optimal_k is None:
            raise ValueError("Optimal k has not been determined. Call find_optimal_k() first.")
        return self.optimal_k
    
    def get_search_results(self) -> Dict[int, Dict]:
        """
        Get detailed results from the grid search.
        
        Returns:
            Dictionary mapping feature counts to their results
        """
        return self.search_results.copy()
    
    def plot_search_results(self, save_path: str = None):
        """
        Plot validation accuracy vs feature count.
        
        Args:
            save_path: Optional path to save the plot
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            print("matplotlib not installed. Skipping plot.")
            return
        
        if not self.search_results:
            print("No search results to plot.")
            return
        
        k_values = sorted(self.search_results.keys())
        accuracies = [self.search_results[k]['val_accuracy'] for k in k_values]
        
        plt.figure(figsize=(10, 6))
        plt.plot(k_values, accuracies, 'o-', linewidth=2, markersize=8)
        plt.axvline(self.optimal_k, color='r', linestyle='--', 
                   label=f'Optimal k={self.optimal_k}')
        plt.xlabel('Number of Features (k)', fontsize=12)
        plt.ylabel('Validation Accuracy', fontsize=12)
        plt.title('Optimal Feature Count Determination', fontsize=14)
        plt.grid(True, alpha=0.3)
        plt.legend()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Plot saved to: {save_path}")
        else:
            plt.show()
        
        plt.close()


def determine_optimal_features(
    X_train: np.ndarray,
    y_train: np.ndarray,
    feature_candidates: List[int] = None,
    random_state: int = 42,
    categorical_columns: List[str] = None
) -> Tuple[int, Dict]:
    """
    Convenience function to determine optimal feature count.
    
    Args:
        X_train: Training feature matrix
        y_train: Training labels
        feature_candidates: List of feature counts to try
        random_state: Random seed
        categorical_columns: List of categorical column names
        
    Returns:
        Tuple of (optimal_k, search_results)
    """
    counter = OptimalFeatureCounter(
        feature_candidates=feature_candidates,
        random_state=random_state,
        categorical_columns=categorical_columns
    )
    
    optimal_k = counter.find_optimal_k(X_train, y_train)
    search_results = counter.get_search_results()
    
    return optimal_k, search_results
