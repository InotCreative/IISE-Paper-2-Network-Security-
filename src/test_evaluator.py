"""
Single-use test set evaluation module.

This module provides functionality to evaluate the trained ensemble on the test set
exactly once, with safeguards to prevent multiple evaluations and ensure leakage-free
final performance estimates.
"""

import numpy as np
import pandas as pd
import pickle
import json
from pathlib import Path
from typing import Dict, Any, Optional, Tuple
from datetime import datetime
from sklearn.metrics import confusion_matrix

from .ensemble import StackedEnsemble
from .evaluation import compute_metrics, print_diagnostic_report


def compute_extended_metrics(y_true, y_pred):
    """Compute metrics including confusion matrix values."""
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    
    # Confusion matrix: [[TN, FP], [FN, TP]]
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    return {
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'precision': float(precision_score(y_true, y_pred, zero_division=0)),
        'recall': float(recall_score(y_true, y_pred, zero_division=0)),
        'f1': float(f1_score(y_true, y_pred, zero_division=0)),
        'tp': int(tp),
        'tn': int(tn),
        'fp': int(fp),
        'fn': int(fn)
    }


class TestEvaluationLock:
    """
    Safeguard to ensure test set is evaluated exactly once.
    
    This class creates a lock file when test evaluation is performed,
    preventing subsequent evaluations to maintain experimental integrity.
    """
    
    def __init__(self, lock_file_path: str = ".test_evaluation.lock"):
        """
        Initialize the test evaluation lock.
        
        Args:
            lock_file_path: Path to the lock file
        """
        self.lock_file_path = Path(lock_file_path)
    
    def is_locked(self) -> bool:
        """
        Check if test evaluation has already been performed.
        
        Returns:
            True if test evaluation lock exists
        """
        return self.lock_file_path.exists()
    
    def create_lock(self, metadata: Optional[Dict[str, Any]] = None) -> None:
        """
        Create the test evaluation lock file.
        
        Args:
            metadata: Optional metadata to store in lock file
            
        Raises:
            RuntimeError: If lock already exists
        """
        if self.is_locked():
            raise RuntimeError(
                f"Test evaluation lock already exists at {self.lock_file_path}. "
                "Test set has already been evaluated. "
                "To re-evaluate, manually delete the lock file (not recommended)."
            )
        
        lock_data = {
            'timestamp': datetime.now().isoformat(),
            'metadata': metadata or {}
        }
        
        with open(self.lock_file_path, 'w') as f:
            json.dump(lock_data, f, indent=2)
        
        print(f"Test evaluation lock created at: {self.lock_file_path}")
    
    def get_lock_info(self) -> Optional[Dict[str, Any]]:
        """
        Get information from the lock file.
        
        Returns:
            Lock file contents, or None if lock doesn't exist
        """
        if not self.is_locked():
            return None
        
        with open(self.lock_file_path, 'r') as f:
            return json.load(f)
    
    def remove_lock(self) -> None:
        """
        Remove the test evaluation lock file.
        
        WARNING: This should only be used in exceptional circumstances.
        Removing the lock defeats the purpose of single-use test evaluation.
        """
        if self.is_locked():
            self.lock_file_path.unlink()
            print(f"WARNING: Test evaluation lock removed from: {self.lock_file_path}")


class TestEvaluator:
    """
    Single-use test set evaluator with leakage prevention.
    
    This class applies the full trained pipeline to the test set without refitting,
    ensures the test set is evaluated exactly once, and generates a final test report.
    """
    
    def __init__(
        self,
        ensemble: StackedEnsemble,
        lock_file_path: str = ".test_evaluation.lock"
    ):
        """
        Initialize the test evaluator.
        
        Args:
            ensemble: Trained stacked ensemble
            lock_file_path: Path to the test evaluation lock file
            
        Raises:
            ValueError: If ensemble has not been fitted
        """
        if not ensemble.is_fitted:
            raise ValueError("Ensemble must be fitted before test evaluation")
        
        self.ensemble = ensemble
        self.lock = TestEvaluationLock(lock_file_path)
        self.test_results: Optional[Dict[str, Any]] = None
    
    def evaluate_test_set(
        self,
        X_test: pd.DataFrame,
        y_test: np.ndarray,
        attack_type: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Evaluate the ensemble on the test set exactly once.
        
        This method:
        1. Checks that test evaluation hasn't been performed yet
        2. Applies the full pipeline to test data without refitting
        3. Computes test metrics
        4. Creates a lock to prevent future evaluations
        5. Generates and returns a final test report
        
        Args:
            X_test: Test feature matrix
            y_test: Test labels
            attack_type: Optional attack type name for reporting
            
        Returns:
            Dictionary containing test metrics and metadata
            
        Raises:
            RuntimeError: If test set has already been evaluated
        """
        # Check if test has already been evaluated
        if self.lock.is_locked():
            lock_info = self.lock.get_lock_info()
            raise RuntimeError(
                f"Test set has already been evaluated on {lock_info['timestamp']}. "
                "Single-use test evaluation policy prevents re-evaluation. "
                f"Lock file: {self.lock.lock_file_path}"
            )
        
        print("\n" + "="*60)
        print("FINAL TEST SET EVALUATION")
        print("="*60)
        print("WARNING: This is a single-use evaluation.")
        print("The test set will be locked after this evaluation.")
        print("="*60 + "\n")
        
        # Apply full pipeline to test set without refitting
        print("Applying trained pipeline to test set...")
        y_pred = self.ensemble.predict(X_test)
        y_pred_proba = self.ensemble.predict_proba(X_test)
        
        # Compute test metrics
        print("Computing test metrics...")
        test_metrics = compute_metrics(y_test, y_pred)
        
        # Evaluate each base model individually for comparison
        print("\nEvaluating individual base models...")
        base_model_results = {}

        # Get preprocessed/feature-selected test data
        preprocessor = self.ensemble.retrainer.get_preprocessor()
        X_test_processed = preprocessor.transform(X_test)
        X_test_np = X_test_processed.values if hasattr(X_test_processed, 'values') else X_test_processed
        X_test_selected = self.ensemble.retrainer.feature_selector.transform_fold(0, X_test_np)

        # Evaluate each retrained base model
        for model_name, model in self.ensemble.retrainer.retrained_models.items():
            y_pred_base = model.predict(X_test_selected)
            base_metrics = compute_extended_metrics(y_test, y_pred_base)
            base_model_results[model_name] = base_metrics
            print(f"  {model_name}: Acc={base_metrics['accuracy']:.4f}, F1={base_metrics['f1']:.4f}, "
                  f"TP={base_metrics['tp']}, FP={base_metrics['fp']}, TN={base_metrics['tn']}, FN={base_metrics['fn']}")

        # Also use extended metrics for ensemble
        test_metrics = compute_extended_metrics(y_test, y_pred)
        
        # Prepare test results
        self.test_results = {
            'attack_type': attack_type,
            'timestamp': datetime.now().isoformat(),
            'n_test_samples': len(y_test),
            'base_model_test_results': base_model_results,
            'ensemble_test_metrics': test_metrics,
            'class_distribution': {
                'positive': int(np.sum(y_test)),
                'negative': int(len(y_test) - np.sum(y_test))
            },
            'predictions': {
                'mean_predicted_proba': float(np.mean(y_pred_proba[:, 1])),
                'std_predicted_proba': float(np.std(y_pred_proba[:, 1])),
                'n_predicted_positive': int(np.sum(y_pred))
            }
        }
        
        # Create lock to prevent future evaluations
        lock_metadata = {
            'attack_type': attack_type,
            'n_test_samples': len(y_test),
            'test_accuracy': test_metrics['accuracy']
        }
        self.lock.create_lock(metadata=lock_metadata)
        
        # Print test report
        self._print_test_report()
        
        return self.test_results
    
    def _print_test_report(self) -> None:
        """Print the final test evaluation report."""
        if self.test_results is None:
            print("No test results available.")
            return
        
        print("\n" + "="*60)
        print("FINAL TEST SET EVALUATION REPORT")
        print("="*60)
        
        if self.test_results['attack_type']:
            print(f"\nAttack Type: {self.test_results['attack_type']}")
        
        print(f"Evaluation Timestamp: {self.test_results['timestamp']}")
        print(f"Test Samples: {self.test_results['n_test_samples']}")
        
        print("\nClass Distribution:")
        print(f"  Positive (Attack): {self.test_results['class_distribution']['positive']}")
        print(f"  Negative (Normal): {self.test_results['class_distribution']['negative']}")
        
        print("\nTest Set Results - Base Models:")
        print("-" * 80)
        print(f"{'Model':<20} {'Accuracy':>10} {'F1':>10} {'TP':>8} {'FP':>8} {'TN':>8} {'FN':>8}")
        print("-" * 80)
        for model_name, m in self.test_results['base_model_test_results'].items():
            print(f"{model_name:<20} {m['accuracy']:>10.4f} {m['f1']:>10.4f} "
                  f"{m['tp']:>8} {m['fp']:>8} {m['tn']:>8} {m['fn']:>8}")

        print("\nTest Set Results - Ensemble:")
        print("-" * 80)
        ens = self.test_results['ensemble_test_metrics']
        print(f"{'Stacked Ensemble':<20} {ens['accuracy']:>10.4f} {ens['f1']:>10.4f} "
              f"{ens['tp']:>8} {ens['fp']:>8} {ens['tn']:>8} {ens['fn']:>8}")
        
        print("\nPrediction Statistics:")
        print(f"  Mean Predicted Probability: {self.test_results['predictions']['mean_predicted_proba']:.4f}")
        print(f"  Std Predicted Probability: {self.test_results['predictions']['std_predicted_proba']:.4f}")
        print(f"  Predicted Positive Samples: {self.test_results['predictions']['n_predicted_positive']}")
        
        print("\n" + "="*60)
        print("Test evaluation complete. Results locked.")
        print("="*60 + "\n")
    
    def save_test_results(self, output_path: str) -> None:
        """
        Save test results to a JSON file.
        
        Args:
            output_path: Path to save the results
            
        Raises:
            ValueError: If no test results are available
        """
        if self.test_results is None:
            raise ValueError("No test results available. Run evaluate_test_set first.")
        
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_file, 'w') as f:
            json.dump(self.test_results, f, indent=2)
        
        print(f"Test results saved to: {output_file}")
    
    def get_test_results(self) -> Optional[Dict[str, Any]]:
        """
        Get the test evaluation results.
        
        Returns:
            Test results dictionary, or None if not available
        """
        return self.test_results


def apply_pipeline_to_test_set(
    ensemble: StackedEnsemble,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    attack_type: Optional[str] = None,
    lock_file_path: str = ".test_evaluation.lock",
    save_results_path: Optional[str] = None
) -> Dict[str, Any]:
    """
    Convenience function to apply the full pipeline to test set.
    
    This function:
    - Creates a TestEvaluator
    - Evaluates the test set exactly once
    - Optionally saves results to file
    - Returns test metrics
    
    Args:
        ensemble: Trained stacked ensemble
        X_test: Test feature matrix
        y_test: Test labels
        attack_type: Optional attack type name for reporting
        lock_file_path: Path to the test evaluation lock file
        save_results_path: Optional path to save results JSON
        
    Returns:
        Dictionary containing test metrics and metadata
        
    Raises:
        RuntimeError: If test set has already been evaluated
    """
    evaluator = TestEvaluator(ensemble, lock_file_path=lock_file_path)
    
    test_results = evaluator.evaluate_test_set(X_test, y_test, attack_type=attack_type)
    
    if save_results_path:
        evaluator.save_test_results(save_results_path)
    
    return test_results


def check_test_evaluation_status(lock_file_path: str = ".test_evaluation.lock") -> Dict[str, Any]:
    """
    Check if test evaluation has been performed.
    
    Args:
        lock_file_path: Path to the test evaluation lock file
        
    Returns:
        Dictionary with status information
    """
    lock = TestEvaluationLock(lock_file_path)
    
    if lock.is_locked():
        lock_info = lock.get_lock_info()
        return {
            'evaluated': True,
            'timestamp': lock_info['timestamp'],
            'metadata': lock_info['metadata'],
            'lock_file': str(lock.lock_file_path)
        }
    else:
        return {
            'evaluated': False,
            'message': 'Test set has not been evaluated yet'
        }
