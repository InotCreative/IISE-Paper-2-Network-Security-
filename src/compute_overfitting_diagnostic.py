"""
Compute training accuracy from saved models to diagnose overfitting.
No retraining required - uses saved models for inference only.
"""

import sys
import os
import pickle
import json
import argparse
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

# Add parent directory to path for src module imports when unpickling
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_loader import DataLoader, filter_for_binary_classification, ATTACK_CATEGORIES


def compute_training_accuracy(attack_type: str, results_dir: str, train_path: str, test_path: str):
    """
    Load saved ensemble and compute training accuracy.
    
    Args:
        attack_type: Attack type (e.g., 'DoS')
        results_dir: Path to results directory
        train_path: Path to training CSV
        test_path: Path to test CSV (needed for DataLoader)
    """
    results_path = Path(results_dir) / attack_type.lower()
    
    # Load saved ensemble
    ensemble_path = results_path / 'models' / 'ensemble.pkl'
    if not ensemble_path.exists():
        print(f"ERROR: Ensemble not found at {ensemble_path}")
        return None
    
    print(f"Loading ensemble from {ensemble_path}...")
    with open(ensemble_path, 'rb') as f:
        ensemble = pickle.load(f)
    
    # Load CV results to get validation accuracy
    cv_results_path = results_path / 'reports' / 'cv_results.json'
    with open(cv_results_path, 'r') as f:
        cv_results = json.load(f)
    
    # Load training data
    print(f"Loading training data...")
    data_loader = DataLoader(train_path, test_path)
    train_data = data_loader.load_train_data()
    
    # Filter for binary classification
    X_train, y_train = filter_for_binary_classification(
        train_data,
        attack_type,
        label_column='attack_cat'
    )
    
    # Drop id/label columns if present
    for col in ['id', 'label']:
        if col in X_train.columns:
            X_train = X_train.drop(columns=[col])
    
    # Reset index
    X_train = X_train.reset_index(drop=True)
    y_train = y_train.reset_index(drop=True)
    
    # Get predictions from retrained models (inference only, no training)
    print("Computing training predictions (inference only)...")
    
    # Apply preprocessing
    preprocessor = ensemble.retrainer.get_preprocessor()
    X_processed = preprocessor.transform(X_train)
    X_np = X_processed.values if hasattr(X_processed, 'values') else X_processed
    
    # Apply feature selection
    X_selected = ensemble.retrainer.feature_selector.transform_fold(0, X_np)
    
    # Compute predictions for each base model
    results = {}
    for model_name in ensemble.model_names:
        model = ensemble.retrainer.get_retrained_model(model_name)
        train_predictions = model.predict(X_selected)
        
        train_acc = accuracy_score(y_train, train_predictions)
        train_f1 = f1_score(y_train, train_predictions, zero_division=0)
        
        # Get CV validation accuracy from saved results
        cv_val_acc = cv_results[model_name]['mean_metrics']['accuracy']
        
        # Compute overfitting gap
        gap = train_acc - cv_val_acc
        
        results[model_name] = {
            'train_accuracy': train_acc,
            'train_f1': train_f1,
            'cv_val_accuracy': cv_val_acc,
            'overfitting_gap': gap,
            'overfitting_detected': gap > 0.05
        }
        
        print(f"\n{model_name}:")
        print(f"  Train Accuracy:  {train_acc:.4f}")
        print(f"  CV Val Accuracy: {cv_val_acc:.4f}")
        print(f"  Gap:             {gap:.4f} {'⚠️ OVERFITTING' if gap > 0.05 else '✓ OK'}")
    
    # Compute ensemble predictions
    print("\nComputing ensemble predictions...")
    # Ensemble.predict() expects raw data (DataFrame), it handles preprocessing internally
    ensemble_train_predictions = ensemble.predict(X_train)
    ensemble_train_acc = accuracy_score(y_train, ensemble_train_predictions)
    ensemble_train_f1 = f1_score(y_train, ensemble_train_predictions, zero_division=0)
    
    # Check if ensemble CV validation accuracy is available
    if 'ensemble' in cv_results:
        ensemble_cv_val_acc = cv_results['ensemble']['mean_metrics']['accuracy']
        ensemble_gap = ensemble_train_acc - ensemble_cv_val_acc
        
        results['ensemble'] = {
            'train_accuracy': ensemble_train_acc,
            'train_f1': ensemble_train_f1,
            'cv_val_accuracy': ensemble_cv_val_acc,
            'overfitting_gap': ensemble_gap,
            'overfitting_detected': ensemble_gap > 0.05
        }
        
        print(f"\nensemble:")
        print(f"  Train Accuracy:  {ensemble_train_acc:.4f}")
        print(f"  CV Val Accuracy: {ensemble_cv_val_acc:.4f}")
        print(f"  Gap:             {ensemble_gap:.4f} {'⚠️ OVERFITTING' if ensemble_gap > 0.05 else '✓ OK'}")
    else:
        # Ensemble CV metrics not available - just report training accuracy
        results['ensemble'] = {
            'train_accuracy': ensemble_train_acc,
            'train_f1': ensemble_train_f1,
            'cv_val_accuracy': None,
            'overfitting_gap': None,
            'overfitting_detected': None
        }
        
        print(f"\nensemble:")
        print(f"  Train Accuracy:  {ensemble_train_acc:.4f}")
        print(f"  CV Val Accuracy: N/A (not stored in cv_results.json)")
        print(f"  Gap:             N/A")
    
    # Save results
    output_path = results_path / 'reports' / 'overfitting_diagnostic.json'
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {output_path}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description='Compute overfitting diagnostic from saved models')
    parser.add_argument('--attack-type', type=str, required=True, choices=ATTACK_CATEGORIES)
    parser.add_argument('--results-dir', type=str, default='results')
    parser.add_argument('--train-path', type=str, required=True)
    parser.add_argument('--test-path', type=str, required=True)
    
    args = parser.parse_args()
    
    compute_training_accuracy(
        args.attack_type,
        args.results_dir,
        args.train_path,
        args.test_path
    )


if __name__ == '__main__':
    main()
