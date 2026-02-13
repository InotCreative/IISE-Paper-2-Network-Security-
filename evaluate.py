"""
Final test set evaluation script for attack specialist detection.

This script:
1. Loads trained ensemble model
2. Loads test data (single-use only)
3. Applies full pipeline to test set without refitting
4. Generates final test report with safeguards

WARNING: Test set evaluation is single-use only. Once evaluated, the test set
is locked to prevent multiple evaluations and selection bias.
"""

import argparse
import pickle
from pathlib import Path
from datetime import datetime

from src.data_loader import DataLoader, filter_for_binary_classification, ATTACK_CATEGORIES
from src.test_evaluator import TestEvaluator, check_test_evaluation_status


def parse_arguments():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description='Evaluate trained attack specialist on test set (SINGLE-USE ONLY)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
WARNING: This script evaluates the test set exactly once.
After evaluation, a lock file is created to prevent re-evaluation.

Example usage:
  python evaluate.py --attack-type DoS --output-dir results
  python evaluate.py --attack-type Fuzzers --output-dir results/fuzzers --check-status
        """
    )
    
    parser.add_argument(
        '--attack-type',
        type=str,
        required=True,
        choices=ATTACK_CATEGORIES,
        help='Attack type to evaluate'
    )
    
    parser.add_argument(
        '--output-dir',
        type=str,
        default='results',
        help='Directory containing trained models (default: results)'
    )
    
    parser.add_argument(
        '--test-path',
        type=str,
        help='Path to test CSV file (required unless --check-status)'
    )
    
    parser.add_argument(
        '--train-path',
        type=str,
        help='Path to training CSV file (required for data loader, but not used for evaluation)'
    )
    
    parser.add_argument(
        '--label-column',
        type=str,
        default='attack_cat',
        help='Name of label column in dataset (default: attack_cat)'
    )
    
    parser.add_argument(
        '--check-status',
        action='store_true',
        help='Check if test evaluation has already been performed'
    )
    
    parser.add_argument(
        '--force',
        action='store_true',
        help='Force evaluation even if lock exists (NOT RECOMMENDED - defeats single-use policy)'
    )
    
    return parser.parse_args()


def load_trained_ensemble(model_path: Path):
    """
    Load trained ensemble model from file.
    
    Args:
        model_path: Path to ensemble pickle file
        
    Returns:
        Loaded StackedEnsemble instance
        
    Raises:
        FileNotFoundError: If model file doesn't exist
    """
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained ensemble not found at: {model_path}\n"
            "Please train the model first using main.py"
        )
    
    print(f"Loading trained ensemble from: {model_path}")
    with open(model_path, 'rb') as f:
        ensemble = pickle.load(f)
    
    print("Ensemble loaded successfully")
    return ensemble


def check_evaluation_status(output_dir: Path, attack_type: str):
    """
    Check if test evaluation has already been performed.
    
    Args:
        output_dir: Output directory path
        attack_type: Attack type
    """
    attack_dir = output_dir / attack_type.lower()
    lock_file = attack_dir / '.test_evaluation.lock'
    
    status = check_test_evaluation_status(str(lock_file))
    
    print("\n" + "="*60)
    print("TEST EVALUATION STATUS")
    print("="*60)
    print(f"Attack Type: {attack_type}")
    print(f"Lock File: {lock_file}")
    print("-" * 60)
    
    if status['evaluated']:
        print("Status: ✗ ALREADY EVALUATED")
        print(f"Timestamp: {status['timestamp']}")
        print("\nMetadata:")
        for key, value in status['metadata'].items():
            print(f"  {key}: {value}")
        print("\nThe test set has been locked to prevent re-evaluation.")
        print("To re-evaluate (NOT RECOMMENDED), manually delete the lock file.")
    else:
        print("Status: ✓ NOT YET EVALUATED")
        print("\nThe test set is available for evaluation.")
        print("Run without --check-status to perform evaluation.")
    
    print("="*60 + "\n")


def main():
    """Main evaluation pipeline."""
    args = parse_arguments()
    
    # Setup paths
    output_dir = Path(args.output_dir)
    attack_dir = output_dir / args.attack_type.lower()
    model_path = attack_dir / 'models' / 'ensemble.pkl'
    lock_file = attack_dir / '.test_evaluation.lock'
    results_file = attack_dir / 'reports' / 'test_results.json'
    
    # Check status if requested
    if args.check_status:
        check_evaluation_status(output_dir, args.attack_type)
        return
    
    # Validate required arguments for evaluation
    if not args.test_path:
        print("ERROR: --test-path is required for evaluation")
        print("Use --check-status to check evaluation status without test data")
        return
    
    if not args.train_path:
        print("ERROR: --train-path is required for data loader initialization")
        return
    
    print("\n" + "="*60)
    print("ATTACK SPECIALIST DETECTION - TEST EVALUATION")
    print("="*60)
    print(f"Attack Type: {args.attack_type}")
    print(f"Test Data: {args.test_path}")
    print(f"Model Directory: {attack_dir}")
    print("="*60)
    print("\n⚠️  WARNING: This is a SINGLE-USE test evaluation!")
    print("⚠️  The test set will be locked after evaluation.")
    print("⚠️  Re-evaluation defeats the purpose of unbiased testing.\n")
    print("="*60 + "\n")
    
    # Check if already evaluated
    if lock_file.exists() and not args.force:
        print("ERROR: Test set has already been evaluated!")
        print(f"Lock file exists: {lock_file}")
        print("\nTo check evaluation details, run:")
        print(f"  python evaluate.py --attack-type {args.attack_type} --output-dir {args.output_dir} --check-status")
        print("\nTo force re-evaluation (NOT RECOMMENDED), use --force flag")
        return
    
    if args.force and lock_file.exists():
        print("⚠️  WARNING: --force flag used. Removing existing lock file.")
        print("⚠️  This defeats the single-use test evaluation policy!")
        lock_file.unlink()
        print()
    
    # Load trained ensemble
    print("="*60)
    print("Loading Trained Model")
    print("="*60)
    ensemble = load_trained_ensemble(model_path)
    print("="*60 + "\n")
    
    # Load test data
    print("="*60)
    print("Loading Test Data")
    print("="*60)
    data_loader = DataLoader(args.train_path, args.test_path)
    test_data = data_loader.load_test_data()
    print(f"Test data shape: {test_data.shape}")
    
    # Filter for binary classification
    print(f"\nFiltering for binary classification: {args.attack_type} vs Normal")
    X_test, y_test = filter_for_binary_classification(
        test_data,
        args.attack_type,
        label_column=args.label_column
    )
    
    # Drop 'id' and 'label' columns to match training data preprocessing
    columns_to_drop = ['id', 'label']
    for col in columns_to_drop:
        if col in X_test.columns:
            X_test = X_test.drop(columns=[col])
    
    # Reset index to match training behavior
    X_test = X_test.reset_index(drop=True)
    y_test = y_test.reset_index(drop=True)
    
    print(f"Filtered test data shape: {X_test.shape}")
    print("="*60 + "\n")
    
    # Create test evaluator
    evaluator = TestEvaluator(
        ensemble=ensemble,
        lock_file_path=str(lock_file)
    )
    
    # Evaluate test set
    try:
        test_results = evaluator.evaluate_test_set(
            X_test=X_test,
            y_test=y_test,
            attack_type=args.attack_type
        )
        
        # Save test results
        evaluator.save_test_results(str(results_file))
        
        print("\n" + "="*60)
        print("TEST EVALUATION COMPLETE")
        print("="*60)
        print(f"Results saved to: {results_file}")
        print(f"Lock file created: {lock_file}")
        print("\n⚠️  Test set is now LOCKED. Re-evaluation is prevented.")
        print("="*60 + "\n")
        
    except RuntimeError as e:
        print(f"\nERROR: {e}")
        print("\nTest evaluation failed. No changes made.")
        return


if __name__ == '__main__':
    main()
