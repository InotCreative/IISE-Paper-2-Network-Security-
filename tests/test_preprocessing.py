"""
Unit tests for preprocessing module.

Tests verify:
1. Imputer is fit only on training data
2. Encoders handle unseen categories correctly
3. Fitted transformers are reused without refitting
"""

import numpy as np
import pandas as pd
import pytest
from unittest.mock import Mock, patch

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.preprocessing import (
    LeakageSafeKNNImputer,
    LeakageSafeLabelEncoder,
    LeakageSafeOneHotEncoder,
    PreprocessingPipeline
)


class TestLeakageSafeKNNImputer:
    """Test that KNN imputer is fit only on training data."""
    
    def test_imputer_fit_only_on_training_data(self):
        """Test that imputer learns statistics from training data only."""
        # Create training data with missing values
        X_train = np.array([
            [1.0, 2.0, 3.0],
            [4.0, np.nan, 6.0],
            [7.0, 8.0, 9.0],
            [10.0, 11.0, 12.0]
        ])
        
        # Create validation data with different distribution
        X_val = np.array([
            [100.0, np.nan, 300.0],
            [400.0, 500.0, 600.0]
        ])
        
        imputer = LeakageSafeKNNImputer(n_neighbors=2)
        
        # Fit on training data
        imputer.fit(X_train)
        
        # Transform validation data
        X_val_imputed = imputer.transform(X_val)
        
        # The imputed value should be based on training data neighbors, not validation data
        # Since we fit on training data, the imputation model is fixed
        assert X_val_imputed.shape == X_val.shape
        assert not np.isnan(X_val_imputed).any()
        
        # Verify the imputed value is reasonable based on training data
        # (not based on validation data which has much larger values)
        assert X_val_imputed[0, 1] < 100  # Should be closer to training data scale
    
    def test_imputer_not_refitted_on_validation(self):
        """Test that imputer is not refitted when transforming validation data."""
        X_train = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        X_val = np.array([[7.0, np.nan], [9.0, 10.0]])
        
        imputer = LeakageSafeKNNImputer(n_neighbors=2)
        imputer.fit(X_train)
        
        # Store the original imputer object
        original_imputer = imputer.imputer
        
        # Transform validation data
        imputer.transform(X_val)
        
        # Verify the imputer object is the same (not refitted)
        assert imputer.imputer is original_imputer
        assert imputer.is_fitted is True
    
    def test_imputer_raises_error_if_not_fitted(self):
        """Test that transform raises error if imputer not fitted."""
        imputer = LeakageSafeKNNImputer()
        X = np.array([[1.0, 2.0], [3.0, 4.0]])
        
        with pytest.raises(ValueError, match="must be fitted before transform"):
            imputer.transform(X)
    
    def test_imputer_fit_transform(self):
        """Test fit_transform method."""
        X_train = np.array([[1.0, np.nan], [3.0, 4.0], [5.0, 6.0]])
        
        imputer = LeakageSafeKNNImputer(n_neighbors=1)
        X_imputed = imputer.fit_transform(X_train)
        
        assert imputer.is_fitted is True
        assert not np.isnan(X_imputed).any()
        assert X_imputed.shape == X_train.shape


class TestLeakageSafeLabelEncoder:
    """Test that label encoder handles unseen categories correctly."""
    
    def test_encoder_handles_unseen_categories(self):
        """Test that unseen categories are mapped to default value."""
        # Training data with categories A, B, C
        y_train = np.array(['A', 'B', 'C', 'A', 'B'])
        
        # Validation data with unseen category D
        y_val = np.array(['A', 'D', 'B', 'E'])
        
        encoder = LeakageSafeLabelEncoder(default_value=-1)
        encoder.fit(y_train)
        
        y_val_encoded = encoder.transform(y_val)
        
        # Known categories should be encoded normally
        y_train_encoded = encoder.transform(y_train)
        assert y_val_encoded[0] == y_train_encoded[0]  # 'A' should match
        assert y_val_encoded[2] == y_train_encoded[1]  # 'B' should match
        
        # Unseen categories should be mapped to default value
        assert y_val_encoded[1] == -1  # 'D' is unseen
        assert y_val_encoded[3] == -1  # 'E' is unseen
    
    def test_encoder_fit_only_on_training_data(self):
        """Test that encoder learns classes from training data only."""
        y_train = np.array(['cat', 'dog', 'bird'])
        y_val = np.array(['cat', 'fish', 'dog'])
        
        encoder = LeakageSafeLabelEncoder(default_value=-1)
        encoder.fit(y_train)
        
        # Known classes should only include training classes
        assert encoder.known_classes == {'cat', 'dog', 'bird'}
        assert 'fish' not in encoder.known_classes
        
        # Transform validation data
        y_val_encoded = encoder.transform(y_val)
        
        # 'fish' should be mapped to default value
        assert y_val_encoded[1] == -1
    
    def test_encoder_not_refitted_on_validation(self):
        """Test that encoder is not refitted when transforming validation data."""
        y_train = np.array(['A', 'B', 'C'])
        y_val = np.array(['A', 'D'])
        
        encoder = LeakageSafeLabelEncoder()
        encoder.fit(y_train)
        
        # Store original classes
        original_classes = encoder.known_classes.copy()
        original_encoder = encoder.encoder
        
        # Transform validation data with unseen category
        encoder.transform(y_val)
        
        # Verify encoder was not refitted
        assert encoder.known_classes == original_classes
        assert encoder.encoder is original_encoder
        assert 'D' not in encoder.known_classes
    
    def test_encoder_raises_error_if_not_fitted(self):
        """Test that transform raises error if encoder not fitted."""
        encoder = LeakageSafeLabelEncoder()
        y = np.array(['A', 'B'])
        
        with pytest.raises(ValueError, match="must be fitted before transform"):
            encoder.transform(y)
    
    def test_encoder_fit_transform(self):
        """Test fit_transform method."""
        y_train = np.array(['X', 'Y', 'Z', 'X'])
        
        encoder = LeakageSafeLabelEncoder()
        y_encoded = encoder.fit_transform(y_train)
        
        assert encoder.is_fitted is True
        assert len(y_encoded) == len(y_train)
        assert y_encoded[0] == y_encoded[3]  # Same category should have same encoding


class TestLeakageSafeOneHotEncoder:
    """Test that one-hot encoder handles unseen categories correctly."""
    
    def test_onehot_encoder_handles_unseen_categories(self):
        """Test that unseen categories result in all zeros (with handle_unknown='ignore')."""
        # Training data
        X_train = np.array([['red'], ['blue'], ['green'], ['red']])
        
        # Validation data with unseen category
        X_val = np.array([['red'], ['yellow'], ['blue']])
        
        encoder = LeakageSafeOneHotEncoder(handle_unknown='ignore', sparse_output=False)
        encoder.fit(X_train)
        
        X_val_encoded = encoder.transform(X_val)
        
        # Known categories should be encoded
        assert X_val_encoded[0].sum() == 1  # 'red' is known
        assert X_val_encoded[2].sum() == 1  # 'blue' is known
        
        # Unseen category should be all zeros
        assert X_val_encoded[1].sum() == 0  # 'yellow' is unseen
    
    def test_onehot_encoder_fit_only_on_training_data(self):
        """Test that encoder learns categories from training data only."""
        X_train = np.array([['A'], ['B'], ['C']])
        X_val = np.array([['A'], ['D']])
        
        encoder = LeakageSafeOneHotEncoder(handle_unknown='ignore', sparse_output=False)
        encoder.fit(X_train)
        
        # Get number of features (should be 3 for A, B, C)
        X_train_encoded = encoder.transform(X_train)
        assert X_train_encoded.shape[1] == 3
        
        # Validation encoding should have same number of features
        X_val_encoded = encoder.transform(X_val)
        assert X_val_encoded.shape[1] == 3
    
    def test_onehot_encoder_not_refitted_on_validation(self):
        """Test that encoder is not refitted when transforming validation data."""
        X_train = np.array([['cat'], ['dog']])
        X_val = np.array([['cat'], ['bird']])
        
        encoder = LeakageSafeOneHotEncoder(sparse_output=False)
        encoder.fit(X_train)
        
        # Store original encoder
        original_encoder = encoder.encoder
        original_categories = encoder.encoder.categories_
        
        # Transform validation data
        encoder.transform(X_val)
        
        # Verify encoder was not refitted
        assert encoder.encoder is original_encoder
        assert np.array_equal(encoder.encoder.categories_[0], original_categories[0])
    
    def test_onehot_encoder_raises_error_if_not_fitted(self):
        """Test that transform raises error if encoder not fitted."""
        encoder = LeakageSafeOneHotEncoder()
        X = np.array([['A'], ['B']])
        
        with pytest.raises(ValueError, match="must be fitted before transform"):
            encoder.transform(X)


class TestPreprocessingPipeline:
    """Test that preprocessing pipeline maintains fitted transformers."""
    
    def test_pipeline_fits_transformers_on_training_only(self):
        """Test that all transformers are fit on training data only."""
        # Create training data
        X_train = pd.DataFrame({
            'num1': [1.0, 2.0, np.nan, 4.0],
            'num2': [5.0, 6.0, 7.0, 8.0],
            'cat1': ['A', 'B', 'A', 'C']
        })
        
        pipeline = PreprocessingPipeline()
        pipeline.fit(X_train, categorical_columns=['cat1'])
        
        # Verify transformers are fitted
        assert pipeline.is_fitted is True
        assert pipeline.imputer is not None
        assert pipeline.imputer.is_fitted is True
        assert 'cat1' in pipeline.label_encoders
        assert pipeline.label_encoders['cat1'].is_fitted is True
    
    def test_pipeline_reuses_fitted_transformers(self):
        """Test that fitted transformers are reused without refitting."""
        X_train = pd.DataFrame({
            'num1': [1.0, 2.0, 3.0],
            'cat1': ['X', 'Y', 'Z']
        })
        
        X_val = pd.DataFrame({
            'num1': [4.0, np.nan, 6.0],
            'cat1': ['X', 'W', 'Y']  # 'W' is unseen
        })
        
        pipeline = PreprocessingPipeline()
        pipeline.fit(X_train, categorical_columns=['cat1'])
        
        # Store original transformers
        original_imputer = pipeline.imputer
        original_encoder = pipeline.label_encoders['cat1']
        
        # Transform validation data
        X_val_transformed = pipeline.transform(X_val)
        
        # Verify transformers were not refitted
        assert pipeline.imputer is original_imputer
        assert pipeline.label_encoders['cat1'] is original_encoder
        
        # Verify unseen category was handled
        assert X_val_transformed['cat1'].iloc[1] == -1  # 'W' mapped to default
    
    def test_pipeline_imputer_uses_training_statistics(self):
        """Test that imputer uses statistics learned from training data."""
        X_train = pd.DataFrame({
            'num1': [1.0, 2.0, 3.0, 4.0],
            'num2': [10.0, 20.0, 30.0, 40.0]
        })
        
        X_val = pd.DataFrame({
            'num1': [np.nan, 100.0],
            'num2': [200.0, np.nan]
        })
        
        pipeline = PreprocessingPipeline()
        pipeline.fit(X_train, categorical_columns=[])
        
        X_val_transformed = pipeline.transform(X_val)
        
        # Imputed values should be based on training data scale (1-4, 10-40)
        # not validation data scale (100, 200)
        assert X_val_transformed['num1'].iloc[0] < 10  # Should be close to training scale
        assert X_val_transformed['num2'].iloc[1] < 100  # Should be close to training scale
    
    def test_pipeline_raises_error_if_not_fitted(self):
        """Test that transform raises error if pipeline not fitted."""
        pipeline = PreprocessingPipeline()
        X = pd.DataFrame({'num1': [1.0, 2.0]})
        
        with pytest.raises(ValueError, match="must be fitted before transform"):
            pipeline.transform(X)
    
    def test_pipeline_fit_transform(self):
        """Test fit_transform method."""
        X_train = pd.DataFrame({
            'num1': [1.0, np.nan, 3.0],
            'cat1': ['A', 'B', 'A']
        })
        
        pipeline = PreprocessingPipeline()
        X_transformed = pipeline.fit_transform(X_train, categorical_columns=['cat1'])
        
        assert pipeline.is_fitted is True
        assert not X_transformed['num1'].isna().any()
        assert X_transformed.shape[0] == X_train.shape[0]
    
    def test_pipeline_with_onehot_encoding(self):
        """Test pipeline with one-hot encoding option."""
        X_train = pd.DataFrame({
            'num1': [1.0, 2.0, 3.0],
            'cat1': ['A', 'B', 'A']
        })
        
        pipeline = PreprocessingPipeline()
        X_transformed = pipeline.fit_transform(
            X_train,
            categorical_columns=['cat1'],
            use_onehot=True
        )
        
        assert pipeline.is_fitted is True
        assert 'cat1' in pipeline.onehot_encoders
        # Original categorical column should be replaced with encoded columns
        assert 'cat1' not in X_transformed.columns
        assert any('cat1_' in col for col in X_transformed.columns)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
