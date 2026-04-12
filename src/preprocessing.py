"""
Leakage-safe preprocessing module.

All transformers are fit only on training data and applied unchanged to validation/test data.
"""

import numpy as np
import pandas as pd
from typing import Optional, Dict, Any, List
from sklearn.impute import KNNImputer
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler


class LeakageSafeKNNImputer:
    """
    KNN Imputer wrapper that fits only on training data.
    
    Ensures the imputation model is learned from training data only
    and applied unchanged to validation and test data.
    """
    
    def __init__(self, n_neighbors: int = 5, **kwargs):
        """
        Initialize the imputer.
        
        Args:
            n_neighbors: Number of neighbors for KNN imputation
            **kwargs: Additional arguments passed to KNNImputer
        """
        self.n_neighbors = n_neighbors
        self.kwargs = kwargs
        self.imputer: Optional[KNNImputer] = None
        self.is_fitted = False
        
    def fit(self, X: np.ndarray) -> 'LeakageSafeKNNImputer':
        """
        Fit the imputer on training data only.
        
        Args:
            X: Training data array
            
        Returns:
            self
        """
        # Count missing values before imputation
        n_missing = np.isnan(X).sum()
        if n_missing > 0:
            print(f"  KNN Imputation: Found {n_missing} missing values, fitting imputer...")
        
        self.imputer = KNNImputer(n_neighbors=self.n_neighbors, **self.kwargs)
        self.imputer.fit(X)
        self.is_fitted = True
        return self
        
    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Apply the fitted imputer to data.
        
        Args:
            X: Data to impute
            
        Returns:
            Imputed data
            
        Raises:
            ValueError: If imputer has not been fitted
        """
        if not self.is_fitted:
            raise ValueError("Imputer must be fitted before transform")
        
        # Count missing values before and after
        n_missing_before = np.isnan(X).sum()
        result = self.imputer.transform(X)
        n_missing_after = np.isnan(result).sum()
        
        if n_missing_before > 0:
            print(f"  KNN Imputation: Imputed {n_missing_before} missing values → {n_missing_after} remaining")
        
        return result
        
    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """
        Fit on training data and transform it.
        
        Args:
            X: Training data
            
        Returns:
            Imputed training data
        """
        return self.fit(X).transform(X)


class LeakageSafeStandardScaler:
    """
    StandardScaler wrapper that fits only on training data.
    
    Ensures scaling parameters (mean, std) are learned from training data only
    and applied unchanged to validation and test data.
    """
    
    def __init__(self):
        """Initialize the scaler."""
        self.scaler: Optional[StandardScaler] = None
        self.is_fitted = False
        
    def fit(self, X: np.ndarray) -> 'LeakageSafeStandardScaler':
        """
        Fit the scaler on training data only.
        
        Args:
            X: Training data array
            
        Returns:
            self
        """
        self.scaler = StandardScaler()
        self.scaler.fit(X)
        self.is_fitted = True
        return self
        
    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Apply the fitted scaler to data.
        
        Args:
            X: Data to scale
            
        Returns:
            Scaled data
            
        Raises:
            ValueError: If scaler has not been fitted
        """
        if not self.is_fitted:
            raise ValueError("Scaler must be fitted before transform")
        return self.scaler.transform(X)
        
    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """
        Fit on training data and transform it.
        
        Args:
            X: Training data
            
        Returns:
            Scaled training data
        """
        return self.fit(X).transform(X)


class LeakageSafeLabelEncoder:
    """
    Label encoder wrapper that fits only on training data.
    
    Handles unseen categories in validation/test data by mapping them to a default value.
    """
    
    def __init__(self, default_value: int = -1):
        """
        Initialize the encoder.
        
        Args:
            default_value: Value to use for unseen categories
        """
        self.default_value = default_value
        self.encoder: Optional[LabelEncoder] = None
        self.is_fitted = False
        self.known_classes: Optional[np.ndarray] = None
        
    def fit(self, y: np.ndarray) -> 'LeakageSafeLabelEncoder':
        """
        Fit the encoder on training data only.
        
        Args:
            y: Training labels/categories
            
        Returns:
            self
        """
        self.encoder = LabelEncoder()
        self.encoder.fit(y)
        self.known_classes = set(self.encoder.classes_)
        self.is_fitted = True
        return self
        
    def transform(self, y: np.ndarray) -> np.ndarray:
        """
        Apply the fitted encoder to data, mapping unseen categories to default value.
        
        Args:
            y: Data to encode
            
        Returns:
            Encoded data with unseen categories mapped to default_value
            
        Raises:
            ValueError: If encoder has not been fitted
        """
        if not self.is_fitted:
            raise ValueError("Encoder must be fitted before transform")
            
        # Handle unseen categories
        y_copy = np.array(y).copy()
        mask_unseen = ~np.isin(y_copy, list(self.known_classes))
        
        # Temporarily add unseen values to encoder to avoid errors
        if mask_unseen.any():
            y_copy[mask_unseen] = self.encoder.classes_[0]
            
        encoded = self.encoder.transform(y_copy)
        
        # Map unseen categories to default value
        if mask_unseen.any():
            encoded[mask_unseen] = self.default_value
            
        return encoded
        
    def fit_transform(self, y: np.ndarray) -> np.ndarray:
        """
        Fit on training data and transform it.
        
        Args:
            y: Training data
            
        Returns:
            Encoded training data
        """
        return self.fit(y).transform(y)


class LeakageSafeOneHotEncoder:
    """
    One-hot encoder wrapper that fits only on training data.
    
    Handles unseen categories in validation/test data by using all zeros.
    """
    
    def __init__(self, handle_unknown: str = 'ignore', sparse_output: bool = False, **kwargs):
        """
        Initialize the encoder.
        
        Args:
            handle_unknown: How to handle unknown categories ('ignore' recommended)
            sparse_output: Whether to return sparse matrix
            **kwargs: Additional arguments passed to OneHotEncoder
        """
        self.handle_unknown = handle_unknown
        self.sparse_output = sparse_output
        self.kwargs = kwargs
        self.encoder: Optional[OneHotEncoder] = None
        self.is_fitted = False
        
    def fit(self, X: np.ndarray) -> 'LeakageSafeOneHotEncoder':
        """
        Fit the encoder on training data only.
        
        Args:
            X: Training data
            
        Returns:
            self
        """
        self.encoder = OneHotEncoder(
            handle_unknown=self.handle_unknown,
            sparse_output=self.sparse_output,
            **self.kwargs
        )
        self.encoder.fit(X)
        self.is_fitted = True
        return self
        
    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Apply the fitted encoder to data.
        
        Args:
            X: Data to encode
            
        Returns:
            One-hot encoded data
            
        Raises:
            ValueError: If encoder has not been fitted
        """
        if not self.is_fitted:
            raise ValueError("Encoder must be fitted before transform")
        return self.encoder.transform(X)
        
    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """
        Fit on training data and transform it.
        
        Args:
            X: Training data
            
        Returns:
            One-hot encoded training data
        """
        return self.fit(X).transform(X)


class PreprocessingPipeline:
    """
    Leakage-safe preprocessing pipeline that stores fitted transformers.
    
    Ensures all preprocessing steps are fit only on training data and
    applied consistently to validation and test data.
    """
    
    def __init__(self):
        """Initialize the preprocessing pipeline."""
        self.imputer: Optional[LeakageSafeKNNImputer] = None
        self.scaler: Optional[LeakageSafeStandardScaler] = None
        self.label_encoders: Dict[str, LeakageSafeLabelEncoder] = {}
        self.onehot_encoders: Dict[str, LeakageSafeOneHotEncoder] = {}
        self.categorical_columns: List[str] = []
        self.numerical_columns: List[str] = []
        self.is_fitted = False
        
    def fit(
        self,
        X: pd.DataFrame,
        categorical_columns: Optional[List[str]] = None,
        use_onehot: bool = False,
        imputer_kwargs: Optional[Dict[str, Any]] = None
    ) -> 'PreprocessingPipeline':
        """
        Fit all preprocessing transformers on training data only.
        
        Args:
            X: Training data
            categorical_columns: List of categorical column names
            use_onehot: Whether to use one-hot encoding (vs label encoding)
            imputer_kwargs: Additional arguments for KNN imputer
            
        Returns:
            self
        """
        # Auto-detect categorical columns if not specified
        if categorical_columns is None:
            categorical_columns = []
        
        # Always detect object/string dtype columns and add them to categorical
        detected_categorical = X.select_dtypes(include=['object', 'category']).columns.tolist()
        categorical_columns = list(set(categorical_columns + detected_categorical))
            
        self.categorical_columns = categorical_columns
        self.numerical_columns = [col for col in X.columns if col not in categorical_columns]
        
        # Fit scaler on numerical columns (before imputation for better KNN distances)
        if self.numerical_columns:
            print(f"  Preprocessing: {len(self.numerical_columns)} numerical columns, {len(self.categorical_columns)} categorical columns")
            self.scaler = LeakageSafeStandardScaler()
            self.scaler.fit(np.nan_to_num(X[self.numerical_columns].values, nan=0.0))
            
            # Fit imputer on scaled numerical columns
            imputer_kwargs = imputer_kwargs or {}
            self.imputer = LeakageSafeKNNImputer(**imputer_kwargs)
            scaled_numerics = self.scaler.transform(
                np.nan_to_num(X[self.numerical_columns].values, nan=0.0)
            )
            # Restore NaN positions for imputer fitting
            nan_mask = np.isnan(X[self.numerical_columns].values)
            scaled_numerics[nan_mask] = np.nan
            self.imputer.fit(scaled_numerics)
        
        # Fit encoders on categorical columns
        for col in self.categorical_columns:
            if use_onehot:
                encoder = LeakageSafeOneHotEncoder()
                encoder.fit(X[[col]].values)
                self.onehot_encoders[col] = encoder
            else:
                encoder = LeakageSafeLabelEncoder()
                encoder.fit(X[col].values)
                self.label_encoders[col] = encoder
        
        self.is_fitted = True
        return self
        
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Apply fitted transformers to data.
        
        Args:
            X: Data to transform
            
        Returns:
            Transformed data
            
        Raises:
            ValueError: If pipeline has not been fitted
        """
        if not self.is_fitted:
            raise ValueError("Pipeline must be fitted before transform")
            
        X_transformed = X.copy()
        
        # Apply scaling then imputation to numerical columns
        if self.scaler is not None and self.imputer is not None and self.numerical_columns:
            raw_numerics = X[self.numerical_columns].values
            scaled = self.scaler.transform(np.nan_to_num(raw_numerics, nan=0.0))
            # Restore NaN positions for imputer
            nan_mask = np.isnan(raw_numerics)
            scaled[nan_mask] = np.nan
            imputed = self.imputer.transform(scaled)
            X_transformed[self.numerical_columns] = imputed
        
        # Apply encoding to categorical columns
        for col in self.categorical_columns:
            if col in self.label_encoders:
                X_transformed[col] = self.label_encoders[col].transform(X[col].values)
            elif col in self.onehot_encoders:
                # For one-hot encoding, we'd need to handle column expansion
                # This is a simplified version
                encoded = self.onehot_encoders[col].transform(X[[col]].values)
                # Drop original column and add encoded columns
                X_transformed = X_transformed.drop(columns=[col])
                encoded_df = pd.DataFrame(
                    encoded,
                    columns=[f"{col}_{i}" for i in range(encoded.shape[1])],
                    index=X_transformed.index
                )
                X_transformed = pd.concat([X_transformed, encoded_df], axis=1)
        
        return X_transformed
        
    def fit_transform(
        self,
        X: pd.DataFrame,
        categorical_columns: Optional[List[str]] = None,
        use_onehot: bool = False,
        imputer_kwargs: Optional[Dict[str, Any]] = None
    ) -> pd.DataFrame:
        """
        Fit on training data and transform it.
        
        Args:
            X: Training data
            categorical_columns: List of categorical column names
            use_onehot: Whether to use one-hot encoding (vs label encoding)
            imputer_kwargs: Additional arguments for KNN imputer
            
        Returns:
            Transformed training data
        """
        return self.fit(X, categorical_columns, use_onehot, imputer_kwargs).transform(X)
