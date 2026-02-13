"""
Dataset Construction Module
Constructs sample matrix from "3-minute history -> 1-minute future" pattern
"""

import numpy as np
import pandas as pd
from typing import List, Tuple, Dict
from src.config import HISTORY_WINDOW, WINDOW_STEP, FEATURE_SUBSETS


def construct_samples(
    features_df: pd.DataFrame,
    history_window: float = HISTORY_WINDOW
) -> Tuple[np.ndarray, np.ndarray, List[str], List[str]]:
    """
    Construct sample matrix from feature DataFrame (optimized version)
    
    For each decision time point, collect all window features from past 3 minutes,
    concatenate into a single feature vector
    
    Args:
        features_df: Feature DataFrame, must contain all feature columns and label columns
        history_window: History window length (seconds), default 180 seconds
    
    Returns:
        X: Feature matrix (n_samples, n_features)
        y: Label array (n_samples,)
        subject_ids: List of subject_id for each sample
        feature_names: List of feature names
    """
    # Get all feature columns (exclude metadata columns)
    exclude_cols = ['subject_id', 'window_start', 'window_end', 'AOF', 'TPA', 
                   'TPA_binary', 'y_future_1min']
    feature_cols = [col for col in features_df.columns if col not in exclude_cols]
    
    # Calculate expected number of windows
    expected_windows = int(history_window / WINDOW_STEP)
    n_features_per_window = len(feature_cols)
    n_temporal_features = 2  # AOF, TPA
    total_features_per_sample = expected_windows * n_features_per_window + n_temporal_features
    
    # Process by subject_id groups
    all_samples = []
    all_labels = []
    all_subject_ids = []
    
    # Pre-sort entire DataFrame
    features_df = features_df.sort_values(['subject_id', 'window_start']).reset_index(drop=True)
    
    for subject_id in features_df['subject_id'].unique():
        subject_mask = features_df['subject_id'] == subject_id
        subject_df = features_df[subject_mask].copy()
        
        if len(subject_df) == 0:
            continue
        
        # Convert to numpy arrays for better performance
        window_starts = subject_df['window_start'].values
        window_ends = subject_df['window_end'].values
        feature_matrix = subject_df[feature_cols].values  # (n_windows, n_features_per_window)
        aof_values = subject_df['AOF'].values
        tpa_values = subject_df['TPA'].values
        y_values = subject_df['y_future_1min'].values
        
        # Create samples for each window
        for i in range(len(subject_df)):
            decision_time = window_ends[i]
            history_start = decision_time - history_window
            
            # Find indices of history windows (vectorized operation)
            history_mask = (window_starts >= history_start) & (window_ends <= decision_time)
            history_indices = np.where(history_mask)[0]
            
            if len(history_indices) == 0:
                continue  # Skip samples without sufficient history
            
            # Extract features from history windows
            history_features = feature_matrix[history_indices]  # (n_history_windows, n_features_per_window)
            
            # If insufficient windows, pad with NaN
            if len(history_indices) < expected_windows:
                # Create padding array
                n_missing = expected_windows - len(history_indices)
                padding = np.full((n_missing, n_features_per_window), np.nan)
                history_features = np.vstack([padding, history_features])
            elif len(history_indices) > expected_windows:
                # If more than expected, take only the most recent expected_windows
                history_features = history_features[-expected_windows:]
            
            # Flatten history features
            flattened_features = history_features.flatten()  # (expected_windows * n_features_per_window,)
            
            # Add temporal features
            sample = np.concatenate([
                flattened_features,
                [aof_values[i], tpa_values[i]]
            ])
            
            all_samples.append(sample)
            all_labels.append(y_values[i])
            all_subject_ids.append(subject_id)
    
    # Convert to numpy arrays
    if len(all_samples) == 0:
        # If no samples, return empty arrays
        X = np.empty((0, total_features_per_sample))
        y = np.array([])
        subject_ids = []
    else:
        X = np.array(all_samples)
        y = np.array(all_labels)
        subject_ids = all_subject_ids
    
    # Build feature name list
    feature_names = []
    for i in range(expected_windows):
        for col in feature_cols:
            feature_names.append(f"window_{i}_{col}")
    feature_names.extend(['AOF', 'TPA'])
    
    return X, y, subject_ids, feature_names


def select_feature_subset(
    X: np.ndarray,
    feature_names: List[str],
    subset_type: str
) -> Tuple[np.ndarray, List[str]]:
    """
    根据特征子集类型选择相应的特征
    
    Args:
        X: 特征矩阵
        feature_names: 特征名称列表
        subset_type: 子集类型 ('temporal', 'motion', 'physiological', 
                  'physiological_motion', 'all')
    
    Returns:
        选择后的特征矩阵和特征名称列表
    """
    if subset_type == "all":
        return X, feature_names
    
    # 定义各通道的前缀
    temporal_features = ['AOF', 'TPA']
    motion_features = ['acc_x', 'acc_y', 'acc_z']
    physiological_features = ['bvp', 'ibi', 'eda']
    
    selected_indices = []
    selected_names = []
    
    for i, name in enumerate(feature_names):
        # 检查是否属于当前子集
        is_temporal = any(tf in name for tf in temporal_features)
        is_motion = any(mf in name for mf in motion_features)
        is_physiological = any(pf in name for pf in physiological_features)
        
        if subset_type == "temporal" and is_temporal:
            selected_indices.append(i)
            selected_names.append(name)
        elif subset_type == "motion" and is_motion:
            selected_indices.append(i)
            selected_names.append(name)
        elif subset_type == "physiological" and is_physiological:
            selected_indices.append(i)
            selected_names.append(name)
        elif subset_type == "physiological_motion" and (is_physiological or is_motion):
            selected_indices.append(i)
            selected_names.append(name)
    
    X_selected = X[:, selected_indices]
    return X_selected, selected_names


def prepare_dataset(
    features_df: pd.DataFrame,
    subset_type: str = "all",
    apply_scaling: bool = True,
    scaler=None
) -> Tuple[np.ndarray, np.ndarray, List[str], List[str], object]:
    """
    Convenience function to prepare dataset
    
    Args:
        features_df: Feature DataFrame
        subset_type: Feature subset type
        apply_scaling: Whether to apply Z-score normalization
        scaler: Pre-trained scaler (if provided, use it for transformation; otherwise train new scaler)
    
    Returns:
        X, y, subject_ids, feature_names, scaler
    """
    from sklearn.preprocessing import StandardScaler
    
    X, y, subject_ids, feature_names = construct_samples(features_df)
    
    if subset_type != "all":
        X, feature_names = select_feature_subset(X, feature_names, subset_type)
    
    # Handle NaN values (fill with 0 or remove)
    # Here we choose to fill with 0, but more sophisticated handling may be needed in practice
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Apply Z-score normalization (paper requirement)
    if apply_scaling:
        if scaler is None:
            # Train new scaler
            scaler = StandardScaler()
            X = scaler.fit_transform(X)
        else:
            # Use pre-trained scaler for transformation
            X = scaler.transform(X)
    else:
        scaler = None
    
    return X, y, subject_ids, feature_names, scaler
