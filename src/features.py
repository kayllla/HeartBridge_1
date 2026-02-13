"""
Sliding Window Feature Extraction Module
Extracts statistical features from multi-channel time series using 15-second sliding windows
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
from src.config import WINDOW_LENGTH, WINDOW_STEP
from src.simulate_data import SubjectData


def extract_window_features(
    signal: np.ndarray,
    time_axis: np.ndarray,
    window_start: float,
    window_end: float
) -> Dict[str, float]:
    """
    从信号中提取单个窗口的统计特征
    
    Args:
        signal: 信号数组
        time_axis: 对应的时间轴（秒）
        window_start: 窗口开始时间（秒）
        window_end: 窗口结束时间（秒）
    
    Returns:
        特征字典，包含10个统计量
    """
    # 找到窗口内的数据点
    mask = (time_axis >= window_start) & (time_axis < window_end)
    
    if not np.any(mask):
        # 如果没有数据点，返回NaN或0
        return {
            "first": np.nan,
            "last": np.nan,
            "max": np.nan,
            "min": np.nan,
            "mean": np.nan,
            "median": np.nan,
            "n_unique": 0,
            "sum": 0.0,
            "std": np.nan,
            "variance": np.nan,
        }
    
    window_data = signal[mask]
    
    # 如果信号采样率高于时间轴，需要插值或聚合
    if len(window_data) == 0:
        # 尝试从原始信号中提取（如果信号有独立的时间轴）
        # 这里假设 signal 和 time_axis 已经对齐
        window_data = signal[mask]
    
    if len(window_data) == 0:
        return {
            "first": np.nan,
            "last": np.nan,
            "max": np.nan,
            "min": np.nan,
            "mean": np.nan,
            "median": np.nan,
            "n_unique": 0,
            "sum": 0.0,
            "std": np.nan,
            "variance": np.nan,
        }
    
    features = {
        "first": float(window_data[0]),
        "last": float(window_data[-1]),
        "max": float(np.max(window_data)),
        "min": float(np.min(window_data)),
        "mean": float(np.mean(window_data)),
        "median": float(np.median(window_data)),
        "n_unique": int(len(np.unique(window_data))),
        "sum": float(np.sum(window_data)),
        "std": float(np.std(window_data)),
        "variance": float(np.var(window_data)),
    }
    
    return features


def resample_to_uniform_time(
    signal: np.ndarray,
    original_time: np.ndarray,
    target_time: np.ndarray,
    method: str = "mean"
) -> np.ndarray:
    """
    将信号重采样到统一的时间网格上
    
    Args:
        signal: 原始信号
        original_time: 原始时间轴（实际未使用，保留接口兼容性）
        target_time: 目标时间轴（秒）
        method: 聚合方法 ('mean', 'median', 'last')
    
    Returns:
        重采样后的信号
    """
    from scipy import interpolate
    
    # 如果信号长度与目标时间长度相同，直接返回
    if len(signal) == len(target_time):
        return signal.copy()
    
    # 创建原始时间轴（假设均匀分布）
    if original_time is None or len(original_time) != len(signal):
        original_time = np.linspace(target_time[0], target_time[-1], len(signal))
    
    # 使用线性插值
    if method == "mean" or method == "median":
        # 对于聚合方法，使用线性插值然后可以进一步处理
        f = interpolate.interp1d(original_time, signal, kind='linear', 
                                 bounds_error=False, fill_value='extrapolate')
        resampled = f(target_time)
    else:
        # 使用最近邻插值
        f = interpolate.interp1d(original_time, signal, kind='nearest',
                                 bounds_error=False, fill_value='extrapolate')
        resampled = f(target_time)
    
    return resampled


def extract_features_for_subject(subject_data: SubjectData) -> pd.DataFrame:
    """
    为单个受试者提取所有窗口的特征
    
    Args:
        subject_data: 受试者数据
    
    Returns:
        DataFrame，每行是一个15秒窗口，每列是一个特征
    """
    time_axis = subject_data.time
    duration = time_axis[-1]
    
    # 创建统一的时间网格（1秒分辨率）
    uniform_time = np.arange(0, duration + 1, 1.0)
    
    # 将各通道信号重采样到统一时间网格
    # 注意：BVP和ACC需要特殊处理，因为它们采样率更高
    bvp_resampled = resample_to_uniform_time(
        subject_data.bvp,
        np.linspace(time_axis[0], time_axis[-1], len(subject_data.bvp)),
        uniform_time,
        method="mean"
    )
    ibi_resampled = subject_data.ibi  # IBI已经是1秒分辨率
    eda_resampled = resample_to_uniform_time(
        subject_data.eda,
        np.linspace(time_axis[0], time_axis[-1], len(subject_data.eda)),
        uniform_time,
        method="mean"
    )
    acc_x_resampled = resample_to_uniform_time(
        subject_data.acc_x,
        np.linspace(time_axis[0], time_axis[-1], len(subject_data.acc_x)),
        uniform_time,
        method="mean"
    )
    acc_y_resampled = resample_to_uniform_time(
        subject_data.acc_y,
        np.linspace(time_axis[0], time_axis[-1], len(subject_data.acc_y)),
        uniform_time,
        method="mean"
    )
    acc_z_resampled = resample_to_uniform_time(
        subject_data.acc_z,
        np.linspace(time_axis[0], time_axis[-1], len(subject_data.acc_z)),
        uniform_time,
        method="mean"
    )
    
    # 生成滑动窗口
    window_starts = np.arange(0, duration - WINDOW_LENGTH + WINDOW_STEP, WINDOW_STEP)
    
    features_list = []
    
    for win_start in window_starts:
        win_end = win_start + WINDOW_LENGTH
        
        # 提取各通道特征
        bvp_feat = extract_window_features(bvp_resampled, uniform_time, win_start, win_end)
        ibi_feat = extract_window_features(ibi_resampled, uniform_time, win_start, win_end)
        eda_feat = extract_window_features(eda_resampled, uniform_time, win_start, win_end)
        acc_x_feat = extract_window_features(acc_x_resampled, uniform_time, win_start, win_end)
        acc_y_feat = extract_window_features(acc_y_resampled, uniform_time, win_start, win_end)
        acc_z_feat = extract_window_features(acc_z_resampled, uniform_time, win_start, win_end)
        
        # 合并特征，添加通道前缀
        window_features = {
            "subject_id": subject_data.subject_id,
            "window_start": win_start,
            "window_end": win_end,
        }
        
        for stat_name in ["first", "last", "max", "min", "mean", "median", "n_unique", "sum", "std", "variance"]:
            window_features[f"bvp_{stat_name}"] = bvp_feat[stat_name]
            window_features[f"ibi_{stat_name}"] = ibi_feat[stat_name]
            window_features[f"eda_{stat_name}"] = eda_feat[stat_name]
            window_features[f"acc_x_{stat_name}"] = acc_x_feat[stat_name]
            window_features[f"acc_y_{stat_name}"] = acc_y_feat[stat_name]
            window_features[f"acc_z_{stat_name}"] = acc_z_feat[stat_name]
        
        features_list.append(window_features)
    
    return pd.DataFrame(features_list)


def extract_features_for_cohort(cohort: List[SubjectData]) -> pd.DataFrame:
    """
    为整个队列提取特征
    
    Args:
        cohort: 受试者数据列表
    
    Returns:
        合并后的特征DataFrame
    """
    all_features = []
    
    for subject_data in cohort:
        subject_features = extract_features_for_subject(subject_data)
        all_features.append(subject_features)
    
    return pd.concat(all_features, ignore_index=True)
