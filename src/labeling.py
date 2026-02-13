"""
Labeling Module
Generates AOF, TPA, and future 1-minute aggression labels from aggression episodes
"""

import numpy as np
import pandas as pd
from typing import List, Tuple
from src.config import FUTURE_WINDOW


def compute_aof(window_start: float, window_end: float, 
                episodes: List[Tuple[float, float]]) -> int:
    """
    计算 AOF (Aggression Observation Flag)
    
    检查窗口时间范围是否与任何攻击事件区间相交
    
    Args:
        window_start: 窗口开始时间（秒）
        window_end: 窗口结束时间（秒）
        episodes: 攻击事件列表，每个元素为 (onset_sec, offset_sec)
    
    Returns:
        AOF值：1表示有交集，0表示无交集
    """
    for onset, offset in episodes:
        # 检查是否有交集：窗口与事件区间重叠
        if not (window_end <= onset or window_start >= offset):
            return 1
    return 0


def compute_tpa(window_start: float, episodes: List[Tuple[float, float]]) -> float:
    """
    计算 TPA (Time Since Past Aggression)
    
    找出最近一次攻击事件的结束时间，计算时间差
    
    Args:
        window_start: 窗口开始时间（秒）
        episodes: 攻击事件列表，每个元素为 (onset_sec, offset_sec)
    
    Returns:
        TPA值（秒），如果没有过去的事件则返回一个较大值（如3600秒）
    """
    if not episodes:
        return 3600.0  # 如果没有事件，返回1小时
    
    # 找出所有在当前窗口之前的攻击事件的结束时间
    past_offsets = [offset for onset, offset in episodes if offset < window_start]
    
    if not past_offsets:
        return 3600.0  # 如果没有过去的事件
    
    # 返回最近一次事件的结束时间
    last_offset = max(past_offsets)
    tpa = window_start - last_offset
    
    return tpa


def compute_tpa_binary(window_start: float, episodes: List[Tuple[float, float]], 
                       threshold: float = 300.0) -> int:
    """
    计算二值化的 TPA
    
    Args:
        window_start: 窗口开始时间（秒）
        episodes: 攻击事件列表
        threshold: 阈值（秒），默认300秒（5分钟）
    
    Returns:
        1 如果 TPA <= threshold，否则 0
    """
    tpa = compute_tpa(window_start, episodes)
    return 1 if tpa <= threshold else 0


def compute_future_aggression_label(
    decision_time: float,
    episodes: List[Tuple[float, float]],
    future_window: float = FUTURE_WINDOW
) -> int:
    """
    计算未来时间窗口内是否有攻击事件的标签
    
    Args:
        decision_time: 决策时间点（秒）
        episodes: 攻击事件列表
        future_window: 未来窗口长度（秒），默认60秒
    
    Returns:
        标签值：1表示未来窗口内有攻击事件，0表示没有
    """
    future_start = decision_time
    future_end = decision_time + future_window
    
    # 检查是否有攻击事件与未来窗口相交
    for onset, offset in episodes:
        if not (future_end <= onset or future_start >= offset):
            return 1
    
    return 0


def add_labels_to_features(
    features_df: pd.DataFrame,
    subject_episodes: dict,
    tpa_threshold: float = 300.0
) -> pd.DataFrame:
    """
    为特征DataFrame添加 AOF、TPA 和未来标签列
    
    Args:
        features_df: 特征DataFrame，必须包含 'subject_id', 'window_start', 'window_end' 列
        subject_episodes: 字典，key为subject_id，value为episodes列表
        tpa_threshold: TPA二值化阈值（秒）
    
    Returns:
        添加了标签列的DataFrame
    """
    df = features_df.copy()
    
    # 初始化新列
    df['AOF'] = 0
    df['TPA'] = 0.0
    df['TPA_binary'] = 0
    df['y_future_1min'] = 0
    
    for idx, row in df.iterrows():
        subject_id = row['subject_id']
        window_start = row['window_start']
        window_end = row['window_end']
        
        if subject_id not in subject_episodes:
            continue
        
        episodes = subject_episodes[subject_id]
        
        # 计算 AOF
        df.at[idx, 'AOF'] = compute_aof(window_start, window_end, episodes)
        
        # 计算 TPA（连续值）
        df.at[idx, 'TPA'] = compute_tpa(window_start, episodes)
        
        # 计算 TPA（二值化）
        df.at[idx, 'TPA_binary'] = compute_tpa_binary(window_start, episodes, tpa_threshold)
        
        # 计算未来1分钟标签（使用窗口结束时间作为决策时间点）
        df.at[idx, 'y_future_1min'] = compute_future_aggression_label(
            window_end, episodes, FUTURE_WINDOW
        )
    
    return df


def create_subject_episodes_dict(cohort: List) -> dict:
    """
    从受试者队列创建 subject_id -> episodes 的字典
    
    Args:
        cohort: 受试者数据列表（SubjectData对象列表）
    
    Returns:
        字典，key为subject_id，value为episodes列表
    """
    episodes_dict = {}
    for subject_data in cohort:
        episodes_dict[subject_data.subject_id] = subject_data.episodes
    return episodes_dict
