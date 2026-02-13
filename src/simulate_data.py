"""
Synthetic Data Generation Module
Simulates multi-subject multi-channel time series data and aggression episodes
"""

import numpy as np
import random
from typing import List, Tuple, Dict
from dataclasses import dataclass
from src.config import (
    SAMPLING_RATES,
    OBSERVATION_DURATION_MIN,
    OBSERVATION_DURATION_MAX,
    EPISODES_PER_SUBJECT_MIN,
    EPISODES_PER_SUBJECT_MAX,
    EPISODE_DURATION_MIN,
    EPISODE_DURATION_MAX,
    MIN_INTERVAL_BETWEEN_EPISODES,
    BVP_BASE_FREQ,
    BVP_NOISE_SCALE,
    IBI_MEAN,
    IBI_STD,
    EDA_BASELINE,
    EDA_NOISE_SCALE,
    ACC_NOISE_SCALE,
    ACC_EPISODE_AMPLITUDE,
)


@dataclass
class SubjectData:
    """Subject data structure"""
    subject_id: str
    time: np.ndarray  # Unified time axis (seconds)
    bvp: np.ndarray
    ibi: np.ndarray
    eda: np.ndarray
    acc_x: np.ndarray
    acc_y: np.ndarray
    acc_z: np.ndarray
    episodes: List[Tuple[float, float]]  # list of (onset_sec, offset_sec)


def generate_bvp(time_axis: np.ndarray, episodes: List[Tuple[float, float]], 
                 sampling_rate: int) -> np.ndarray:
    """
    Generate BVP (Blood Volume Pulse) signal
    
    Args:
        time_axis: Time axis (seconds)
        episodes: List of aggression episodes
        sampling_rate: Sampling rate (Hz)
    
    Returns:
        BVP signal array
    """
    # Create high sampling rate time axis
    dt = 1.0 / sampling_rate
    t_high = np.arange(time_axis[0], time_axis[-1] + dt, dt)
    
    # Base heart rate signal (sinusoidal)
    heart_rate = BVP_BASE_FREQ + 0.2 * np.sin(2 * np.pi * 0.001 * t_high)
    signal = np.sin(2 * np.pi * heart_rate * t_high)
    
    # Increase heart rate variation during aggression episodes
    for onset, offset in episodes:
        mask = (t_high >= onset) & (t_high <= offset)
        signal[mask] += 0.3 * np.sin(2 * np.pi * 1.5 * heart_rate[mask] * t_high[mask])
    
    # Add Gaussian noise
    signal += np.random.normal(0, BVP_NOISE_SCALE, size=len(signal))
    
    return signal


def generate_ibi(time_axis: np.ndarray, episodes: List[Tuple[float, float]]) -> np.ndarray:
    """
    Generate IBI (Inter-Beat Interval) signal
    
    Args:
        time_axis: Time axis (seconds)
        episodes: List of aggression episodes
    
    Returns:
        IBI signal array (one value per second)
    """
    # Base IBI sequence
    ibi = np.random.normal(loc=IBI_MEAN, scale=IBI_STD, size=len(time_axis))
    
    # Shorten IBI during aggression episodes (faster heart rate)
    for onset, offset in episodes:
        mask = (time_axis >= onset) & (time_axis <= offset)
        ibi[mask] *= 0.85  # Reduce by ~15%
    
    # Smoothing
    from scipy.ndimage import uniform_filter1d
    ibi = uniform_filter1d(ibi, size=3, mode='nearest')
    
    return ibi


def generate_eda(time_axis: np.ndarray, episodes: List[Tuple[float, float]], 
                 sampling_rate: int) -> np.ndarray:
    """
    Generate EDA (Electrodermal Activity) signal
    
    Args:
        time_axis: Time axis (seconds)
        episodes: List of aggression episodes
        sampling_rate: Sampling rate (Hz)
    
    Returns:
        EDA signal array
    """
    dt = 1.0 / sampling_rate
    t_high = np.arange(time_axis[0], time_axis[-1] + dt, dt)
    
    # Random walk baseline
    n_samples = len(t_high)
    signal = np.cumsum(np.random.normal(0, EDA_NOISE_SCALE, n_samples)) + EDA_BASELINE
    
    # Add spikes during aggression episodes
    for onset, offset in episodes:
        mask = (t_high >= onset) & (t_high <= offset)
        # Add pulse at episode start
        pulse_start = np.argmax(t_high >= onset)
        pulse_duration = min(10, len(t_high) - pulse_start)  # Max 10 seconds
        pulse = np.exp(-np.arange(pulse_duration) / 2.0) * 0.5
        end_idx = min(pulse_start + pulse_duration, len(signal))
        signal[pulse_start:end_idx] += pulse[:end_idx - pulse_start]
    
    # Ensure non-negative
    signal = np.maximum(signal, 0.1)
    
    return signal


def generate_acc(time_axis: np.ndarray, episodes: List[Tuple[float, float]], 
                 sampling_rate: int, axis: str) -> np.ndarray:
    """
    Generate acceleration signal (ACCx, ACCy, ACCz)
    
    Args:
        time_axis: Time axis (seconds)
        episodes: List of aggression episodes
        sampling_rate: Sampling rate (Hz)
        axis: 'x', 'y', or 'z'
    
    Returns:
        Acceleration signal array
    """
    dt = 1.0 / sampling_rate
    t_high = np.arange(time_axis[0], time_axis[-1] + dt, dt)
    
    # Normal state: small noise
    signal = np.random.normal(0, ACC_NOISE_SCALE, size=len(t_high))
    
    # During aggression episodes: add high-frequency components (simulate violent movements)
    for onset, offset in episodes:
        mask = (t_high >= onset) & (t_high <= offset)
        # High-frequency oscillation simulates violent movements
        freq = 5.0 + np.random.uniform(-1, 1)  # Around 5Hz
        amplitude = ACC_EPISODE_AMPLITUDE * np.random.uniform(0.8, 1.2)
        signal[mask] += amplitude * np.sin(2 * np.pi * freq * t_high[mask])
        # Add random shocks
        n_shocks = np.random.randint(3, 8)
        for _ in range(n_shocks):
            shock_time = np.random.uniform(onset, offset)
            shock_idx = np.argmin(np.abs(t_high - shock_time))
            if 0 <= shock_idx < len(signal):
                signal[shock_idx] += amplitude * np.random.uniform(0.5, 1.5)
    
    return signal


def generate_episodes(duration_sec: float, 
                     n_episodes_min: int, 
                     n_episodes_max: int) -> List[Tuple[float, float]]:
    """
    Generate aggression episode list for a single subject
    
    Args:
        duration_sec: Total observation duration (seconds)
        n_episodes_min: Minimum number of episodes
        n_episodes_max: Maximum number of episodes
    
    Returns:
        List of episodes, each element is (onset_sec, offset_sec)
    """
    n_episodes = np.random.randint(n_episodes_min, n_episodes_max + 1)
    episodes = []
    
    # Ensure sufficient interval between episodes
    available_time = duration_sec - (n_episodes * (EPISODE_DURATION_MAX + MIN_INTERVAL_BETWEEN_EPISODES))
    if available_time < 0:
        # If not enough time, reduce number of episodes
        n_episodes = max(1, int(duration_sec / (EPISODE_DURATION_MAX + MIN_INTERVAL_BETWEEN_EPISODES)))
        available_time = duration_sec
    
    # Randomly generate episode time points
    episode_starts = np.sort(np.random.uniform(0, available_time, n_episodes))
    
    for start in episode_starts:
        duration = np.random.uniform(EPISODE_DURATION_MIN, EPISODE_DURATION_MAX)
        onset = start
        offset = min(onset + duration, duration_sec)
        episodes.append((onset, offset))
    
    return episodes


def simulate_subject(subject_id: str, random_seed: int = None) -> SubjectData:
    """
    Simulate data for a single subject
    
    Args:
        subject_id: Subject ID
        random_seed: Random seed (optional)
    
    Returns:
        SubjectData object
    """
    if random_seed is not None:
        np.random.seed(random_seed)
        random.seed(random_seed)
    
    # Randomly generate observation duration (convert minutes to seconds)
    duration_min = np.random.uniform(OBSERVATION_DURATION_MIN, OBSERVATION_DURATION_MAX)
    duration_sec = int(duration_min * 60)
    
    # Generate aggression episodes
    episodes = generate_episodes(duration_sec, EPISODES_PER_SUBJECT_MIN, EPISODES_PER_SUBJECT_MAX)
    
    # Create unified time axis (in seconds, 1 second resolution)
    time_axis = np.arange(0, duration_sec, 1.0)
    
    # Generate signals for each channel
    bvp = generate_bvp(time_axis, episodes, SAMPLING_RATES["bvp"])
    ibi = generate_ibi(time_axis, episodes)
    eda = generate_eda(time_axis, episodes, SAMPLING_RATES["eda"])
    acc_x = generate_acc(time_axis, episodes, SAMPLING_RATES["acc"], "x")
    acc_y = generate_acc(time_axis, episodes, SAMPLING_RATES["acc"], "y")
    acc_z = generate_acc(time_axis, episodes, SAMPLING_RATES["acc"], "z")
    
    return SubjectData(
        subject_id=subject_id,
        time=time_axis,
        bvp=bvp,
        ibi=ibi,
        eda=eda,
        acc_x=acc_x,
        acc_y=acc_y,
        acc_z=acc_z,
        episodes=episodes
    )


def simulate_cohort(n_subjects: int, random_seed: int = 42) -> List[SubjectData]:
    """
    Simulate data for a cohort of subjects
    
    Args:
        n_subjects: Number of subjects
        random_seed: Global random seed
    
    Returns:
        List of subject data
    """
    np.random.seed(random_seed)
    random.seed(random_seed)
    
    cohort = []
    for i in range(n_subjects):
        subject_id = f"subject_{i+1:03d}"
        # Use different random seed for each subject
        subject_seed = random_seed + i if random_seed is not None else None
        subject_data = simulate_subject(subject_id, subject_seed)
        cohort.append(subject_data)
    
    return cohort
