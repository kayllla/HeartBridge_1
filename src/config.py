"""
全局配置参数
所有关键参数集中管理，方便修改实验设置
"""

# 采样率配置（Hz）
SAMPLING_RATES = {
    "bvp": 64,
    "ibi": 1,  # IBI 通常以事件形式记录，这里简化为每秒一个值
    "eda": 4,
    "acc": 32,
}

# 时间窗口配置（秒）
WINDOW_LENGTH = 15  # 滑动窗口长度
WINDOW_STEP = 15    # 滑动窗口步长
HISTORY_WINDOW = 180  # 过去3分钟（180秒）
FUTURE_WINDOW = 60    # 未来1分钟（60秒）

# 数据生成配置
N_SUBJECTS = 20  # 默认生成20个受试者
OBSERVATION_DURATION_MIN = 120  # 每个受试者观测时长（分钟）
OBSERVATION_DURATION_MAX = 240  # 每个受试者观测时长（分钟）

# 攻击事件配置
EPISODES_PER_SUBJECT_MIN = 10
EPISODES_PER_SUBJECT_MAX = 50
EPISODE_DURATION_MIN = 10  # 秒
EPISODE_DURATION_MAX = 60  # 秒
MIN_INTERVAL_BETWEEN_EPISODES = 60  # 秒

# 模型配置
CV_FOLDS = 5  # 交叉验证折数
RANDOM_STATE = 42
L2_REGULARIZATION = 1.0  # C参数（sklearn中C=1/alpha，所以这里用C值）

# 系统性能配置
SYSTEM_CADENCE = 15  # 系统反应节奏：每15秒输出一次预测（秒）
TRAINING_TIME_TARGET = 60  # 训练时间目标：几秒到1分钟
INFERENCE_LATENCY_TARGET_MS = 10  # 推理延迟目标：毫秒级（<10ms）

# 数据预处理配置
APPLY_Z_SCORE_NORMALIZATION = True  # 是否应用Z-score标准化（论文要求）

# 特征子集定义
FEATURE_SUBSETS = {
    "a": "temporal",  # 仅 AOF, TPA
    "b": "motion",    # 仅 ACC 特征
    "c": "physiological",  # 仅 BVP, IBI, EDA
    "d": "physiological_motion",  # physiological + motion
    "e": "all",  # 所有特征包括 temporal
}

# 信号生成参数
BVP_BASE_FREQ = 1.0  # 基础心率频率（Hz）
BVP_NOISE_SCALE = 0.1
IBI_MEAN = 0.8  # 秒
IBI_STD = 0.05
EDA_BASELINE = 0.5
EDA_NOISE_SCALE = 0.1
ACC_NOISE_SCALE = 0.05
ACC_EPISODE_AMPLITUDE = 2.0  # 攻击事件时加速度的增强幅度
