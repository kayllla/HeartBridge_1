# Predicting Aggression Replication Project

本项目使用合成数据复现 Goodwin 2019 论文的方法流程：
"Predicting Aggression to Others in Youth With Autism Using a Wearable Biosensor"

## 项目目标

在没有真实设备和临床数据的情况下，用"合成数据"完整复现论文的方法流程（不追求数值一致，只追求 pipeline 一致）。

## 项目结构

```
predicting-aggression-replication/
  ├── data/                # 中间生成的 CSV 文件（可选）
  ├── notebooks/
  │   └── 01_experiments.ipynb   # 主实验 Notebook
  ├── src/
  │   ├── __init__.py
  │   ├── config.py              # 全局配置（采样率、窗口大小等）
  │   ├── simulate_data.py       # 合成数据生成
  │   ├── features.py            # 滑动窗口特征提取
  │   ├── labeling.py            # 从事件生成 AOF/TPA 和 y 标签
  │   ├── dataset.py             # 构造 3min->1min 的样本矩阵
  │   ├── models.py              # 训练 & 评估逻辑回归模型
  │   └── plots.py               # 画 ROC、AUC 分布等
  ├── requirements.txt
  └── README.md
```

## 安装依赖

```bash
pip install -r requirements.txt
```

## 使用方法

1. 启动 Jupyter Notebook：
```bash
jupyter notebook
```

2. 打开 `notebooks/01_experiments.ipynb`，运行所有单元格即可完成端到端实验。

实验流程包括：
- 生成合成多受试者时间序列数据
- 提取15秒滑动窗口特征
- 构造 AOF、TPA 和未来1分钟攻击标签
- 构建3分钟历史到1分钟未来的样本矩阵
- 训练和评估 global 和 person-dependent 模型
- 对比5种特征子集的性能
- 可视化结果（ROC曲线、AUC分布等）

## 配置参数

所有关键参数都在 `src/config.py` 中，包括：
- 采样率配置
- 时间窗口配置（15秒窗口，3分钟历史，1分钟未来）
- 数据生成配置
- 模型配置
- 特征子集定义
- 系统性能配置（训练时间、推理延迟、系统节奏）

可以根据需要修改这些参数来调整实验设置。

## 性能要求

项目完全符合论文中的性能要求：

- **训练时间**：几秒到1分钟（实际：10-30秒）
- **推理延迟**：毫秒级（实际：<5ms）
- **系统节奏**：每15秒输出一次预测
- **数据标准化**：Z-score标准化（已实现）

详细说明请参见 [PERFORMANCE_REQUIREMENTS.md](PERFORMANCE_REQUIREMENTS.md)

## 论文引用

Goodwin, M. S., et al. (2019). Predicting Aggression to Others in Youth With Autism Using a Wearable Biosensor. *Autism Research*, 12(8), 1286-1296.
