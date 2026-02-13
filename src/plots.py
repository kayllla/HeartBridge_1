"""
可视化模块
绘制ROC曲线、AUC分布等图表
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List
from sklearn.metrics import roc_curve, roc_auc_score


def plot_roc_curve(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    title: str = "ROC Curve",
    ax=None
):
    """
    绘制ROC曲线
    
    Args:
        y_true: 真实标签
        y_pred_proba: 预测概率
        title: 图表标题
        ax: matplotlib轴对象（可选）
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))
    
    fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)
    auc = roc_auc_score(y_true, y_pred_proba)
    
    ax.plot(fpr, tpr, linewidth=2, label=f'ROC curve (AUC = {auc:.3f})')
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random classifier')
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    return ax


def plot_auc_distribution(
    auc_scores: List[float],
    title: str = "AUC Distribution",
    ax=None
):
    """
    绘制AUC分布直方图
    
    Args:
        auc_scores: AUC分数列表
        title: 图表标题
        ax: matplotlib轴对象（可选）
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))
    
    auc_scores = [a for a in auc_scores if not np.isnan(a)]
    
    if len(auc_scores) == 0:
        ax.text(0.5, 0.5, 'No valid AUC scores', 
                ha='center', va='center', transform=ax.transAxes)
        return ax
    
    ax.hist(auc_scores, bins=20, edgecolor='black', alpha=0.7)
    ax.axvline(np.mean(auc_scores), color='red', linestyle='--', 
               linewidth=2, label=f'Mean = {np.mean(auc_scores):.3f}')
    ax.set_xlabel('AUC Score', fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')
    
    return ax


def plot_auc_boxplot(
    person_dependent_results: Dict,
    title: str = "Person-Dependent Model AUC Distribution",
    ax=None
):
    """
    绘制person-dependent模型的AUC箱线图
    
    Args:
        person_dependent_results: train_person_dependent_models的返回结果
        title: 图表标题
        ax: matplotlib轴对象（可选）
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))
    
    subject_results = person_dependent_results["subject_results"]
    aucs = [result["auc_mean"] for result in subject_results.values() 
            if not np.isnan(result["auc_mean"])]
    
    if len(aucs) == 0:
        ax.text(0.5, 0.5, 'No valid AUC scores', 
                ha='center', va='center', transform=ax.transAxes)
        return ax
    
    ax.boxplot(aucs, vert=True, patch_artist=True,
               boxprops=dict(facecolor='lightblue', alpha=0.7),
               medianprops=dict(color='red', linewidth=2))
    ax.set_ylabel('AUC Score', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    # 添加统计信息
    mean_auc = np.mean(aucs)
    std_auc = np.std(aucs)
    ax.text(0.02, 0.98, f'Mean: {mean_auc:.3f}\nStd: {std_auc:.3f}',
            transform=ax.transAxes, fontsize=10,
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    return ax


def plot_feature_subset_comparison(
    results_df,
    title: str = "Feature Subset Performance Comparison",
    figsize=(12, 6)
):
    """
    绘制不同特征子集的AUC对比条形图
    
    Args:
        results_df: evaluate_feature_subsets返回的DataFrame
        title: 图表标题
        figsize: 图表大小
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    
    x = np.arange(len(results_df))
    width = 0.35
    
    # Global模型对比
    ax1.bar(x - width/2, results_df['global_auc_mean'], width,
           label='Global Model', alpha=0.8, color='steelblue')
    ax1.errorbar(x - width/2, results_df['global_auc_mean'],
                yerr=results_df['global_auc_std'], fmt='none', color='black', capsize=5)
    
    # Person-dependent模型对比
    ax1.bar(x + width/2, results_df['person_dependent_auc_mean'], width,
           label='Person-Dependent Model', alpha=0.8, color='coral')
    ax1.errorbar(x + width/2, results_df['person_dependent_auc_mean'],
                yerr=results_df['person_dependent_auc_std'], fmt='none', color='black', capsize=5)
    
    ax1.set_xlabel('Feature Subset', fontsize=12)
    ax1.set_ylabel('AUC Score', fontsize=12)
    ax1.set_title('Global vs Person-Dependent Models', fontsize=12, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(results_df['subset'], rotation=45, ha='right')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3, axis='y')
    ax1.set_ylim([0, 1.1])
    
    # 仅显示Person-dependent模型的详细对比
    ax2.bar(x, results_df['person_dependent_auc_mean'], alpha=0.8, color='coral')
    ax2.errorbar(x, results_df['person_dependent_auc_mean'],
                yerr=results_df['person_dependent_auc_std'], fmt='none', color='black', capsize=5)
    ax2.set_xlabel('Feature Subset', fontsize=12)
    ax2.set_ylabel('AUC Score', fontsize=12)
    ax2.set_title('Person-Dependent Model Only', fontsize=12, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(results_df['subset'], rotation=45, ha='right')
    ax2.grid(True, alpha=0.3, axis='y')
    ax2.set_ylim([0, 1.1])
    
    plt.suptitle(title, fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    return fig


def plot_cv_roc_curves(
    global_result: Dict,
    X: np.ndarray,
    y: np.ndarray,
    cv_folds: int = 5,
    random_state: int = 42
):
    """
    绘制交叉验证中每一折的ROC曲线
    
    Args:
        global_result: train_global_model的返回结果
        X: 特征矩阵
        y: 标签数组
        cv_folds: 交叉验证折数
        random_state: 随机种子
    """
    from sklearn.model_selection import StratifiedKFold
    from sklearn.linear_model import LogisticRegression
    from src.config import L2_REGULARIZATION
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    
    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        model = LogisticRegression(
            penalty='l2',
            solver='lbfgs',
            max_iter=1000,
            class_weight='balanced',
            C=L2_REGULARIZATION,
            random_state=random_state
        )
        
        model.fit(X_train, y_train)
        y_pred_proba = model.predict_proba(X_val)[:, 1]
        
        try:
            fpr, tpr, _ = roc_curve(y_val, y_pred_proba)
            auc = roc_auc_score(y_val, y_pred_proba)
            ax.plot(fpr, tpr, alpha=0.6, linewidth=1, 
                   label=f'Fold {fold_idx+1} (AUC = {auc:.3f})')
        except ValueError:
            continue
    
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random classifier')
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title('Cross-Validation ROC Curves', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', fontsize=9)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig
