"""
Model Training and Evaluation Module
Implements global and person-dependent Ridge Logistic Regression models
"""

import numpy as np
import pandas as pd
from typing import List, Tuple, Dict
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, roc_curve, accuracy_score
from src.config import CV_FOLDS, RANDOM_STATE, L2_REGULARIZATION


def train_global_model(
    X: np.ndarray,
    y: np.ndarray,
    cv_folds: int = CV_FOLDS,
    random_state: int = RANDOM_STATE,
    C: float = L2_REGULARIZATION,
    scaler=None
) -> Dict:
    """
    Train and evaluate global model (all subjects data mixed)
    
    Args:
        X: Feature matrix (n_samples, n_features)
        y: Label array (n_samples,)
        cv_folds: Number of cross-validation folds
        random_state: Random seed
        C: L2 regularization parameter (in sklearn, C=1/alpha)
        scaler: Pre-trained scaler (optional)
    
    Returns:
        Dictionary containing evaluation results including:
        - auc_mean: Mean AUC across CV folds
        - auc_std: Standard deviation of AUC
        - accuracy_mean: Mean accuracy across CV folds
        - accuracy_std: Standard deviation of accuracy
        - model: Trained final model
        - scaler: StandardScaler used for normalization
        - cv_results: Detailed CV results
    
    Note on Accuracy:
        Accuracy = (TP + TN) / (TP + TN + FP + FN)
        Where:
        - TP (True Positives): Correctly predicted aggression events
        - TN (True Negatives): Correctly predicted non-aggression
        - FP (False Positives): Incorrectly predicted aggression
        - FN (False Negatives): Missed aggression events
        
        Accuracy measures the overall correctness of predictions.
        For imbalanced datasets (like this one with ~20% positive samples),
        accuracy can be misleading - AUC is more informative.
    """
    # Check data validity
    if len(np.unique(y)) < 2:
        return {
            "auc_mean": np.nan,
            "auc_std": np.nan,
            "accuracy_mean": np.nan,
            "accuracy_std": np.nan,
            "auc_scores": [],
            "accuracy_scores": [],
            "model": None,
            "scaler": scaler,
            "cv_results": []
        }
    
    # Initialize cross-validation
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    
    auc_scores = []
    accuracy_scores = []
    cv_results = []
    
    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        # Train model
        model = LogisticRegression(
            penalty='l2',
            solver='lbfgs',
            max_iter=1000,
            class_weight='balanced',
            C=C,
            random_state=random_state
        )
        
        model.fit(X_train, y_train)
        
        # Predict probabilities and binary predictions
        y_pred_proba = model.predict_proba(X_val)[:, 1]
        y_pred = model.predict(X_val)
        
        # Calculate AUC
        try:
            auc = roc_auc_score(y_val, y_pred_proba)
            auc_scores.append(auc)
        except ValueError:
            # Skip if validation set has only one class
            continue
        
        # Calculate Accuracy
        # Accuracy = (TP + TN) / (TP + TN + FP + FN)
        # It measures the proportion of correct predictions
        accuracy = accuracy_score(y_val, y_pred)
        accuracy_scores.append(accuracy)
        
        cv_results.append({
            "fold": fold_idx,
            "auc": auc,
            "accuracy": accuracy,
            "n_train": len(X_train),
            "n_val": len(X_val)
        })
    
    # Train final model (using all data)
    final_model = LogisticRegression(
        penalty='l2',
        solver='lbfgs',
        max_iter=1000,
        class_weight='balanced',
        C=C,
        random_state=random_state
    )
    final_model.fit(X, y)
    
    result = {
        "auc_mean": np.mean(auc_scores) if auc_scores else np.nan,
        "auc_std": np.std(auc_scores) if auc_scores else np.nan,
        "accuracy_mean": np.mean(accuracy_scores) if accuracy_scores else np.nan,
        "accuracy_std": np.std(accuracy_scores) if accuracy_scores else np.nan,
        "auc_scores": auc_scores,
        "accuracy_scores": accuracy_scores,
        "model": final_model,
        "scaler": scaler,  # Save scaler for inference
        "cv_results": cv_results
    }
    
    return result


def train_person_dependent_models(
    X: np.ndarray,
    y: np.ndarray,
    subject_ids: List[str],
    cv_folds: int = CV_FOLDS,
    random_state: int = RANDOM_STATE,
    C: float = L2_REGULARIZATION
) -> Dict:
    """
    Train and evaluate person-dependent models (each subject trained separately)
    
    Args:
        X: Feature matrix
        y: Label array
        subject_ids: List of subject_id for each sample
        cv_folds: Number of cross-validation folds
        random_state: Random seed
        C: L2 regularization parameter
    
    Returns:
        Dictionary containing evaluation results for each subject
    """
    subject_results = {}
    all_aucs = []
    
    unique_subjects = np.unique(subject_ids)
    
    for subject_id in unique_subjects:
        # 提取该受试者的数据
        mask = np.array(subject_ids) == subject_id
        X_subject = X[mask]
        y_subject = y[mask]
        
        # Check if there are enough samples and classes
        if len(X_subject) < cv_folds or len(np.unique(y_subject)) < 2:
            subject_results[subject_id] = {
                "auc_mean": np.nan,
                "auc_std": np.nan,
                "accuracy_mean": np.nan,
                "accuracy_std": np.nan,
                "auc_scores": [],
                "accuracy_scores": [],
                "n_samples": len(X_subject),
                "model": None
            }
            continue
        
        # If too few samples, use simple train/test split
        if len(X_subject) < cv_folds * 2:
            # Simple split: 80% train, 20% test
            split_idx = int(0.8 * len(X_subject))
            indices = np.arange(len(X_subject))
            np.random.seed(random_state)
            np.random.shuffle(indices)
            
            train_idx = indices[:split_idx]
            val_idx = indices[split_idx:]
            
            X_train = X_subject[train_idx]
            X_val = X_subject[val_idx]
            y_train = y_subject[train_idx]
            y_val = y_subject[val_idx]
            
            model = LogisticRegression(
                penalty='l2',
                solver='lbfgs',
                max_iter=1000,
                class_weight='balanced',
                C=C,
                random_state=random_state
            )
            
            model.fit(X_train, y_train)
            y_pred_proba = model.predict_proba(X_val)[:, 1]
            y_pred = model.predict(X_val)
            
            try:
                auc = roc_auc_score(y_val, y_pred_proba)
                auc_scores = [auc]
            except ValueError:
                auc_scores = [np.nan]
            
            accuracy = accuracy_score(y_val, y_pred)
            accuracy_scores = [accuracy]
            
            subject_results[subject_id] = {
                "auc_mean": np.mean(auc_scores) if auc_scores else np.nan,
                "auc_std": np.nan,
                "accuracy_mean": np.mean(accuracy_scores) if accuracy_scores else np.nan,
                "accuracy_std": np.nan,
                "auc_scores": auc_scores,
                "accuracy_scores": accuracy_scores,
                "n_samples": len(X_subject),
                "model": model
            }
            
            if not np.isnan(auc):
                all_aucs.append(auc)
        else:
            # Use cross-validation
            skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
            auc_scores = []
            accuracy_scores = []
            
            for train_idx, val_idx in skf.split(X_subject, y_subject):
                X_train = X_subject[train_idx]
                X_val = X_subject[val_idx]
                y_train = y_subject[train_idx]
                y_val = y_subject[val_idx]
                
                model = LogisticRegression(
                    penalty='l2',
                    solver='lbfgs',
                    max_iter=1000,
                    class_weight='balanced',
                    C=C,
                    random_state=random_state
                )
                
                model.fit(X_train, y_train)
                y_pred_proba = model.predict_proba(X_val)[:, 1]
                y_pred = model.predict(X_val)
                
                try:
                    auc = roc_auc_score(y_val, y_pred_proba)
                    auc_scores.append(auc)
                except ValueError:
                    continue
                
                accuracy = accuracy_score(y_val, y_pred)
                accuracy_scores.append(accuracy)
            
            # Train final model
            final_model = LogisticRegression(
                penalty='l2',
                solver='lbfgs',
                max_iter=1000,
                class_weight='balanced',
                C=C,
                random_state=random_state
            )
            final_model.fit(X_subject, y_subject)
            
            subject_results[subject_id] = {
                "auc_mean": np.mean(auc_scores) if auc_scores else np.nan,
                "auc_std": np.std(auc_scores) if auc_scores else np.nan,
                "accuracy_mean": np.mean(accuracy_scores) if accuracy_scores else np.nan,
                "accuracy_std": np.std(accuracy_scores) if accuracy_scores else np.nan,
                "auc_scores": auc_scores,
                "accuracy_scores": accuracy_scores,
                "n_samples": len(X_subject),
                "model": final_model
            }
            
            if auc_scores:
                all_aucs.extend(auc_scores)
    
    # Aggregate statistics
    all_accuracies = []
    for result in subject_results.values():
        if 'accuracy_scores' in result and result['accuracy_scores']:
            all_accuracies.extend(result['accuracy_scores'])
    
    summary = {
        "subject_results": subject_results,
        "overall_auc_mean": np.mean(all_aucs) if all_aucs else np.nan,
        "overall_auc_std": np.std(all_aucs) if all_aucs else np.nan,
        "overall_accuracy_mean": np.mean(all_accuracies) if all_accuracies else np.nan,
        "overall_accuracy_std": np.std(all_accuracies) if all_accuracies else np.nan,
        "n_subjects": len(unique_subjects),
        "n_subjects_with_valid_auc": len([s for s in subject_results.values() 
                                          if not np.isnan(s["auc_mean"])])
    }
    
    return summary


def evaluate_feature_subsets(
    features_df: pd.DataFrame,
    subset_types: List[str] = None,
    random_state: int = RANDOM_STATE
) -> pd.DataFrame:
    """
    Evaluate performance of different feature subsets
    
    Args:
        features_df: Feature DataFrame
        subset_types: List of subset types to evaluate, default evaluates all 5 types
        random_state: Random seed
    
    Returns:
        DataFrame containing AUC and accuracy results for each subset
    """
    from src.dataset import prepare_dataset
    import time
    
    if subset_types is None:
        subset_types = ["temporal", "motion", "physiological", "physiological_motion", "all"]
    
    results = []
    total_subsets = len(subset_types)
    
    for idx, subset_type in enumerate(subset_types, 1):
        start_time = time.time()
        print(f"[{idx}/{total_subsets}] 评估特征子集: {subset_type}")
        
        # Prepare dataset (with Z-score normalization)
        print(f"  Building dataset (applying Z-score normalization)...")
        dataset_start = time.time()
        X, y, subject_ids, feature_names, scaler = prepare_dataset(features_df, subset_type, apply_scaling=True)
        print(f"  Dataset built (time: {time.time() - dataset_start:.2f}s, samples: {len(X)})")
        
        # Train global model
        print(f"  Training Global model...")
        global_start = time.time()
        global_result = train_global_model(X, y, random_state=random_state, scaler=scaler)
        print(f"  Global model completed (time: {time.time() - global_start:.2f}s, AUC: {global_result['auc_mean']:.4f}, Accuracy: {global_result['accuracy_mean']:.4f})")
        
        # Train person-dependent models
        print(f"  Training Person-Dependent models...")
        person_start = time.time()
        person_result = train_person_dependent_models(X, y, subject_ids, random_state=random_state)
        print(f"  Person-Dependent models completed (time: {time.time() - person_start:.2f}s, AUC: {person_result['overall_auc_mean']:.4f}, Accuracy: {person_result['overall_accuracy_mean']:.4f})")
        
        results.append({
            "subset": subset_type,
            "global_auc_mean": global_result["auc_mean"],
            "global_auc_std": global_result["auc_std"],
            "global_accuracy_mean": global_result["accuracy_mean"],
            "global_accuracy_std": global_result["accuracy_std"],
            "person_dependent_auc_mean": person_result["overall_auc_mean"],
            "person_dependent_auc_std": person_result["overall_auc_std"],
            "person_dependent_accuracy_mean": person_result["overall_accuracy_mean"],
            "person_dependent_accuracy_std": person_result["overall_accuracy_std"],
            "n_subjects": person_result["n_subjects"],
            "n_valid_subjects": person_result["n_subjects_with_valid_auc"]
        })
        
        elapsed = time.time() - start_time
        print(f"  Subset {subset_type} completed, total time: {elapsed:.2f}s\n")
    
    return pd.DataFrame(results)


def predict_aggression(
    model,
    scaler,
    features_3min: np.ndarray,
    return_proba: bool = True
) -> Tuple[int, float, float]:
    """
    Inference function: Predict whether aggression will occur in the next 1 minute
    
    System cadence: Called every 15 seconds, input features from past 3 minutes
    
    Args:
        model: Trained LogisticRegression model
        scaler: StandardScaler used during training
        features_3min: Feature vector from past 3 minutes (n_features,)
                      Note: Features should be in the same order as during training
        return_proba: Whether to return probability value
    
    Returns:
        prediction: Prediction result (0 or 1)
        probability: Probability of aggression event occurring (0-1)
        inference_time_ms: Inference latency (milliseconds)
    
    Performance:
        - Inference latency: Millisecond level (<10ms)
        - System cadence: Called every 15 seconds
    """
    import time
    
    start_time = time.time()
    
    # Ensure input is 2D array
    if features_3min.ndim == 1:
        features_3min = features_3min.reshape(1, -1)
    
    # Apply Z-score normalization (using scaler from training)
    if scaler is not None:
        features_scaled = scaler.transform(features_3min)
    else:
        features_scaled = features_3min
    
    # Predict
    if return_proba:
        proba = model.predict_proba(features_scaled)[0, 1]
        prediction = 1 if proba > 0.5 else 0
    else:
        prediction = model.predict(features_scaled)[0]
        proba = model.predict_proba(features_scaled)[0, 1] if hasattr(model, 'predict_proba') else float(prediction)
    
    inference_time = (time.time() - start_time) * 1000  # Convert to milliseconds
    
    return prediction, proba, inference_time
