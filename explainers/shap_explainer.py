"""
SHAP-based explanation generation with configurable resource budgets.
Compares TreeExplainer (exact) vs KernelSHAP (approximate) under edge constraints.
"""

import shap
import numpy as np

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from benchmarks.resource_monitor import ResourceMonitor


def explain_shap_tree(model, X_instance, feature_names=None):
    """
    Full TreeExplainer (exact SHAP values for tree-based models).
    This is the cloud/server baseline — fast and exact, but requires
    the full model structure in memory.
    """
    with ResourceMonitor("SHAP-TreeExplainer") as mon:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_instance)
    
    # For binary classification, shap_values may be list or 3D array
    if isinstance(shap_values, list):
        shap_values = shap_values[1]  # Class 1 (malicious)
    elif hasattr(shap_values, 'ndim') and shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1]
    
    return shap_values, mon


def explain_shap_kernel(model, X_instance, X_background, 
                         n_background=100, feature_names=None):
    """
    KernelSHAP (model-agnostic, approximate).
    n_background controls how many background samples are used.
    Reducing this simulates tighter edge budgets.
    """
    label = f"SHAP-Kernel(bg={n_background})"
    
    with ResourceMonitor(label) as mon:
        bg = shap.sample(X_background, n_background)
        explainer = shap.KernelExplainer(model.predict_proba, bg)
        shap_values = explainer.shap_values(X_instance, nsamples=100)
    
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    elif hasattr(shap_values, 'ndim') and shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1]
    
    return shap_values, mon


def explain_shap_topk(model, X_instance, feature_names, k=5):
    """
    Lightweight strategy: compute full SHAP, then return only top-k features.
    Reduces the explanation payload size for transmission/display on edge.
    """
    label = f"SHAP-Tree-TopK(k={k})"
    
    with ResourceMonitor(label) as mon:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_instance)
        
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        elif hasattr(shap_values, 'ndim') and shap_values.ndim == 3:
            shap_values = shap_values[:, :, 1]
        
        # Keep only top-k features by absolute SHAP value
        if shap_values.ndim == 1:
            top_indices = np.argsort(np.abs(shap_values))[-k:]
            mask = np.zeros_like(shap_values)
            mask[top_indices] = shap_values[top_indices]
            shap_values = mask
        else:
            # Multiple instances
            masks = np.zeros_like(shap_values)
            for i in range(shap_values.shape[0]):
                top_indices = np.argsort(np.abs(shap_values[i]))[-k:]
                masks[i, top_indices] = shap_values[i, top_indices]
            shap_values = masks
    
    return shap_values, mon


def run_shap_benchmarks(model, X_test, X_train_bg, feature_names, 
                         n_instances=10, background_sizes=[200, 100, 50, 25]):
    """
    Run all SHAP configurations and collect benchmarks.
    """
    X_sample = X_test[:n_instances]
    results = []
    all_shap_values = {}
    
    # 1. TreeExplainer (baseline)
    print("\n  Running SHAP TreeExplainer (exact baseline)...")
    sv, mon = explain_shap_tree(model, X_sample, feature_names)
    results.append(mon.summary())
    all_shap_values['tree_full'] = sv
    print(f"    {mon}")
    
    # 2. KernelSHAP with varying background sizes
    for bg_size in background_sizes:
        print(f"  Running SHAP KernelExplainer (background={bg_size})...")
        sv, mon = explain_shap_kernel(
            model, X_sample, X_train_bg, n_background=bg_size, 
            feature_names=feature_names
        )
        results.append(mon.summary())
        all_shap_values[f'kernel_bg{bg_size}'] = sv
        print(f"    {mon}")
    
    # 3. Top-K feature explanations
    for k in [10, 5, 3]:
        print(f"  Running SHAP TreeExplainer Top-{k}...")
        sv, mon = explain_shap_topk(model, X_sample, feature_names, k=k)
        results.append(mon.summary())
        all_shap_values[f'tree_top{k}'] = sv
        print(f"    {mon}")
    
    return results, all_shap_values
