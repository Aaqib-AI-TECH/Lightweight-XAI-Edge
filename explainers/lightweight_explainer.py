"""
Fidelity measurement utilities for comparing lightweight explanations
against full-budget baselines. Quantifies the trade-off between
computational cost and explanation quality.
"""

import numpy as np
from scipy.stats import spearmanr, kendalltau


def explanation_fidelity(full_shap, approx_shap):
    """
    Measure how closely an approximate explanation matches the full baseline.
    
    Returns:
        cosine_sim: cosine similarity between SHAP vectors
        rank_corr: Spearman rank correlation of feature importance ordering
        top5_overlap: fraction of top-5 features that match
        mse: mean squared error between SHAP values
    """
    results = {}
    
    # Handle 3D arrays from binary classification (n_samples, n_features, n_classes)
    if full_shap.ndim == 3:
        full_shap = full_shap[:, :, 1]  # Take class 1 (malicious)
    if approx_shap.ndim == 3:
        approx_shap = approx_shap[:, :, 1]
    
    if full_shap.ndim == 1:
        full_shap = full_shap.reshape(1, -1)
        approx_shap = approx_shap.reshape(1, -1)
    
    cosines = []
    rank_corrs = []
    top5_overlaps = []
    mses = []
    
    for i in range(full_shap.shape[0]):
        f = full_shap[i]
        a = approx_shap[i]
        
        # Cosine similarity
        norm_f = np.linalg.norm(f)
        norm_a = np.linalg.norm(a)
        if norm_f > 0 and norm_a > 0:
            cos = np.dot(f, a) / (norm_f * norm_a)
        else:
            cos = 0.0
        cosines.append(cos)
        
        # Spearman rank correlation on absolute values
        abs_f = np.abs(f)
        abs_a = np.abs(a)
        if np.std(abs_f) > 0 and np.std(abs_a) > 0:
            corr, _ = spearmanr(abs_f, abs_a)
        else:
            corr = 0.0
        rank_corrs.append(corr)
        
        # Top-5 feature overlap
        top5_f = set(np.argsort(abs_f)[-5:])
        top5_a = set(np.argsort(abs_a)[-5:])
        overlap = len(top5_f & top5_a) / 5.0
        top5_overlaps.append(overlap)
        
        # MSE
        mse = np.mean((f - a) ** 2)
        mses.append(mse)
    
    results['cosine_similarity'] = round(np.mean(cosines), 4)
    results['rank_correlation'] = round(np.mean(rank_corrs), 4)
    results['top5_overlap'] = round(np.mean(top5_overlaps), 4)
    results['mse'] = round(np.mean(mses), 6)
    
    return results


def compute_fidelity_matrix(shap_values_dict, baseline_key='tree_full'):
    """
    Compare all SHAP configurations against the baseline.
    Returns a list of dicts with method name and fidelity scores.
    """
    if baseline_key not in shap_values_dict:
        raise ValueError(f"Baseline key '{baseline_key}' not found.")
    
    baseline = shap_values_dict[baseline_key]
    fidelity_results = []
    
    for method, values in shap_values_dict.items():
        if method == baseline_key:
            continue
        
        fid = explanation_fidelity(baseline, values)
        fid['method'] = method
        fidelity_results.append(fid)
    
    return fidelity_results
