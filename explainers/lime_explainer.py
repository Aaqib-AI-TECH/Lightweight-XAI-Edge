"""
LIME-based explanation generation with configurable perturbation budgets.
Evaluates how reducing perturbation count affects explanation fidelity on edge.
"""

import numpy as np
from lime.lime_tabular import LimeTabularExplainer

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from benchmarks.resource_monitor import ResourceMonitor


def create_lime_explainer(X_train, feature_names, class_names=None):
    """Create a LIME tabular explainer."""
    if class_names is None:
        class_names = ['Normal', 'Malicious']
    
    return LimeTabularExplainer(
        training_data=X_train,
        feature_names=feature_names,
        class_names=class_names,
        mode='classification',
        random_state=42
    )


def explain_lime(lime_explainer, model, X_instance, 
                  num_samples=5000, num_features=None):
    """
    Generate LIME explanation for a single instance.
    
    num_samples: number of perturbations (reducing this simulates edge constraints)
    num_features: number of features in explanation (None = all)
    """
    if num_features is None:
        num_features = X_instance.shape[0] if X_instance.ndim == 1 else X_instance.shape[1]
    
    label = f"LIME(perturb={num_samples},feat={num_features})"
    
    with ResourceMonitor(label) as mon:
        exp = lime_explainer.explain_instance(
            X_instance if X_instance.ndim == 1 else X_instance[0],
            model.predict_proba,
            num_features=num_features,
            num_samples=num_samples
        )
    
    # Extract feature importance as dict
    explanation = dict(exp.as_list())
    
    return explanation, exp, mon


def run_lime_benchmarks(model, X_test, X_train, feature_names,
                         n_instances=10, 
                         perturbation_counts=[5000, 2000, 1000, 500, 200],
                         feature_counts=[18, 10, 5, 3]):
    """
    Run LIME with varying configurations and collect benchmarks.
    """
    lime_exp = create_lime_explainer(X_train, feature_names)
    results = []
    all_explanations = {}
    
    # Benchmark across perturbation counts (with all features)
    for n_perturb in perturbation_counts:
        print(f"  Running LIME (perturbations={n_perturb}, features=all)...")
        
        instance_times = []
        for i in range(min(n_instances, len(X_test))):
            explanation, exp_obj, mon = explain_lime(
                lime_exp, model, X_test[i],
                num_samples=n_perturb,
                num_features=len(feature_names)
            )
            instance_times.append(mon.summary())
        
        # Average across instances
        avg_time = np.mean([r['time_ms'] for r in instance_times])
        avg_mem = np.mean([r['peak_memory_mb'] for r in instance_times])
        avg_cpu = np.mean([r['cpu_seconds'] for r in instance_times])
        
        summary = {
            'label': f"LIME(perturb={n_perturb})",
            'time_ms': round(avg_time, 2),
            'time_seconds': round(avg_time / 1000, 4),
            'peak_memory_mb': round(avg_mem, 4),
            'cpu_seconds': round(avg_cpu, 4)
        }
        results.append(summary)
        all_explanations[f'lime_p{n_perturb}'] = explanation
        print(f"    Avg: {avg_time:.1f}ms | {avg_mem:.2f}MB | CPU: {avg_cpu:.3f}s")
    
    # Benchmark across feature counts (with default perturbations)
    for n_feat in feature_counts:
        if n_feat >= len(feature_names):
            continue
        print(f"  Running LIME (perturbations=1000, features={n_feat})...")
        
        instance_times = []
        for i in range(min(n_instances, len(X_test))):
            explanation, exp_obj, mon = explain_lime(
                lime_exp, model, X_test[i],
                num_samples=1000,
                num_features=n_feat
            )
            instance_times.append(mon.summary())
        
        avg_time = np.mean([r['time_ms'] for r in instance_times])
        avg_mem = np.mean([r['peak_memory_mb'] for r in instance_times])
        avg_cpu = np.mean([r['cpu_seconds'] for r in instance_times])
        
        summary = {
            'label': f"LIME(feat={n_feat})",
            'time_ms': round(avg_time, 2),
            'time_seconds': round(avg_time / 1000, 4),
            'peak_memory_mb': round(avg_mem, 4),
            'cpu_seconds': round(avg_cpu, 4)
        }
        results.append(summary)
        all_explanations[f'lime_f{n_feat}'] = explanation
        print(f"    Avg: {avg_time:.1f}ms | {avg_mem:.2f}MB | CPU: {avg_cpu:.3f}s")
    
    return results, all_explanations
