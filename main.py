"""
Lightweight XAI for Edge AI Systems
====================================
End-to-end pipeline: data generation -> model training -> XAI benchmarking -> visualisation.

Evaluates SHAP and LIME explanation methods under simulated edge resource constraints
for an IoT intrusion detection use case.

Author: Muhammad Aaqib
        Research Associate, BT Ireland Innovation Centre (BTIIC), Ulster University
"""

import os
import json
import numpy as np
import pandas as pd

from data.generate_synthetic_data import generate_synthetic_iot_data, get_feature_names
from models.train_model import train_and_save
from explainers.shap_explainer import run_shap_benchmarks
from explainers.lime_explainer import run_lime_benchmarks
from explainers.lightweight_explainer import compute_fidelity_matrix
from visualisation.plot_tradeoffs import (
    plot_latency_comparison,
    plot_memory_comparison,
    plot_fidelity_vs_latency,
    plot_summary_table
)


def main():
    print("=" * 70)
    print("  LIGHTWEIGHT XAI FOR EDGE AI SYSTEMS")
    print("  Benchmarking Explainability Under Resource Constraints")
    print("=" * 70)
    
    os.makedirs("results", exist_ok=True)
    
    # ---- Step 1: Train model ----
    model, scaler, X_train, X_test, y_test, feature_names = train_and_save(
        n_samples=5000, random_state=42
    )
    
    # ---- Step 2: SHAP benchmarks ----
    print("\n" + "=" * 60)
    print("STEP 2: SHAP Explanation Benchmarks")
    print("=" * 60)
    
    shap_results, shap_values = run_shap_benchmarks(
        model, X_test, X_train, feature_names,
        n_instances=10,
        background_sizes=[200, 100, 50, 25]
    )
    
    # ---- Step 3: LIME benchmarks ----
    print("\n" + "=" * 60)
    print("STEP 3: LIME Explanation Benchmarks")
    print("=" * 60)
    
    lime_results, lime_explanations = run_lime_benchmarks(
        model, X_test, X_train, feature_names,
        n_instances=10,
        perturbation_counts=[5000, 2000, 1000, 500, 200],
        feature_counts=[10, 5, 3]
    )
    
    # ---- Step 4: Fidelity analysis ----
    print("\n" + "=" * 60)
    print("STEP 4: Explanation Fidelity Analysis")
    print("=" * 60)
    
    fidelity_results = compute_fidelity_matrix(shap_values, baseline_key='tree_full')
    
    print("\n  Fidelity vs. TreeExplainer Baseline:")
    print(f"  {'Method':<25} {'Cosine':>8} {'Rank r':>8} {'Top-5':>8} {'MSE':>10}")
    print("  " + "-" * 62)
    for fr in fidelity_results:
        print(f"  {fr['method']:<25} {fr['cosine_similarity']:>8.4f} "
              f"{fr['rank_correlation']:>8.4f} {fr['top5_overlap']:>8.2f} "
              f"{fr['mse']:>10.6f}")
    
    # ---- Step 5: Visualisation ----
    print("\n" + "=" * 60)
    print("STEP 5: Generating Visualisations")
    print("=" * 60)
    
    all_benchmarks = shap_results + lime_results
    
    plot_latency_comparison(all_benchmarks)
    plot_memory_comparison(all_benchmarks)
    plot_fidelity_vs_latency(shap_results, fidelity_results)
    plot_summary_table(all_benchmarks, fidelity_results)
    
    # ---- Step 6: Save results ----
    print("\n" + "=" * 60)
    print("STEP 6: Saving Results")
    print("=" * 60)
    
    # Save benchmark results
    bench_df = pd.DataFrame(all_benchmarks)
    bench_df.to_csv("results/benchmark_results.csv", index=False)
    print(f"  Saved: results/benchmark_results.csv")
    
    # Save fidelity results
    fid_df = pd.DataFrame(fidelity_results)
    fid_df.to_csv("results/fidelity_results.csv", index=False)
    print(f"  Saved: results/fidelity_results.csv")
    
    # Print final summary
    print("\n" + "=" * 70)
    print("  SUMMARY: Key Findings")
    print("=" * 70)
    
    fastest = bench_df.loc[bench_df['time_ms'].idxmin()]
    slowest = bench_df.loc[bench_df['time_ms'].idxmax()]
    
    print(f"\n  Fastest method:  {fastest['label']} ({fastest['time_ms']:.1f}ms)")
    print(f"  Slowest method:  {slowest['label']} ({slowest['time_ms']:.1f}ms)")
    print(f"  Speedup factor:  {slowest['time_ms'] / fastest['time_ms']:.1f}x")
    
    if fidelity_results:
        best_fidelity = max(fidelity_results, key=lambda x: x['cosine_similarity'])
        print(f"\n  Highest fidelity (vs baseline): {best_fidelity['method']}")
        print(f"    Cosine similarity: {best_fidelity['cosine_similarity']:.4f}")
        print(f"    Top-5 overlap:     {best_fidelity['top5_overlap']:.2f}")
    
    print(f"\n  Total methods benchmarked: {len(all_benchmarks)}")
    print(f"  Results saved to: results/")
    print("\n" + "=" * 70)
    print("  Pipeline complete.")
    print("=" * 70)


if __name__ == "__main__":
    main()
