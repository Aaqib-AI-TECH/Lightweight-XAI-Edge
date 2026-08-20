"""
Generate trade-off visualisations: fidelity vs latency, memory vs method.
"""

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import os


def plot_latency_comparison(benchmark_results, save_path="results/latency_comparison.png"):
    """Bar chart comparing latency across all XAI methods."""
    
    df = pd.DataFrame(benchmark_results)
    df = df.sort_values('time_ms', ascending=True)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    colors = []
    for label in df['label']:
        if 'Tree' in label or 'tree' in label:
            colors.append('#2196F3')
        elif 'Kernel' in label or 'kernel' in label:
            colors.append('#FF9800')
        else:
            colors.append('#4CAF50')
    
    bars = ax.barh(df['label'], df['time_ms'], color=colors)
    ax.set_xlabel('Time (ms)', fontsize=12)
    ax.set_title('Explanation Generation Latency by Method', fontsize=14, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    
    # Add value labels
    for bar, val in zip(bars, df['time_ms']):
        ax.text(bar.get_width() + max(df['time_ms']) * 0.01, 
                bar.get_y() + bar.get_height() / 2,
                f'{val:.0f}ms', va='center', fontsize=9)
    
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")


def plot_memory_comparison(benchmark_results, save_path="results/memory_comparison.png"):
    """Bar chart comparing peak memory across all XAI methods."""
    
    df = pd.DataFrame(benchmark_results)
    df = df.sort_values('peak_memory_mb', ascending=True)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    colors = []
    for label in df['label']:
        if 'Tree' in label or 'tree' in label:
            colors.append('#2196F3')
        elif 'Kernel' in label or 'kernel' in label:
            colors.append('#FF9800')
        else:
            colors.append('#4CAF50')
    
    bars = ax.barh(df['label'], df['peak_memory_mb'], color=colors)
    ax.set_xlabel('Peak Memory (MB)', fontsize=12)
    ax.set_title('Peak Memory Usage by Explanation Method', fontsize=14, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    
    for bar, val in zip(bars, df['peak_memory_mb']):
        ax.text(bar.get_width() + max(df['peak_memory_mb']) * 0.01,
                bar.get_y() + bar.get_height() / 2,
                f'{val:.2f}MB', va='center', fontsize=9)
    
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")


def plot_fidelity_vs_latency(benchmark_results, fidelity_results,
                              save_path="results/fidelity_vs_latency.png"):
    """
    Scatter plot: explanation fidelity (cosine similarity) vs latency.
    This is the core trade-off plot for edge deployment decisions.
    """
    
    # Merge benchmark and fidelity data by method name
    bench_df = pd.DataFrame(benchmark_results)
    fid_df = pd.DataFrame(fidelity_results)
    
    # Align by matching label to method
    merged = []
    for _, frow in fid_df.iterrows():
        method = frow['method']
        # Find matching benchmark row
        for _, brow in bench_df.iterrows():
            label_lower = brow['label'].lower().replace('-', '_').replace('(', '').replace(')', '').replace('=', '')
            method_lower = method.lower().replace('_', '')
            # Fuzzy match
            if any(part in label_lower for part in method_lower.split('_') if len(part) > 2):
                merged.append({
                    'method': method,
                    'time_ms': brow['time_ms'],
                    'cosine_similarity': frow['cosine_similarity'],
                    'top5_overlap': frow['top5_overlap'],
                    'peak_memory_mb': brow['peak_memory_mb']
                })
                break
    
    if not merged:
        print("  Warning: Could not merge fidelity and benchmark data. Skipping plot.")
        return
    
    df = pd.DataFrame(merged)
    
    fig, ax = plt.subplots(figsize=(10, 7))
    
    scatter = ax.scatter(
        df['time_ms'], df['cosine_similarity'],
        s=df['peak_memory_mb'] * 200 + 50,  # Size = memory
        c=df['top5_overlap'],
        cmap='RdYlGn',
        alpha=0.7,
        edgecolors='black',
        linewidth=0.5
    )
    
    # Label each point
    for _, row in df.iterrows():
        ax.annotate(
            row['method'],
            (row['time_ms'], row['cosine_similarity']),
            textcoords="offset points",
            xytext=(8, 5),
            fontsize=8,
            alpha=0.8
        )
    
    ax.set_xlabel('Latency (ms)', fontsize=12)
    ax.set_ylabel('Fidelity (Cosine Similarity to Baseline)', fontsize=12)
    ax.set_title('XAI Fidelity vs. Latency Trade-off\n(size = memory, colour = top-5 overlap)',
                 fontsize=14, fontweight='bold')
    ax.grid(alpha=0.3)
    
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Top-5 Feature Overlap', fontsize=10)
    
    # Add edge budget zones
    ax.axvline(x=100, color='red', linestyle='--', alpha=0.4, label='100ms edge budget')
    ax.axvline(x=500, color='orange', linestyle='--', alpha=0.4, label='500ms edge budget')
    ax.legend(loc='lower right', fontsize=9)
    
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")


def plot_summary_table(benchmark_results, fidelity_results,
                        save_path="results/summary_table.png"):
    """Render a summary comparison table as an image."""
    
    bench_df = pd.DataFrame(benchmark_results)
    
    fig, ax = plt.subplots(figsize=(14, len(bench_df) * 0.5 + 2))
    ax.axis('off')
    
    table_data = []
    for _, row in bench_df.iterrows():
        table_data.append([
            row['label'],
            f"{row['time_ms']:.1f}",
            f"{row['peak_memory_mb']:.2f}",
            f"{row['cpu_seconds']:.3f}"
        ])
    
    table = ax.table(
        cellText=table_data,
        colLabels=['Method', 'Latency (ms)', 'Peak Memory (MB)', 'CPU Time (s)'],
        cellLoc='center',
        loc='center'
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.5)
    
    # Style header
    for j in range(4):
        table[0, j].set_facecolor('#2196F3')
        table[0, j].set_text_props(color='white', fontweight='bold')
    
    ax.set_title('XAI Method Benchmark Summary', fontsize=14, 
                 fontweight='bold', pad=20)
    
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")
