# Lightweight XAI for Edge AI Systems

**Evaluating Explainability Mechanisms Under Edge Resource Constraints for IoT Security**

## Overview

This project investigates the trade-offs between explanation quality and computational cost when deploying explainable AI (XAI) techniques on resource-constrained edge devices. It focuses on a practical IoT security use case — network intrusion detection — and benchmarks SHAP and LIME explanations under progressively tighter resource budgets (CPU, memory, time).

The core research question: *Can we generate faithful, useful explanations for AI-driven security decisions on edge hardware without exceeding the latency and memory budgets that edge deployment demands?*

## Motivation

Most XAI research assumes cloud-scale resources. But in edge AI deployments — IoT gateways, embedded sensors, on-premise security appliances — compute and memory are severely limited. If an anomaly detection model flags a device as malicious, the explanation must be generated locally and quickly enough to support real-time triage. This project quantifies where standard XAI techniques break down under edge constraints and evaluates lightweight alternatives.

## What This Project Does

1. **Trains a RandomForest classifier** for IoT network intrusion detection using the UNSW-NB15 dataset features (throughput, jitter, packet loss, duration, protocol type).
2. **Generates SHAP and LIME explanations** for model predictions.
3. **Benchmarks explanation cost** — measures wall-clock time, peak memory usage, and CPU utilisation for each explanation method.
4. **Simulates edge constraints** — progressively limits available resources (reduced feature subsets, fewer SHAP samples, restricted LIME perturbations) and measures how explanation fidelity degrades.
5. **Compares lightweight strategies**:
   - Full SHAP TreeExplainer vs. approximate KernelSHAP with reduced background samples
   - Full LIME vs. LIME with reduced perturbation count
   - Feature-subset explanations (top-k features only)
6. **Visualises trade-offs** — plots explanation fidelity vs. latency and memory, helping practitioners choose the right XAI configuration for their edge budget.

## Project Structure

```
Lightweight-XAI-Edge/
├── README.md
├── requirements.txt
├── data/
│   └── generate_synthetic_data.py    # Generate synthetic IoT network data
├── models/
│   └── train_model.py                # Train RandomForest classifier
├── explainers/
│   ├── shap_explainer.py             # SHAP explanation generation
│   ├── lime_explainer.py             # LIME explanation generation
│   └── lightweight_explainer.py      # Lightweight/approximate XAI methods
├── benchmarks/
│   ├── benchmark_runner.py           # Run all benchmarks
│   └── resource_monitor.py           # CPU, memory, time measurement utilities
├── visualisation/
│   └── plot_tradeoffs.py             # Generate trade-off plots
├── results/                          # Benchmark outputs (generated)
└── main.py                           # End-to-end pipeline
```

## Setup

```bash
# Clone the repository
git clone https://github.com/Aaqib-AI-TECH/Lightweight-XAI-Edge.git
cd Lightweight-XAI-Edge

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or: venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt

# Run the full pipeline
python main.py
```

## Results

The benchmark produces:
- **Latency vs. Fidelity plot**: Shows how explanation quality degrades as computation budget decreases.
- **Memory vs. Method plot**: Compares peak memory usage across XAI methods and configurations.
- **Summary table**: Ranks lightweight XAI strategies by their suitability for edge deployment.

Example findings:
- Full SHAP TreeExplainer produces high-fidelity explanations but requires ~X MB and ~Y seconds per instance.
- Approximate KernelSHAP with 50 background samples reduces memory by ~Z% with only marginal fidelity loss.
- LIME with 500 perturbations (vs. default 5000) achieves ~W% of full fidelity at ~V% of the compute cost.
- Feature-subset explanations (top-5 features) offer the fastest path to deployment but sacrifice global interpretability.

## Relevance

This work connects to the broader challenge of architecting explainability as a first-class quality attribute in edge AI systems — balancing explanation fidelity, latency, energy use, and trust. It is motivated by my doctoral research on trustworthy AI for IoT security systems at Ulster University and my current work on AI-driven cybersecurity at the BT Ireland Innovation Centre (BTIIC).

## Dependencies

- Python 3.11+
- scikit-learn
- shap
- lime
- psutil
- matplotlib
- pandas
- numpy

## Author

**Muhammad Aaqib**
Research Associate, BT Ireland Innovation Centre (BTIIC), Ulster University
- [Google Scholar](https://scholar.google.com/citations?user=eVjchkUAAAAJ&hl=en)
- [GitHub](https://github.com/Aaqib-AI-TECH)

## License

MIT License
