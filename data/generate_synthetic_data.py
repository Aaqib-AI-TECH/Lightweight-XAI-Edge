"""
Generate synthetic IoT network flow data inspired by UNSW-NB15 feature schema.
Features reflect realistic network behaviour metrics used in IoT trust assessment.
"""

import numpy as np
import pandas as pd
import os


def generate_synthetic_iot_data(n_samples=5000, random_state=42):
    """
    Generate synthetic IoT network data with realistic feature distributions.
    
    Features modelled after UNSW-NB15 and IoT trust assessment metrics:
    - dur: flow duration (seconds)
    - spkts: source-to-destination packet count
    - dpkts: destination-to-source packet count
    - sbytes: source-to-destination bytes
    - dbytes: destination-to-source bytes
    - rate: packets per second
    - sttl: source TTL
    - dttl: destination TTL
    - sload: source bits per second
    - dload: destination bits per second
    - sinpkt: source inter-packet arrival time (ms)
    - dinpkt: destination inter-packet arrival time (ms)
    - sjit: source jitter (ms)
    - djit: destination jitter (ms)
    - tcprtt: TCP round-trip time (ms)
    - ct_srv_src: connections to same service from source (last 100)
    - ct_dst_sport: connections to same dest port (last 100)
    - ct_src_dport: connections from source to same dest port (last 100)
    
    Labels: 0 = normal, 1 = malicious
    """
    rng = np.random.RandomState(random_state)
    
    # Proportion: 70% normal, 30% malicious
    n_normal = int(n_samples * 0.7)
    n_malicious = n_samples - n_normal
    
    # --- Normal traffic ---
    normal = {
        'dur': rng.exponential(2.0, n_normal),
        'spkts': rng.poisson(15, n_normal).astype(float),
        'dpkts': rng.poisson(12, n_normal).astype(float),
        'sbytes': rng.exponential(2000, n_normal),
        'dbytes': rng.exponential(3000, n_normal),
        'rate': rng.exponential(10, n_normal),
        'sttl': rng.choice([62, 63, 64, 127, 128, 254, 255], n_normal).astype(float),
        'dttl': rng.choice([62, 63, 64, 127, 128, 254, 255], n_normal).astype(float),
        'sload': rng.exponential(50000, n_normal),
        'dload': rng.exponential(80000, n_normal),
        'sinpkt': rng.exponential(100, n_normal),
        'dinpkt': rng.exponential(120, n_normal),
        'sjit': rng.exponential(5, n_normal),
        'djit': rng.exponential(6, n_normal),
        'tcprtt': rng.exponential(20, n_normal),
        'ct_srv_src': rng.poisson(3, n_normal).astype(float),
        'ct_dst_sport': rng.poisson(2, n_normal).astype(float),
        'ct_src_dport': rng.poisson(2, n_normal).astype(float),
        'label': np.zeros(n_normal, dtype=int)
    }
    
    # --- Malicious traffic (anomalous distributions) ---
    malicious = {
        'dur': rng.exponential(0.3, n_malicious),  # shorter flows
        'spkts': rng.poisson(80, n_malicious).astype(float),  # more packets
        'dpkts': rng.poisson(3, n_malicious).astype(float),  # fewer responses
        'sbytes': rng.exponential(8000, n_malicious),  # more bytes sent
        'dbytes': rng.exponential(500, n_malicious),  # fewer bytes received
        'rate': rng.exponential(200, n_malicious),  # higher rate
        'sttl': rng.choice([1, 2, 10, 20, 30], n_malicious).astype(float),  # unusual TTL
        'dttl': rng.choice([62, 63, 64, 127, 128], n_malicious).astype(float),
        'sload': rng.exponential(500000, n_malicious),  # high load
        'dload': rng.exponential(10000, n_malicious),
        'sinpkt': rng.exponential(5, n_malicious),  # very fast packets
        'dinpkt': rng.exponential(500, n_malicious),  # slow responses
        'sjit': rng.exponential(50, n_malicious),  # high jitter
        'djit': rng.exponential(80, n_malicious),
        'tcprtt': rng.exponential(200, n_malicious),  # high RTT
        'ct_srv_src': rng.poisson(30, n_malicious).astype(float),  # many connections
        'ct_dst_sport': rng.poisson(25, n_malicious).astype(float),
        'ct_src_dport': rng.poisson(20, n_malicious).astype(float),
        'label': np.ones(n_malicious, dtype=int)
    }
    
    df_normal = pd.DataFrame(normal)
    df_malicious = pd.DataFrame(malicious)
    df = pd.concat([df_normal, df_malicious], ignore_index=True)
    df = df.sample(frac=1, random_state=random_state).reset_index(drop=True)
    
    return df


def get_feature_names():
    """Return ordered feature names (excludes label)."""
    return [
        'dur', 'spkts', 'dpkts', 'sbytes', 'dbytes', 'rate',
        'sttl', 'dttl', 'sload', 'dload', 'sinpkt', 'dinpkt',
        'sjit', 'djit', 'tcprtt', 'ct_srv_src', 'ct_dst_sport', 'ct_src_dport'
    ]


if __name__ == "__main__":
    df = generate_synthetic_iot_data()
    os.makedirs("results", exist_ok=True)
    df.to_csv("results/synthetic_iot_data.csv", index=False)
    print(f"Generated {len(df)} samples with {len(get_feature_names())} features.")
    print(f"Class distribution:\n{df['label'].value_counts()}")
