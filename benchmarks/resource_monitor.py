"""
Resource monitoring utilities for benchmarking XAI methods.
Measures wall-clock time, peak memory, and CPU usage.
"""

import time
import psutil
import os
import tracemalloc
from functools import wraps


class ResourceMonitor:
    """Context manager that tracks time, memory, and CPU for a code block."""
    
    def __init__(self, label=""):
        self.label = label
        self.start_time = None
        self.end_time = None
        self.peak_memory_mb = None
        self.cpu_percent = None
    
    def __enter__(self):
        tracemalloc.start()
        self.process = psutil.Process(os.getpid())
        self.cpu_start = self.process.cpu_times()
        self.start_time = time.perf_counter()
        return self
    
    def __exit__(self, *args):
        self.end_time = time.perf_counter()
        self.cpu_end = self.process.cpu_times()
        
        _, self.peak_memory_mb = tracemalloc.get_traced_memory()
        self.peak_memory_mb /= (1024 * 1024)  # Convert to MB
        tracemalloc.stop()
        
        cpu_user = self.cpu_end.user - self.cpu_start.user
        cpu_system = self.cpu_end.system - self.cpu_start.system
        self.cpu_seconds = cpu_user + cpu_system
    
    @property
    def elapsed_seconds(self):
        if self.start_time and self.end_time:
            return self.end_time - self.start_time
        return None
    
    @property
    def elapsed_ms(self):
        s = self.elapsed_seconds
        return s * 1000 if s else None
    
    def summary(self):
        return {
            'label': self.label,
            'time_seconds': round(self.elapsed_seconds, 4),
            'time_ms': round(self.elapsed_ms, 2),
            'peak_memory_mb': round(self.peak_memory_mb, 4),
            'cpu_seconds': round(self.cpu_seconds, 4)
        }
    
    def __str__(self):
        s = self.summary()
        return (
            f"[{s['label']}] "
            f"Time: {s['time_ms']:.1f}ms | "
            f"Peak Memory: {s['peak_memory_mb']:.2f}MB | "
            f"CPU: {s['cpu_seconds']:.3f}s"
        )
