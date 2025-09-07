"""HybridFlow Static Code Analyzer

Provides:
- Feature engineering for task/system parameters and performance labels
- Static analyzers for Python (AST) and C/C++ via libclang (optional)
- System telemetry snapshot (CPU/GPU) with binning
- CLI entrypoints for common workflows
"""

__all__ = [
    "features",
    "telemetry",
]

__version__ = "0.1.0"
