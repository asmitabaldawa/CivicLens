"""CivicLens analysis package.

The package is deliberately dependency-light: the core pipeline runs with
pandas, NumPy, scikit-learn and Plotly only. Optional transformer/embedding
backends are imported lazily so the app still starts offline.
"""

__version__ = "1.0.0"
