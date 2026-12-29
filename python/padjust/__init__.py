"""Correctly rounded multiple-testing p-value adjustment powered by Rust."""

from padjust._padjust import METHODS, Method, Pi0, padjust

__version__ = "0.0.1"
__all__ = ["METHODS", "Method", "Pi0", "__version__", "padjust"]
