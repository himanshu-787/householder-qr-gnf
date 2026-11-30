"""
Benchmark problem suite for non-linear optimization and inverse problems.
"""

from benchmarks.synthetic import IllConditionedNonlinearBenchmark
from benchmarks.bvp_1d import NonlinearEllipticBVP
from benchmarks.eit_2d import ElectricalImpedanceTomography2D

__all__ = [
    "IllConditionedNonlinearBenchmark",
    "NonlinearEllipticBVP",
    "ElectricalImpedanceTomography2D",
]
