"""Classes for representing collocation grids of coordinates."""

import warnings

from ._core import AbstractGrid
from ._curve import AbstractGridCurve, CustomGridCurve, LinearGridCurve
from ._flux import (
    AbstractGridFlux,
    ConcentricGridFlux,
    CustomGridFlux,
    LinearGridFlux,
    QuadratureGridFlux,
)
from ._surface import (
    AbstractGridToroidalSurface,
    CustomGridToroidalSurface,
    LinearGridToroidalSurface,
)
from ._utils import (
    cf_to_dec,
    dec_to_cf,
    find_least_rational_surfaces,
    find_most_distant,
    find_most_rational_surfaces,
    midpoint_spacing,
    most_rational,
    n_most_rational,
    periodic_spacing,
)

__all__ = [
    "AbstractGridCurve",
    "CustomGridCurve",
    "LinearGridCurve",
    "AbstractGridFlux",
    "ConcentricGridFlux",
    "CustomGridFlux",
    "LinearGridFlux",
    "QuadratureGridFlux",
    "AbstractGridToroidalSurface",
    "CustomGridToroidalSurface",
    "LinearGridToroidalSurface",
    "find_least_rational_surfaces",
    "find_most_rational_surfaces",
]


def __getattr__(name):
    """Get new classes for deprecated names."""
    if name == "_Grid":
        warnings.warn(FutureWarning("_Grid is deprecated, use AbstractGrid instead."))
        return AbstractGrid
    elif name == "Grid":
        warnings.warn(FutureWarning("Grid is deprecated, use CustomGridFlux instead."))
        return CustomGridFlux
    elif name == "LinearGrid":
        warnings.warn(
            FutureWarning("LinearGrid is deprecated, use LinearGridFlux instead.")
        )
        return LinearGridFlux
    elif name == "ConcentricGrid":
        warnings.warn(
            FutureWarning(
                "ConcentricGrid is deprecated, use ConcentricGridFlux instead."
            )
        )
        return ConcentricGridFlux
    elif name == "QuadratureGrid":
        warnings.warn(
            FutureWarning(
                "QuadratureGrid is deprecated, use QuadratureGridFlux instead."
            )
        )
        return QuadratureGridFlux
    else:
        raise AttributeError(f"Module {__name__!r} has no attribute {name!r}.")
