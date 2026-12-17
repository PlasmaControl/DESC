import numbers
import warnings

import numpy as np
from scipy.constants import mu_0

from desc.backend import jax, jit, jnp
from desc.backend import tree_broadcast as jax_tree_broadcast
from desc.backend import tree_flatten, tree_leaves, tree_map, tree_unflatten
from desc.batching import vmap_chunked
from desc.compute import get_profiles, get_transforms
from desc.compute.utils import _compute as compute_fun
from desc.grid import LinearGrid, _Grid
from desc.integrals import compute_B_plasma
from desc.utils import (
    Timer,
    broadcast_tree,
    copy_rpz_periods,
    errorif,
    rpz2xyz,
    rpz2xyz_vec,
    safenorm,
    setdefault,
    warnif,
)

from .normalization import compute_scaling_factors
from .objective_funs import _Objective, collect_docs
from .utils import softmax, softmin


class _CoilObjective(_Objective):
    """Base class for calculating coil objectives.

    Parameters
    ----------
    coil : CoilSet or Coil
        Coil for which the data keys will be optimized.
    data_keys : list of str
        data keys that will be optimized when this class is inherited.
    grid : Grid, list, optional
        Collocation grid containing the nodes to evaluate at.
        If a list, must have the same structure as coil.
    target : float, list, optional
        Target values for the coil objective.
        If a float, target is applied to all coils.
        If a list, must have the same structure as coil.
    bounds : tuple, optional
        Upper and lower bounds for the coil objective.
        If used, should consist of a tuple (-,-), with
        each entry a float or list satisfying requirements
        of target. Cannot be used with target.
    weight: float, list, optional
        Weight for the coil objective during optimization.
        Default is a uniform weight. If a list, must have
        the same structure as coil, and consist of non-negative
        floats. Set weight to zero to exclude given coils from optimization.

    Subclasses must define a static attribute "_broadcast_input." Equals
    "coil" if the objective returns a single scalar per coil, and "node"
    if it returns a scalar at every grid point. It is case-insensitive.
    To be compatible with masking, compute function should apply the mask
    self._coilset_tree["objective_mask"] before returning data.
    """

    __doc__ = __doc__.rstrip() + collect_docs(coil=True)
    _static_attrs = _Objective._static_attrs + ["_coilset_tree", "_broadcast_input"]

    def __init__(
        self,
        coil,
        data_keys,
        target=None,
        bounds=None,
        weight=1,
        normalize=True,
        normalize_target=True,
        loss_function=None,
        deriv_mode="auto",
        grid=None,
        name=None,
        jac_chunk_size=None,
    ):
        self._grid = grid
        self._data_keys = data_keys
        self._normalize = normalize

        super().__init__(
            things=[coil],
            target=target,
            bounds=bounds,
            weight=weight,
            normalize=normalize,
            normalize_target=normalize_target,
            loss_function=loss_function,
            deriv_mode=deriv_mode,
            name=name,
            jac_chunk_size=jac_chunk_size,
        )

    def build(self, use_jit=True, verbose=1):  # noqa:C901
        """Build constant arrays.

        Parameters
        ----------
        use_jit : bool, optional
            Whether to just-in-time compile the objective and derivatives.
        verbose : int, optional
            Level of output.

        """
        # local import to avoid circular import
        from desc.coils import CoilSet, MixedCoilSet, _Coil

        def _is_single_coil(c):
            return isinstance(c, _Coil) and not isinstance(c, CoilSet)

        def _prune_coilset_tree(coilset):
            """Remove extra members from CoilSets (but not MixedCoilSets)."""
            if isinstance(coilset, list) or isinstance(coilset, MixedCoilSet):
                return [_prune_coilset_tree(c) for c in coilset]
            elif isinstance(coilset, CoilSet):
                # CoilSet only uses a single grid/transform for all coils
                return _prune_coilset_tree(coilset.coils[0])
            else:
                return coilset  # single coil

        def _build_coilset_tree():
            """Unpacks the input coilset, builds coilset tree and mask.

            Sets self._coilset_tree, a dict. self._coilset_tree["coils"] contains
            a nested list of 0s representing individual coils and the coilsets
            to which they belong. Similarly, self._coilset_tree["nodes"] lists
            the grid nodes associated with each coil. self._coilset_tree["coilset_mask"]
            contains the indices in [0,self._num_coils-1] for which the corresponding
            weight is positive. self._coilset_tree["objective_mask"] contains the
            indices in [0,self._dim_f-1] for which the corresponding weight is
            positive. If all weights are positive (i.e. no masking needed), contains
            default slice(None).
            """
            # Local import to avoid circular import
            from desc.coils import CoilSet, MixedCoilSet, _Coil

            tol = 1e-12

            def expand(t, idx=0):
                if isinstance(t, MixedCoilSet):
                    return expand(t.coils, idx)
                if isinstance(t, CoilSet):
                    return (
                        [0] * len(t.coils),
                        [grid[idx].num_nodes] * len(t.coils),
                        idx + len(t.coils),
                    )
                if isinstance(t, _Coil):
                    return 0, grid[idx].num_nodes, idx + 1
                if isinstance(t, list):
                    l_coils = []
                    l_nodes = []
                    idx_curr = idx
                    for i in range(len(t)):
                        a_coils, a_nodes, idx_curr = expand(t[i], idx_curr)
                        l_coils += [a_coils]
                        l_nodes += [a_nodes]
                    return l_coils, l_nodes, idx_curr
                return t, idx

            tree = expand(coil)
            self._coilset_tree = {
                "coils": tree[0],
                "nodes": tree[1],
                "coilset_mask": np.arange(self._num_coils),
                "objective_mask": slice(None),
            }
            if np.any(
                np.isclose([w for w in tree_leaves(self._weight)], 0.0, atol=tol)
            ):
                coilset_mask = self._coilset_broadcast(self._weight, target="coil")
                objective_mask = self._coilset_broadcast(
                    self._weight, self._broadcast_input
                )
                self._coilset_tree["coilset_mask"] = np.nonzero(coilset_mask > tol)[0]
                self._coilset_tree["objective_mask"] = np.nonzero(objective_mask > tol)[
                    0
                ]

        coil = self.things[0]
        grid = self._grid

        # get individual coils from coilset
        coils, structure = tree_flatten(coil, is_leaf=_is_single_coil)
        for c in coils:
            errorif(
                not isinstance(c, _Coil),
                TypeError,
                f"Expected object of type Coil, got {type(c)}",
            )
        self._num_coils = len(coils)

        # map grid to list of length coils
        if grid is None:
            grid = []
            for c in coils:
                grid.append(LinearGrid(N=2 * c.N * getattr(c, "NFP", 1) + 5))
        if isinstance(grid, numbers.Integral):
            grid = LinearGrid(N=self._grid)
        if isinstance(grid, _Grid):
            grid = [grid] * self._num_coils
        if isinstance(grid, list):
            grid = tree_leaves(grid, is_leaf=lambda g: isinstance(g, _Grid))

        errorif(
            len(grid) != len(coils),
            ValueError,
            "grid input must be broadcastable to the coil structure.",
        )
        errorif(
            np.any([g.num_rho > 1 or g.num_theta > 1 for g in grid]),
            ValueError,
            "Only use toroidal resolution for coil grids.",
        )

        _build_coilset_tree()
        quad_weights = np.sqrt(
            np.concatenate([g.spacing[:, 2] for g in grid])[
                self._coilset_tree["objective_mask"]
            ]
        )

        if self._broadcast_input.lower() == "node":
            grid_nodes_unmasked = [
                grid[i].num_nodes for i in self._coilset_tree["coilset_mask"]
            ]
            self._dim_f = np.sum(grid_nodes_unmasked)
        else:
            coils_unmasked = np.ones(self._num_coils)[
                self._coilset_tree["coilset_mask"]
            ]
            self._dim_f = len(coils_unmasked)

        # map grid to the same structure as coil and then remove unnecessary members
        grid = tree_unflatten(structure, grid)
        grid = _prune_coilset_tree(grid)
        coil = _prune_coilset_tree(coil)

        self._weight = self._coilset_broadcast(self._weight, self._broadcast_input)
        if self._bounds is not None:
            self._bounds = (
                self._coilset_broadcast(self._bounds[0], self._broadcast_input),
                self._coilset_broadcast(self._bounds[1], self._broadcast_input),
            )
        elif self._target is not None:
            self._target = self._coilset_broadcast(self._target, self._broadcast_input)

        timer = Timer()
        if verbose > 0:
            print("Precomputing transforms")
        timer.start("Precomputing transforms")

        transforms = tree_map(
            lambda c, g: get_transforms(self._data_keys, obj=c, grid=g),
            coil,
            grid,
            is_leaf=lambda x: _is_single_coil(x) or isinstance(x, _Grid),
        )

        self._grid = grid
        self._constants = {"transforms": transforms, "quad_weights": quad_weights}

        timer.stop("Precomputing transforms")
        if verbose > 1:
            timer.disp("Precomputing transforms")

        if self._normalize:
            self._scales = [compute_scaling_factors(coil) for coil in coils]

    def compute(self, params, constants=None):
        """Compute data of coil for given data key.

        Parameters
        ----------
        params : dict
            Dictionary of the coil's degrees of freedom.
        constants : dict
            Dictionary of constant data, eg transforms, profiles etc. Defaults to
            self._constants. (Deprecated)

        Returns
        -------
        f : float or array of floats
            Coil objective value(s).

        """
        constants = self._get_deprecated_constants(constants)

        coil = self.things[0]
        data = coil.compute(
            self._data_keys,
            params=params,
            transforms=constants["transforms"],
            grid=self._grid,
        )
        return data

    @_Objective.bounds.setter
    def bounds(self, bounds):
        assert (bounds is None) or (isinstance(bounds, tuple) and len(bounds) == 2)
        if bounds is not None:
            self._bounds = (
                self._coilset_broadcast(bounds[0], self._broadcast_input),
                self._coilset_broadcast(bounds[1], self._broadcast_input),
            )
        else:
            self._bounds = None
        self._check_dimensions()

    @_Objective.target.setter
    def target(self, target):
        if target is not None:
            self._target = self._coilset_broadcast(target, self._broadcast_input)
        else:
            self._target = None
        self._check_dimensions()

    @_Objective.weight.setter
    def weight(self, weight):
        assert np.all(np.asarray(tree_leaves(weight)) >= 0)
        self._weight = weight
        # objective should be rebuilt to account for masking
        self._built = False

    def _coilset_broadcast(self, x, target="coil"):
        """Broadcast an array to dimensions consistent with "target".

        Parameters
        ----------
        x : float or list[float]
            Must be broadcastable to the structure of self._things[0].
        target: str, optional
            Optional string taking values "coil" or "node". Defaults to "coil".

        Returns
        -------
        arr: float or list[float]
            Float inputs are returned unchanged, and list inputs are
            expanded to size self._dim_f.
        """
        target = target.lower()
        assert target in ["node", "coil"]

        if isinstance(x, (np.ndarray, jnp.ndarray)):
            x = x.tolist()

        # No need to broadcast if input is a scalar
        arr_flat = tree_leaves(x)
        if len(arr_flat) == 1:
            return np.atleast_1d(arr_flat[0])

        arr = jax_tree_broadcast(x, self._coilset_tree["coils"])
        if target == "node":
            arr = tree_map(lambda a, b: [a] * b, arr, self._coilset_tree["nodes"])
        arr, _ = tree_flatten(arr)
        return np.asarray(arr)[self._coilset_tree["objective_mask"]]


class CoilLength(_CoilObjective):
    """Coil length.

    Parameters
    ----------
    coil : CoilSet or Coil
        Coil(s) that are to be optimized
    grid : Grid, optional
        Collocation grid containing the nodes to evaluate at.
        Defaults to ``LinearGrid(N=2 * coil.N + 5)``

    """

    __doc__ = __doc__.rstrip() + collect_docs(
        target_default="``target=2*np.pi``.",
        bounds_default="``target=2*np.pi``.",
        coil=True,
    )

    _scalar = False  # Not always a scalar, if a coilset is passed in
    _units = "(m)"
    _print_value_fmt = "Coil length: "
    _broadcast_input = "coil"

    def __init__(
        self,
        coil,
        target=None,
        bounds=None,
        weight=1,
        normalize=True,
        normalize_target=True,
        loss_function=None,
        deriv_mode="auto",
        grid=None,
        name="coil length",
        jac_chunk_size=None,
    ):
        if target is None and bounds is None:
            target = 2 * np.pi

        super().__init__(
            coil,
            ["length"],
            target=target,
            bounds=bounds,
            weight=weight,
            normalize=normalize,
            normalize_target=normalize_target,
            loss_function=loss_function,
            deriv_mode=deriv_mode,
            grid=grid,
            name=name,
            jac_chunk_size=jac_chunk_size,
        )

    def build(self, use_jit=True, verbose=1):
        """Build constant arrays.

        Parameters
        ----------
        use_jit : bool, optional
            Whether to just-in-time compile the objective and derivatives.
        verbose : int, optional
            Level of output.

        """
        super().build(use_jit=use_jit, verbose=verbose)

        self._constants["quad_weights"] = 1

        if self._normalize:
            self._normalization = np.mean([scale["a"] for scale in self._scales])

        _Objective.build(self, use_jit=use_jit, verbose=verbose)

    def compute(self, params, constants=None):
        """Compute coil length.

        Parameters
        ----------
        params : dict
            Dictionary of the coil's degrees of freedom.
        constants : dict
            Dictionary of constant data, eg transforms, profiles etc. Defaults to
            self._constants. (Deprecated)

        Returns
        -------
        f : array of floats
            Coil length.

        """
        data = super().compute(params, constants=constants)
        data = tree_leaves(data, is_leaf=lambda x: isinstance(x, dict))
        out = jnp.array([dat["length"] for dat in data])
        return out[self._coilset_tree["objective_mask"]]


class CoilCurvature(_CoilObjective):
    """Coil curvature.

    Targets the local curvature at each grid node for each coil.
    Positive curvature corresponds to "convex" curves (a circle has positive curvature),
    while negative curvature corresponds to "concave" curves.
    Curvature values closer to 0 indicate straighter sections of coils.

    Parameters
    ----------
    coil : CoilSet or Coil
        Coil(s) that are to be optimized
    grid : Grid, optional
        Collocation grid containing the nodes to evaluate at.
        Defaults to ``LinearGrid(N=2 * coil.N + 5)``

    """

    __doc__ = __doc__.rstrip() + collect_docs(
        target_default="``bounds=(0,1).``",
        bounds_default="``bounds=(0,1).``",
        coil=True,
    )

    _scalar = False
    _units = "(m^-1)"
    _print_value_fmt = "Coil curvature: "
    _broadcast_input = "node"

    def __init__(
        self,
        coil,
        target=None,
        bounds=None,
        weight=1,
        normalize=True,
        normalize_target=True,
        loss_function=None,
        deriv_mode="auto",
        grid=None,
        name="coil curvature",
        jac_chunk_size=None,
    ):
        if target is None and bounds is None:
            bounds = (0, 1)

        super().__init__(
            coil,
            ["curvature"],
            target=target,
            bounds=bounds,
            weight=weight,
            normalize=normalize,
            normalize_target=normalize_target,
            loss_function=loss_function,
            deriv_mode=deriv_mode,
            grid=grid,
            name=name,
            jac_chunk_size=jac_chunk_size,
        )

    def build(self, use_jit=True, verbose=1):
        """Build constant arrays.

        Parameters
        ----------
        use_jit : bool, optional
            Whether to just-in-time compile the objective and derivatives.
        verbose : int, optional
            Level of output.

        """
        super().build(use_jit=use_jit, verbose=verbose)

        if self._normalize:
            self._normalization = 1 / np.mean([scale["a"] for scale in self._scales])

        _Objective.build(self, use_jit=use_jit, verbose=verbose)

    def compute(self, params, constants=None):
        """Compute coil curvature.

        Parameters
        ----------
        params : dict
            Dictionary of the coil's degrees of freedom.
        constants : dict
            Dictionary of constant data, eg transforms, profiles etc. Defaults to
            self._constants. (Deprecated)

        Returns
        -------
        f : array of floats
            1D array of coil curvature values.

        """
        data = super().compute(params, constants=constants)
        data = tree_leaves(data, is_leaf=lambda x: isinstance(x, dict))
        out = jnp.concatenate([dat["curvature"] for dat in data])
        return out[self._coilset_tree["objective_mask"]]


class CoilTorsion(_CoilObjective):
    """Coil torsion.

    Targets the local torsion value at each grid node for each coil. Indicative of how
    non-planar the coil is (a torsion value of 0 means the coil is perfectly planar).

    Parameters
    ----------
    coil : CoilSet or Coil
        Coil(s) that are to be optimized
    grid : Grid, optional
        Collocation grid containing the nodes to evaluate at.
        Defaults to ``LinearGrid(N=2 * coil.N + 5)``

    """

    __doc__ = __doc__.rstrip() + collect_docs(
        target_default="``target=0``.",
        bounds_default="``target=0``.",
        coil=True,
    )

    _scalar = False
    _units = "(m^-1)"
    _print_value_fmt = "Coil torsion: "
    _broadcast_input = "node"

    def __init__(
        self,
        coil,
        target=None,
        bounds=None,
        weight=1,
        normalize=True,
        normalize_target=True,
        loss_function=None,
        deriv_mode="auto",
        grid=None,
        name="coil torsion",
        jac_chunk_size=None,
    ):
        if target is None and bounds is None:
            target = 0

        super().__init__(
            coil,
            ["torsion"],
            target=target,
            bounds=bounds,
            weight=weight,
            normalize=normalize,
            normalize_target=normalize_target,
            loss_function=loss_function,
            deriv_mode=deriv_mode,
            grid=grid,
            name=name,
            jac_chunk_size=jac_chunk_size,
        )

    def build(self, use_jit=True, verbose=1):
        """Build constant arrays.

        Parameters
        ----------
        use_jit : bool, optional
            Whether to just-in-time compile the objective and derivatives.
        verbose : int, optional
            Level of output.

        """
        super().build(use_jit=use_jit, verbose=verbose)

        if self._normalize:
            self._normalization = 1 / np.mean([scale["a"] for scale in self._scales])

        _Objective.build(self, use_jit=use_jit, verbose=verbose)

    def compute(self, params, constants=None):
        """Compute coil torsion.

        Parameters
        ----------
        params : dict
            Dictionary of the coil's degrees of freedom.
        constants : dict
            Dictionary of constant data, eg transforms, profiles etc. Defaults to
            self._constants. (Deprecated)

        Returns
        -------
        f : array of floats
            Coil torsion.

        """
        data = super().compute(params, constants=constants)
        data = tree_leaves(data, is_leaf=lambda x: isinstance(x, dict))
        out = jnp.concatenate([dat["torsion"] for dat in data])
        return out[self._coilset_tree["objective_mask"]]


class CoilCurrentLength(CoilLength):
    """Coil current length.

    Targets the coil current length, i.e. current * length for each coil.
    Useful for approximating HTS cost.

    Parameters
    ----------
    coil : CoilSet or Coil
        Coil(s) that are to be optimized
    grid : Grid, optional
        Collocation grid containing the nodes to evaluate at.
        Defaults to ``LinearGrid(N=2 * coil.N + 5)``

    """

    __doc__ = __doc__.rstrip() + collect_docs(
        target_default="``target=0``.",
        bounds_default="``target=0``.",
        coil=True,
    )

    _scalar = False
    _units = "(A*m)"
    _print_value_fmt = "Coil current length: "
    _broadcast_input = "coil"

    def __init__(
        self,
        coil,
        target=None,
        bounds=None,
        weight=1,
        normalize=True,
        normalize_target=True,
        loss_function=None,
        deriv_mode="auto",
        grid=None,
        name="coil current length",
        jac_chunk_size=None,
    ):
        if target is None and bounds is None:
            target = 0

        super().__init__(
            coil,
            target=target,
            bounds=bounds,
            weight=weight,
            normalize=normalize,
            normalize_target=normalize_target,
            loss_function=loss_function,
            deriv_mode=deriv_mode,
            grid=grid,
            name=name,
            jac_chunk_size=jac_chunk_size,
        )

    def build(self, use_jit=True, verbose=1):
        """Build constant arrays.

        Parameters
        ----------
        use_jit : bool, optional
            Whether to just-in-time compile the objective and derivatives.
        verbose : int, optional
            Level of output.

        """
        super().build(use_jit=use_jit, verbose=verbose)

        self._constants["quad_weights"] = 1

        if self._normalize:
            mean_length = np.mean([scale["a"] for scale in self._scales])
            params = tree_leaves(
                self.things[0].params_dict, is_leaf=lambda x: isinstance(x, dict)
            )
            mean_current = np.mean([np.abs(param["current"]) for param in params])
            mean_current = np.max((mean_current, 1))
            self._normalization = mean_current * mean_length

        _Objective.build(self, use_jit=use_jit, verbose=verbose)

    def compute(self, params, constants=None):
        """Compute coil current length (current * length).

        Parameters
        ----------
        params : dict
            Dictionary of the coil's degrees of freedom.
        constants : dict
            Dictionary of constant data, eg transforms, profiles etc. Defaults to
            self._constants. (Deprecated)

        Returns
        -------
        f : array of floats

        """
        lengths = super().compute(params, constants=constants)
        params = tree_leaves(params, is_leaf=lambda x: isinstance(x, dict))
        currents = jnp.concatenate([param["current"] for param in params])
        out = jnp.atleast_1d(lengths * currents[self._coilset_tree["objective_mask"]])
        return out


class CoilIntegratedCurvature(_CoilObjective):
    """Coil integrated curvature.

    If a curve is convex, then the following condition must be true: ∫ κ ||∂ₛx|| ds = 2π
    where κ is the scalar (unsigned) curvature, ∂ₛx is tangent to the curve,
    and s is the curve parameter.

    Parameters
    ----------
    coil : CoilSet or Coil
        Coil(s) that are to be optimized
    grid : Grid, optional
        Collocation grid containing the nodes to evaluate at.
        Defaults to ``LinearGrid(N=2 * coil.N + 5, endpoint=True)``

    """

    __doc__ = __doc__.rstrip() + collect_docs(
        target_default="``target=2*np.pi``.",
        bounds_default="``target=2*np.pi``.",
        coil=True,
    )

    _scalar = False  # not always a scalar, if a coilset is passed in
    _units = "(dimensionless)"
    _print_value_fmt = "Integrated curvature: "
    _broadcast_input = "coil"

    def __init__(
        self,
        coil,
        target=None,
        bounds=None,
        weight=1,
        normalize=True,
        normalize_target=True,
        loss_function=None,
        deriv_mode="auto",
        grid=None,
        name="coil integrated curvature",
        jac_chunk_size=None,
    ):
        if target is None and bounds is None:
            target = 2 * np.pi
        super().__init__(
            coil,
            ["ds", "x_s", "curvature"],
            target=target,
            bounds=bounds,
            weight=weight,
            normalize=normalize,
            normalize_target=normalize_target,
            loss_function=loss_function,
            deriv_mode=deriv_mode,
            grid=grid,
            name=name,
            jac_chunk_size=jac_chunk_size,
        )

    def build(self, use_jit=True, verbose=1):
        """Build constant arrays.

        Parameters
        ----------
        use_jit : bool, optional
            Whether to just-in-time compile the objective and derivatives.
        verbose : int, optional
            Level of output.

        """
        super().build(use_jit=use_jit, verbose=verbose)

        self._constants["quad_weights"] = 1

        _Objective.build(self, use_jit=use_jit, verbose=verbose)

    def compute(self, params, constants=None):
        """Compute integrated curvature.

        Parameters
        ----------
        params : dict
            Dictionary of the coil's degrees of freedom.
        constants : dict
            Dictionary of constant data, e.g. transforms, profiles etc. Defaults to
            self._constants. (Deprecated)

        Returns
        -------
        f : array of floats
            Integrated curvature.

        """
        data = super().compute(params, constants=constants)
        data = tree_leaves(data, is_leaf=lambda x: isinstance(x, dict))
        out = jnp.array(
            [
                jnp.sum(
                    jnp.abs(dat["curvature"]) * safenorm(dat["x_s"], axis=1) * dat["ds"]
                )
                for dat in data
            ]
        )
        return out[self._coilset_tree["objective_mask"]]


class _PerCoilJacobianMixin:
    """Exact Jacobian of a per-coil distance objective, assembled coil by coil.

    Ported from the structure of XCoil (github.com/PedroFranciscoGil/XCoil). Reverse
    mode AD of these objectives re-runs the whole pairwise distance computation once per
    output row, i.e. ``O(num_coils^3)`` for coil-coil distances. Here instead:

    1. The physical coil positions ``x_l`` and their derivatives wrt the parameters of
       the base coil they belong to are computed once, by forward mode AD with one
       tangent per *coil parameter* (shared by all coils, since each position depends on
       one coil only): ``dim_c`` passes instead of ``num_coils * dim_c``.
    2. Each output row is differentiated wrt the positions only, which costs about one
       evaluation of that row.
    3. Both are contracted per coil, and the copies of a base coil are summed.

    The result equals the AD Jacobian to rounding.
    """

    def _pc_pos_fun(self, coilset, grid):
        def pos(p2d):
            params = coilset.unpack_params(jnp.ravel(p2d))
            return coilset._compute_position(params=params, grid=grid, basis="xyz")

        return pos

    def _pc_build(self, coilset, grid):
        """Decide whether the per-coil Jacobian applies; return the coil map or None."""
        from desc.magnetic_fields._coilset_bn import is_fast_coilset

        self._pc_ok = bool(
            self._fast_jac
            and self._loss_function is None
            and is_fast_coilset(coilset)
        )
        if not self._pc_ok:
            return None
        C = len(coilset)
        p = jnp.reshape(coilset.pack_params(coilset.params_dict), (C, -1))
        pos = self._pc_pos_fun(coilset, grid)
        T = jnp.eye(C)[:, :, None] * jnp.ones_like(p)[None]
        dX = jax.jit(jax.vmap(lambda t: jax.jvp(pos, (p,), (t,))[1]))(T)
        nrm = np.asarray(jnp.sqrt(jnp.sum(dX**2, axis=(2, 3))))  # (C, num_coils)
        base = np.argmax(nrm, axis=0)
        others = nrm.copy()
        others[base, np.arange(nrm.shape[1])] = 0.0
        if np.any(others > 1e-12 * nrm.max()):  # a position depends on several coils
            self._pc_ok = False
            return None
        return jnp.asarray(base)

    def _pc_positions(self, coilset, grid, params):
        """Positions (P, q, 3) and d positions / d own-coil params (P, q, 3, dim_c)."""
        if not isinstance(params, (jnp.ndarray, np.ndarray)):
            params = coilset.pack_params(params)
        p2d = jnp.reshape(params, (len(coilset), -1))
        x, f_jvp = jax.linearize(self._pc_pos_fun(coilset, grid), p2d)
        dim_c = p2d.shape[1]
        T = jnp.eye(dim_c)[:, None, :] * jnp.ones_like(p2d)[None]
        dX = jax.vmap(f_jvp)(T)  # (dim_c, P, q, 3)
        return x, jnp.moveaxis(dX, 0, -1), p2d.shape

    def _pc_jacobian(self, op, args, kwargs):
        raw_constants = kwargs.get("constants", None)
        constants = self._get_deprecated_constants(raw_constants)
        f, J = self._pc_unscaled_and_jac(args[0], constants)
        if op == "unscaled":
            post = lambda f: f
        elif op == "scaled":
            post = lambda f: self._scale(f, constants=raw_constants)
        else:
            post = lambda f: self._scale(self._shift(f), constants=raw_constants)
        # post-processing is elementwise, so its Jacobian is diagonal
        _, d = jax.jvp(post, (f,), (jnp.ones_like(f),))
        return (d[:, None] * J,)

    @jit
    def jac_scaled(self, *args, **kwargs):
        """Compute Jacobian matrix of self.compute_scaled wrt x."""
        if self._pc_ok:
            return self._pc_jacobian("scaled", args, kwargs)
        return super().jac_scaled(*args, **kwargs)

    @jit
    def jac_scaled_error(self, *args, **kwargs):
        """Compute Jacobian matrix of self.compute_scaled_error wrt x."""
        if self._pc_ok:
            return self._pc_jacobian("scaled_error", args, kwargs)
        return super().jac_scaled_error(*args, **kwargs)

    @jit
    def jac_unscaled(self, *args, **kwargs):
        """Compute Jacobian matrix of self.compute_unscaled wrt x."""
        if self._pc_ok:
            return self._pc_jacobian("unscaled", args, kwargs)
        return super().jac_unscaled(*args, **kwargs)

    def _set_derivatives(self):
        # the Jacobian is assembled directly, so Jacobian-vector products use it
        # ("rev" branch of _Objective._jvp)
        if getattr(self, "_pc_ok", False):
            self._deriv_mode = "rev"
        else:
            super()._set_derivatives()


class CoilSetMinDistance(_PerCoilJacobianMixin, _Objective):
    """Target the minimum distance between coils in a coilset.

    Will yield one value per coil in the coilset, which is the minimum distance to
    another coil in that coilset.

    Parameters
    ----------
    coil : CoilSet
        Coil(s) that are to be optimized.
    grid : Grid, list, optional
        Collocation grid used to discretize each coil. Defaults to the default grid
        for the given coil-type, see ``coils.py`` and ``curve.py`` for more details.
        If a list, must have the same structure as coils.
    use_softmin: bool, optional
        Use softmin or hard min. Softmin is a smooth approximation to the actual minimum
        distance that may give smoother gradients, at the expense of being slightly more
        expensive and only an approximate minimum.
    softmin_alpha: float, optional
        Parameter used for softmin. The larger ``softmin_alpha``, the closer the
        softmin approximates the hardmin. softmin -> hardmin as
        ``softmin_alpha`` -> infinity.
    dist_chunk_size : int > 0, optional
        When computing distances, how many coils to consider at once. Default is all
        coils, which is generally the fastest but requires the most memory. If there are
        a large number of coils, or if the resolution is very high, setting this to a
        small value will reduce peak memory usage at the cost of slightly increased
        runtime.
    num_neighbors : int, optional
        Limit the pairwise distance computation to the num_neighbors nearest neighbors
        per coil, determined by centroid distance. This is helpful for reducing memory
        usage when you have hundreds of small coils, with a recommended value of about
        num_neighbors = 20. Default value of None or num_neighbors >= num_coils - 1
        computes the full pairwise distances.
    fast_jac : bool, optional
        Whether to assemble the Jacobian coil by coil (exact, much faster for many
        coils) instead of with automatic differentiation of the whole objective. Only
        used for a CoilSet of coils of one type, with no loss function. Default True.
    pair_window : int, optional
        Keep only the ``pair_window`` coils closest to each coil, measured by the
        closest distance between their points, when computing that coil's minimum
        distance and its derivatives. The selection is not differentiated. With a hard
        min the result is unchanged for any ``pair_window >= 1``; with softmin, only
        the contributions of farther coils are dropped. This makes the Jacobian cost
        grow linearly instead of quadratically with the number of coils. Applied after
        ``num_neighbors``. Default None keeps all coils.

    """

    __doc__ = __doc__.rstrip() + collect_docs(
        target_default="``bounds=(1,np.inf)``.",
        bounds_default="``bounds=(1,np.inf)``.",
        coil=True,
    )

    _static_attrs = _Objective._static_attrs + [
        "_use_softmin",
        "_dist_chunk_size",
        "_fast_jac",
        "_pc_ok",
        "_num_neighbors",
        "_pair_window",
    ]

    _scalar = False
    _units = "(m)"
    _print_value_fmt = "Minimum coil-coil distance: "

    def __init__(
        self,
        coil,
        target=None,
        bounds=None,
        weight=1,
        normalize=True,
        normalize_target=True,
        loss_function=None,
        deriv_mode="auto",
        grid=None,
        name="coil-coil minimum distance",
        jac_chunk_size=None,
        use_softmin=False,
        softmin_alpha=1.0,
        dist_chunk_size=None,
        num_neighbors=None,
        fast_jac=True,
        pair_window=None,
    ):
        from desc.coils import CoilSet

        if target is None and bounds is None:
            bounds = (1, np.inf)
        self._grid = grid
        self._use_softmin = use_softmin
        self._softmin_alpha = softmin_alpha
        self._dist_chunk_size = dist_chunk_size
        self._fast_jac = fast_jac
        self._pc_ok = False
        self._num_neighbors = num_neighbors
        self._pair_window = pair_window
        errorif(
            not isinstance(coil, CoilSet),
            ValueError,
            "coil must be of type CoilSet, not an individual Coil",
        )
        super().__init__(
            things=coil,
            target=target,
            bounds=bounds,
            weight=weight,
            normalize=normalize,
            normalize_target=normalize_target,
            loss_function=loss_function,
            deriv_mode=deriv_mode,
            name=name,
            jac_chunk_size=jac_chunk_size,
        )

    def build(self, use_jit=True, verbose=1):
        """Build constant arrays.

        Parameters
        ----------
        use_jit : bool, optional
            Whether to just-in-time compile the objective and derivatives.
        verbose : int, optional
            Level of output.

        """
        coilset = self.things[0]
        grid = self._grid or None

        self._dim_f = coilset.num_coils
        self._constants = {"coilset": coilset, "grid": grid, "quad_weights": 1.0}
        self._constants["coil_map"] = self._pc_build(coilset, grid)

        if self._normalize:
            coils = tree_leaves(coilset, is_leaf=lambda x: not hasattr(x, "__len__"))
            scales = [compute_scaling_factors(coil)["a"] for coil in coils]
            self._normalization = np.mean(scales)  # mean length of coils

        super().build(use_jit=use_jit, verbose=verbose)

    def compute(self, params, constants=None):
        """Compute minimum distances between coils.

        Parameters
        ----------
        params : dict
            Dictionary of coilset degrees of freedom, eg CoilSet.params_dict
        constants : dict
            Dictionary of constant data, eg transforms, profiles etc.
            Defaults to self._constants. (Deprecated)

        Returns
        -------
        f : array of floats
            Minimum distance to another coil for each coil in the coilset.

        """
        constants = self._get_deprecated_constants(constants)
        pts = constants["coilset"]._compute_position(
            params=params, grid=constants["grid"], basis="xyz"
        )  # pts.shape = (num_coils, num_nodes, 3)
        k = jnp.arange(self.dim_f)
        body = lambda k: self._row(k, pts)
        min_dist_per_coil = vmap_chunked(body, chunk_size=self._dist_chunk_size)(k)
        return min_dist_per_coil

    def _partners(self, k, pts):
        """Indices of the coils that physical coil k is compared with."""
        num_coils = self.dim_f
        if self._num_neighbors is not None and self._num_neighbors < num_coils - 1:
            centroids = jnp.mean(pts, axis=1)  # (num_coils, 3)
            centroid_dists = safenorm(centroids[:, None] - centroids[None, :], axis=-1)
            centroid_dists = centroid_dists.at[jnp.diag_indices(num_coils)].set(jnp.inf)
            idx = jnp.argsort(centroid_dists[k])[: self._num_neighbors]
        else:  # consider all other coils
            idx = jnp.delete(
                jnp.arange(num_coils), k, axis=0, assume_unique_indices=True
            )
        if self._pair_window is not None and self._pair_window < idx.size:
            # keep the coils whose closest point pair is nearest
            a, b = pts[k], pts[idx]  # (q, 3), (n, q, 3)
            d2 = (
                jnp.sum(a**2, axis=-1)[None, :, None]
                + jnp.sum(b**2, axis=-1)[:, None, :]
                - 2 * jnp.einsum("qa,npa->nqp", a, b)
            )
            d2 = jnp.min(d2, axis=(1, 2))
            idx = idx[jax.lax.top_k(-d2, self._pair_window)[1]]
        return jax.lax.stop_gradient(idx)

    def _row_pts(self, coil_pts, other_pts):
        """Minimum distance from the points of one coil to those of other coils."""
        dist = safenorm(coil_pts[None, :, None] - other_pts[:, None], axis=-1)
        if self._use_softmin:
            return softmin(dist, self._softmin_alpha)
        return jnp.min(dist)

    def _row(self, k, pts):
        """Minimum distance from physical coil k to the other coils."""
        return self._row_pts(pts[k], pts[self._partners(k, pts)])

    def _pc_unscaled_and_jac(self, params, constants):
        coilset = constants["coilset"]
        pts, dX, (C, dim_c) = self._pc_positions(coilset, constants["grid"], params)
        coil_map = constants["coil_map"]

        num_coils = self.dim_f
        pruned = (
            self._num_neighbors is not None and self._num_neighbors < num_coils - 1
        ) or (self._pair_window is not None and self._pair_window < num_coils - 1)

        def row(k):
            if not pruned:  # every coil enters every row
                f, G = jax.value_and_grad(self._row, argnums=1)(k, pts)  # (P, q, 3)
                H = jnp.einsum("lqa,lqai->li", G, dX)  # (P, dim_c)
                return f, jax.ops.segment_sum(H, coil_map, num_segments=C).ravel()
            # only coil k and its partners enter row k
            idx = self._partners(k, pts)
            f, (g0, g1) = jax.value_and_grad(self._row_pts, argnums=(0, 1))(
                pts[k], pts[idx]
            )
            H0 = jnp.einsum("qa,qai->i", g0, dX[k])  # (dim_c,)
            H1 = jnp.einsum("lqa,lqai->li", g1, dX[idx])  # (num_partners, dim_c)
            Jk = jnp.zeros((C, dim_c)).at[coil_map[k]].add(H0)
            return f, Jk.at[coil_map[idx]].add(H1).ravel()

        f, J = vmap_chunked(row, chunk_size=self._dist_chunk_size)(
            jnp.arange(self.dim_f)
        )
        return f, J


class PlasmaCoilSetDistanceBound(_PerCoilJacobianMixin, _Objective):
    """Target the distance between the plasma and coilset.

    Will yield one or two values per coil in the coilset, depending on the mode
    variable, which is the minimum and/or maximum distance from that coil to the
    plasma boundary surface. If ``max`` or ``min`` mode is selected, only one value
    is returned. If ``bound`` mode is selected, two values are returned per coil,
    which are the minimum and maximum distance from the coil to the plasma boundary
    surface. The minima for all coils are returned first, then the maxima in a
    flattened array as applicable.

    NOTE: By default, assumes the plasma boundary is not fixed and its coordinates are
    computed at every iteration, for example if the equilibrium is changing in a
    single-stage optimization.
    If the plasma boundary is fixed, set eq_fixed=True to precompute the last closed
    flux surface coordinates and improve the efficiency of the calculation.

    Parameters
    ----------
    eq : Equilibrium or FourierRZToroidalSurface
        Equilibrium (or FourierRZToroidalSurface) that will be optimized
        to satisfy the Objective.
    coil : CoilSet
        Coil(s) that are to be optimized.
    mode: string, optional
        One of ``bound``, ``min``, or ``max`` for bounding both min and max plasma-coil
        distance or targeting only min or max plasma-coil distance.
        Defaults to ``bound``.
    plasma_grid : Grid, optional
        Collocation grid containing the nodes to evaluate plasma geometry at.
        Defaults to ``LinearGrid(M=eq.M_grid, N=eq.N_grid)``.
    coil_grid : Grid, list, optional
        Collocation grid containing the nodes to evaluate coilset geometry at.
        Defaults to the default grid for the given coil-type, see ``coils.py``
        and ``curve.py`` for more details.
        If a list, must have the same structure as coils.
    eq_fixed: bool, optional
        Whether the equilibrium is fixed or not. If True, the last closed flux surface
        is fixed and its coordinates are precomputed, which saves on computation time
        during optimization, and self.things = [coil] only.
        If False, the surface coordinates are computed at every iteration.
        False by default, so that self.things = [coil, eq].
    coils_fixed: bool, optional
        Whether the coils are fixed or not. If True, the coils
        are fixed and their coordinates are precomputed, which saves on computation time
        during optimization, and self.things = [eq] only.
        If False, the coil coordinates are computed at every iteration.
        False by default, so that self.things = [coil, eq].
    use_softmin: bool, optional
        Use softmin (softmax) or hard min (max). Softmin is a smooth approximation to
        the actual minimum distance that may give smoother gradients, at the expense of
        being slightly more expensive and only an approximate extremum.
    softmin_alpha: float, optional
        Parameter used for softmin. The larger ``softmin_alpha``, the closer the
        softmin (softmax) approximates the hardmin (hardmax). softmin -> hardmin as
        ``softmin_alpha`` -> infinity.
    dist_chunk_size : int > 0, optional
        When computing distances, how many coils to consider at once. Default is all
        coils, which is generally the fastest but requires the most memory. If there are
        a large number of coils, or if the resolution is very high, setting this to a
        small value will reduce peak memory usage at the cost of slightly increased
        runtime.
    fast_jac : bool, optional
        Whether to assemble the Jacobian coil by coil (exact, much faster for many
        coils) instead of with automatic differentiation of the whole objective. Only
        used for a CoilSet of coils of one type, with no loss function. Default True.
    point_window : int, optional
        For each coil point, keep only the ``point_window`` nearest plasma points when
        computing distances and their derivatives. The selection is not
        differentiated. With a hard min/max the result is unchanged for any
        ``point_window >= 1``; with softmin, only the contributions of farther plasma
        points are dropped. Default None keeps all plasma points.

    """

    __doc__ = __doc__.rstrip() + collect_docs(
        target_default="``bounds=(0,1)``.",
        bounds_default="``bounds=(0,1)``.",
        coil=True,
    )
    _static_attrs = _Objective._static_attrs + [
        "_mode",
        "_eq_fixed",
        "_coils_fixed",
        "_use_softmin",
        "_dist_chunk_size",
        "_fast_jac",
        "_pc_ok",
        "_point_window",
    ]

    _scalar = False
    _units = "(m)"
    _print_value_fmt = "Plasma-coil distance: "

    def __init__(
        self,
        eq,
        coil,
        mode="bound",
        target=None,
        bounds=None,
        weight=1,
        normalize=True,
        normalize_target=True,
        loss_function=None,
        deriv_mode="auto",
        plasma_grid=None,
        coil_grid=None,
        eq_fixed=False,
        coils_fixed=False,
        name="plasma-coil distance",
        jac_chunk_size=None,
        use_softmin=False,
        softmin_alpha=1.0,
        dist_chunk_size=None,
        fast_jac=True,
        point_window=None,
    ):
        if target is None and bounds is None:
            bounds = (0, 1)
        errorif(
            mode not in ["bound", "max", "min"],
            ValueError,
            "mode must be 'bound', 'max', or 'min'",
        )
        self._eq = eq
        self._coil = coil
        self._mode = mode
        self._plasma_grid = plasma_grid
        self._coil_grid = coil_grid
        self._eq_fixed = eq_fixed
        self._coils_fixed = coils_fixed
        self._use_softmin = use_softmin
        self._softmin_alpha = softmin_alpha
        self._dist_chunk_size = dist_chunk_size
        self._fast_jac = fast_jac
        self._point_window = point_window
        self._pc_ok = False
        errorif(eq_fixed and coils_fixed, ValueError, "Cannot fix both eq and coil")
        things = []
        if not eq_fixed:
            things.append(eq)
        if not coils_fixed:
            things.append(coil)
        super().__init__(
            things=things,
            target=target,
            bounds=bounds,
            weight=weight,
            normalize=normalize,
            normalize_target=normalize_target,
            loss_function=loss_function,
            deriv_mode=deriv_mode,
            name=name,
            jac_chunk_size=jac_chunk_size,
        )

    def build(self, use_jit=True, verbose=1):
        """Build constant arrays.

        Parameters
        ----------
        use_jit : bool, optional
            Whether to just-in-time compile the objective and derivatives.
        verbose : int, optional
            Level of output.

        """
        if self._eq_fixed:
            eq = self._eq
            coil = self.things[0]
        elif self._coils_fixed:
            eq = self.things[0]
            coil = self._coil
        else:
            eq = self.things[0]
            coil = self.things[1]
        default_M = 2 * eq.M if not hasattr(eq, "_M_grid") else eq.M_grid
        default_N = 2 * eq.N if not hasattr(eq, "_M_grid") else eq.N_grid
        plasma_grid = self._plasma_grid or LinearGrid(
            M=default_M, N=default_N, NFP=eq.NFP
        )
        coil_grid = self._coil_grid or None
        warnif(
            not np.allclose(plasma_grid.nodes[:, 0], 1),
            UserWarning,
            "Plasma/Surface grid includes interior points, should be rho=1.",
        )

        if self._mode == "bound":
            self._dim_f = 2 * coil.num_coils
        else:  # min or max mode
            self._dim_f = coil.num_coils
        self._data_keys = ["R", "phi", "Z"]

        eq_profiles = get_profiles(self._data_keys, obj=eq, grid=plasma_grid)
        eq_transforms = get_transforms(self._data_keys, obj=eq, grid=plasma_grid)

        self._constants = {
            "eq": eq,
            "coil": coil,
            "coil_grid": coil_grid,
            "eq_profiles": eq_profiles,
            "eq_transforms": eq_transforms,
            "quad_weights": 1.0,
        }

        if self._eq_fixed:
            # precompute the equilibrium surface coordinates
            data = compute_fun(
                eq,
                self._data_keys,
                params=eq.params_dict,
                transforms=eq_transforms,
                profiles=eq_profiles,
            )
            rpz = jnp.array([data["R"], data["phi"], data["Z"]]).T
            rpz = copy_rpz_periods(rpz, plasma_grid.NFP)
            plasma_pts = rpz2xyz(rpz)
            self._constants["plasma_coords"] = plasma_pts
        if self._coils_fixed:
            coils_pts = coil._compute_position(params=coil.params_dict, grid=coil_grid)
            self._constants["coil_coords"] = coils_pts

        self._pc_ok = False
        if self._eq_fixed:
            self._constants["coil_map"] = self._pc_build(coil, coil_grid)
        if self._normalize:
            scales = compute_scaling_factors(eq)
            self._normalization = scales["a"]

        super().build(use_jit=use_jit, verbose=verbose)

    def compute(self, params_1, params_2=None, constants=None):
        """Compute minimum/maximum distance between coils and the plasma/surface.

        Parameters
        ----------
        params_1 : dict
            Dictionary of coilset degrees of freedom, eg ``CoilSet.params_dict`` if
            self._coils_fixed is False, else is the equilibrium or surface degrees of
            freedom
        params_2 : dict
            Dictionary of equilibrium or surface degrees of freedom,
            eg ``Equilibrium.params_dict``
            Only required if ``self._eq_fixed = False``.
        constants : dict
            Dictionary of constant data, eg transforms, profiles etc.
            Defaults to self._constants. (Deprecated)

        Returns
        -------
        f : array of floats
            Minimum/maximum distance from coil to surface for each coil in the coilset.

        """
        constants = self._get_deprecated_constants(constants)
        if self._eq_fixed:
            coils_params = params_1
        elif self._coils_fixed:
            eq_params = params_1
        else:
            eq_params = params_1
            coils_params = params_2

        # coil pts; shape(ncoils,coils_grid.num_nodes,3)
        if self._coils_fixed:
            coils_pts = constants["coil_coords"]
        else:
            coils_pts = constants["coil"]._compute_position(
                params=coils_params, grid=constants["coil_grid"]
            )

        # plasma pts; shape(plasma_grid.num_nodes,3)
        if self._eq_fixed:
            plasma_pts = constants["plasma_coords"]
        else:
            data = compute_fun(
                constants["eq"],
                self._data_keys,
                params=eq_params,
                transforms=constants["eq_transforms"],
                profiles=constants["eq_profiles"],
            )
            rpz = jnp.array([data["R"], data["phi"], data["Z"]]).T
            rpz = copy_rpz_periods(rpz, constants["eq_transforms"]["grid"].NFP)
            plasma_pts = rpz2xyz(rpz)

        def body(k):
            return self._row(coils_pts[k], plasma_pts)

        if self._mode == "bound":
            k = jnp.arange(self.dim_f // 2)
        else:
            k = jnp.arange(self.dim_f)
        extreme_dist_per_coil = vmap_chunked(body, chunk_size=self._dist_chunk_size)(k)
        # if mode is bound, flatten the output
        extreme_dist_per_coil = extreme_dist_per_coil.flatten()
        return extreme_dist_per_coil

    def _row(self, coil_pts, plasma_pts):
        """Min and/or max distance from one physical coil to the plasma."""
        if self._point_window is not None and self._point_window < plasma_pts.shape[0]:
            # nearest plasma points to each coil point; shape(window,coil_nodes,3)
            d2 = (
                jnp.sum(coil_pts**2, axis=-1)[:, None]
                + jnp.sum(plasma_pts**2, axis=-1)[None, :]
                - 2 * coil_pts @ plasma_pts.T
            )
            idx = jax.lax.stop_gradient(jax.lax.top_k(-d2, self._point_window)[1])
            plasma_pts = jnp.swapaxes(plasma_pts[idx], 0, 1)
        else:
            plasma_pts = plasma_pts[:, None, :]
        # dist btwn pts; shape(plasma_grid.num_nodes or window,coil_grid.num_nodes)
        dist = safenorm(coil_pts[None, :, :] - plasma_pts, axis=-1)
        if self._use_softmin:
            # minimum over plasma points, then max over coil points
            max = softmax(
                softmin(dist, self._softmin_alpha, axis=0), self._softmin_alpha
            )
            # minimum over all points
            min = softmin(dist, self._softmin_alpha)
        else:
            max = jnp.max(jnp.min(dist, axis=0))
            min = jnp.min(dist)
        if self._mode == "max":
            return max
        if self._mode == "min":
            return min
        return jnp.array([min, max])

    def _pc_unscaled_and_jac(self, params, constants):
        # only built when the equilibrium is fixed: row k depends on coil k only
        coilset = constants["coil"]
        pts, dX, (C, dim_c) = self._pc_positions(
            coilset, constants["coil_grid"], params
        )
        plasma_pts = constants["plasma_coords"]
        coil_map = constants["coil_map"]
        P = pts.shape[0]

        def row(k):
            fun = lambda x: jnp.atleast_1d(self._row(x, plasma_pts))
            f, vjp = jax.vjp(fun, pts[k])
            (G,) = jax.vmap(vjp)(jnp.eye(f.size))  # (nrow, q, 3)
            H = jnp.einsum("rqa,qai->ri", G, dX[k])  # (nrow, dim_c)
            Jk = jnp.zeros((f.size, C, dim_c)).at[:, coil_map[k]].set(H)
            return f, Jk.reshape(f.size, C * dim_c)

        f, J = vmap_chunked(row, chunk_size=self._dist_chunk_size)(jnp.arange(P))
        return f.reshape(-1), J.reshape(-1, C * dim_c)


class PlasmaCoilSetMinDistance(PlasmaCoilSetDistanceBound):
    """Target the minimum distance between the plasma and coilset.

    Will yield one value per coil in the coilset, which is the minimum distance from
    that coil to the plasma boundary surface.

    NOTE: By default, assumes the plasma boundary is not fixed and its coordinates are
    computed at every iteration, for example if the equilibrium is changing in a
    single-stage optimization.
    If the plasma boundary is fixed, set eq_fixed=True to precompute the last closed
    flux surface coordinates and improve the efficiency of the calculation.

    Parameters
    ----------
    eq : Equilibrium or FourierRZToroidalSurface
        Equilibrium (or FourierRZToroidalSurface) that will be optimized
        to satisfy the Objective.
    coil : CoilSet
        Coil(s) that are to be optimized.
    plasma_grid : Grid, optional
        Collocation grid containing the nodes to evaluate plasma geometry at.
        Defaults to ``LinearGrid(M=eq.M_grid, N=eq.N_grid)``.
    coil_grid : Grid, list, optional
        Collocation grid containing the nodes to evaluate coilset geometry at.
        Defaults to the default grid for the given coil-type, see ``coils.py``
        and ``curve.py`` for more details.
        If a list, must have the same structure as coils.
    eq_fixed: bool, optional
        Whether the equilibrium is fixed or not. If True, the last closed flux surface
        is fixed and its coordinates are precomputed, which saves on computation time
        during optimization, and self.things = [coil] only.
        If False, the surface coordinates are computed at every iteration.
        False by default, so that self.things = [coil, eq].
    coils_fixed: bool, optional
        Whether the coils are fixed or not. If True, the coils
        are fixed and their coordinates are precomputed, which saves on computation time
        during optimization, and self.things = [eq] only.
        If False, the coil coordinates are computed at every iteration.
        False by default, so that self.things = [coil, eq].
    use_softmin: bool, optional
        Use softmin or hard min. Softmin is a smooth approximation to the actual minimum
        distance that may give smoother gradients, at the expense of being slightly more
        expensive and only an approximate minimum.
    softmin_alpha: float, optional
        Parameter used for softmin. The larger ``softmin_alpha``, the closer the
        softmin approximates the hardmin. softmin -> hardmin as
        ``softmin_alpha`` -> infinity.
    dist_chunk_size : int > 0, optional
        When computing distances, how many coils to consider at once. Default is all
        coils, which is generally the fastest but requires the most memory. If there are
        a large number of coils, or if the resolution is very high, setting this to a
        small value will reduce peak memory usage at the cost of slightly increased
        runtime.
    fast_jac : bool, optional
        Whether to assemble the Jacobian coil by coil (exact, much faster for many
        coils) instead of with automatic differentiation of the whole objective. Only
        used for a CoilSet of coils of one type, with no loss function. Default True.
    point_window : int, optional
        For each coil point, keep only the ``point_window`` nearest plasma points when
        computing distances and their derivatives. The selection is not
        differentiated. With a hard min the result is unchanged for any
        ``point_window >= 1``; with softmin, only the contributions of farther plasma
        points are dropped. Default None keeps all plasma points.

    """

    __doc__ = __doc__.rstrip() + collect_docs(
        target_default="``bounds=(1,np.inf)``.",
        bounds_default="``bounds=(1,np.inf)``.",
        coil=True,
    )

    _static_attrs = PlasmaCoilSetDistanceBound._static_attrs
    _scalar = False
    _units = "(m)"
    _print_value_fmt = "Minimum plasma-coil distance: "

    def __init__(
        self,
        eq,
        coil,
        target=None,
        bounds=None,
        weight=1,
        normalize=True,
        normalize_target=True,
        loss_function=None,
        deriv_mode="auto",
        plasma_grid=None,
        coil_grid=None,
        eq_fixed=False,
        coils_fixed=False,
        name="plasma-coil minimum distance",
        jac_chunk_size=None,
        use_softmin=False,
        softmin_alpha=1.0,
        dist_chunk_size=None,
        fast_jac=True,
        point_window=None,
    ):
        if target is None and bounds is None:
            bounds = (1, np.inf)
        super().__init__(
            eq=eq,
            coil=coil,
            mode="min",
            target=target,
            bounds=bounds,
            weight=weight,
            normalize=normalize,
            normalize_target=normalize_target,
            loss_function=loss_function,
            deriv_mode=deriv_mode,
            plasma_grid=plasma_grid,
            coil_grid=coil_grid,
            eq_fixed=eq_fixed,
            coils_fixed=coils_fixed,
            name=name,
            jac_chunk_size=jac_chunk_size,
            use_softmin=use_softmin,
            softmin_alpha=softmin_alpha,
            dist_chunk_size=dist_chunk_size,
            fast_jac=fast_jac,
            point_window=point_window,
        )


class CoilArclengthVariance(_CoilObjective):
    """Variance of ||dx/ds|| along the curve.

    This objective is meant to combat any issues corresponding to non-uniqueness of
    the representation of a curve, in that the same physical curve can be represented
    by different parametrizations by changing the curve parameter [1]_. Note that this
    objective has no effect for ``FourierRZCoil`` and ``FourierPlanarCoil`` which have a
    single unique parameterization (the objective will always return 0 for these types).

    References
    ----------
    .. [1] Wechsung, et al. "Precise stellarator quasi-symmetry can be achieved
       with electromagnetic coils." PNAS (2022)

    Parameters
    ----------
    coil : CoilSet or Coil
        Coil(s) that are to be optimized
    grid : Grid, optional
        Collocation grid containing the nodes to evaluate at.
        Defaults to ``LinearGrid(N=2 * coil.N + 5)``

    """

    __doc__ = __doc__.rstrip() + collect_docs(
        target_default="``target=0``.", bounds_default="``target=0``.", coil=True
    )

    _scalar = False  # Not always a scalar, if a coilset is passed in
    _units = "(m^2)"
    _print_value_fmt = "Coil Arclength Variance: "
    _broadcast_input = "coil"

    def __init__(
        self,
        coils,
        target=None,
        bounds=None,
        weight=1,
        normalize=True,
        normalize_target=True,
        loss_function=None,
        deriv_mode="auto",
        grid=None,
        name="coil arclength variance",
    ):
        if target is None and bounds is None:
            target = 0

        super().__init__(
            coils,
            ["x_s"],
            target=target,
            bounds=bounds,
            weight=weight,
            normalize=normalize,
            normalize_target=normalize_target,
            loss_function=loss_function,
            deriv_mode=deriv_mode,
            grid=grid,
            name=name,
        )

    def build(self, use_jit=True, verbose=1):
        """Build constant arrays.

        Parameters
        ----------
        use_jit : bool, optional
            Whether to just-in-time compile the objective and derivatives.
        verbose : int, optional
            Level of output.

        """
        super().build(use_jit=use_jit, verbose=verbose)

        self._constants["quad_weights"] = 1

        coilset = self.things[0]
        # local import to avoid circular import
        from desc.coils import (
            CoilSet,
            FourierXYCoil,
            FourierXYZCoil,
            SplineXYZCoil,
            _Coil,
        )

        def _is_single_coil(c):
            return isinstance(c, _Coil) and not isinstance(c, CoilSet)

        coils = tree_leaves(coilset, is_leaf=_is_single_coil)
        self._constants["mask"] = np.array(
            [
                int(isinstance(coil, (FourierXYZCoil, SplineXYZCoil, FourierXYCoil)))
                for coil in coils
            ]
        )

        if self._normalize:
            self._normalization = np.mean([scale["a"] ** 2 for scale in self._scales])

        _Objective.build(self, use_jit=use_jit, verbose=verbose)

    def compute(self, params, constants=None):
        """Compute coil arclength variance.

        Parameters
        ----------
        params : dict
            Dictionary of the coil's degrees of freedom.
        constants : dict
            Dictionary of constant data, eg transforms, profiles etc. Defaults to
            self._constants. (Deprecated)

        Returns
        -------
        f : float or array of floats
            Coil arclength variance.
        """
        data = super().compute(params, constants=constants)
        constants = self._get_deprecated_constants(constants)
        data = tree_leaves(data, is_leaf=lambda x: isinstance(x, dict))
        out = jnp.array([jnp.var(jnp.linalg.norm(dat["x_s"], axis=1)) for dat in data])
        return (out * constants["mask"])[self._coilset_tree["objective_mask"]]


class QuadraticFlux(_Objective):
    """Target B*n = 0 on LCFS.

    Uses virtual casing to find plasma component of B and penalizes
    (B_coil + B_plasma)*n. The equilibrium is kept fixed while the
    field is unfixed.

    Note: This objective is intended for coil optimization. For finding the surface
    that minimizes the normal field error, use the SurfaceQuadraticFlux objective.

    Parameters
    ----------
    eq : Equilibrium
        Equilibrium upon whose surface the normal field error
        will be minimized. The equilibrium is kept fixed during the optimization
        with this objective.
    field : MagneticField
        External field produced by coils or other source, which will be optimized to
        minimize the normal field error on the provided equilibrium's surface.
    source_grid : Grid, optional
        Collocation grid containing the nodes for plasma source terms.
        Default grid is detailed in the docs for ``compute_B_plasma``
    eval_grid : Grid, optional
        Collocation grid containing the nodes on the surface at which the
        magnetic field is being calculated and where to evaluate Bn errors.
        Default grid is: ``LinearGrid(rho=np.array([1.0]), M=eq.M_grid, N=eq.N_grid,
        NFP=eq.NFP, sym=False)``
    field_grid : Grid, optional
        Grid used to discretize field (e.g. grid for the magnetic field source from
        coils). Default grid is determined by the specific MagneticField object, see
        the docs of that object's ``compute_magnetic_field`` method for more detail.
    vacuum : bool
        If true, B_plasma (the contribution to the normal field on the boundary from the
        plasma currents) is set to zero.
    bs_chunk_size : int or None
        Size to split Biot-Savart computation into chunks of evaluation points.
        If no chunking should be done or the chunk size is the full input
        then supply ``None``.
    B_plasma_chunk_size : int or None
        Size to split singular integral computation for B_plasma into chunks.
        If no chunking should be done or the chunk size is the full input
        then supply ``None``. Default is ``bs_chunk_size``.
    fast_jac : bool
        If True (default) and ``field`` is a single CoilSet of identical coils
        (not SplineXYZ), evaluate B*n with a fused symmetry-folded kernel and its
        Jacobian with exact per-coil partials (see
        ``desc.magnetic_fields._coilset_bn``), which costs a few field evaluations
        instead of one per optimization variable. Otherwise use autodiff.

    """

    __doc__ = __doc__.rstrip() + collect_docs(
        target_default="``target=0``.",
        bounds_default="``target=0``.",
    )

    _static_attrs = _Objective._static_attrs + [
        "_B_plasma_chunk_size",
        "_bs_chunk_size",
        "_vacuum",
        "_fast_jac",
        "_geom",
    ]

    _scalar = False
    _linear = False
    _print_value_fmt = "Boundary normal field error: "
    _units = "(T m^2)"
    _coordinates = "rtz"

    def __init__(
        self,
        eq,
        field,
        target=None,
        bounds=None,
        weight=1,
        normalize=True,
        normalize_target=True,
        source_grid=None,
        eval_grid=None,
        field_grid=None,
        vacuum=False,
        name="Quadratic flux",
        jac_chunk_size=None,
        *,
        bs_chunk_size=None,
        B_plasma_chunk_size=None,
        fast_jac=True,
        **kwargs,
    ):
        from desc.geometry import FourierRZToroidalSurface

        if target is None and bounds is None:
            target = 0
        self._source_grid = source_grid
        self._eval_grid = eval_grid
        self._eq = eq
        self._field = [field] if not isinstance(field, list) else field
        self._field_grid = field_grid
        self._vacuum = vacuum
        self._bs_chunk_size = bs_chunk_size
        self._B_plasma_chunk_size = setdefault(B_plasma_chunk_size, bs_chunk_size)
        self._fast_jac = bool(fast_jac)
        self._geom = None
        errorif(
            isinstance(eq, FourierRZToroidalSurface),
            TypeError,
            "Detected FourierRZToroidalSurface object "
            "if attempting to find a QFM surface, please use "
            "SurfaceQuadraticFlux objective instead.",
        )
        super().__init__(
            things=self._field,
            target=target,
            bounds=bounds,
            weight=weight,
            normalize=normalize,
            normalize_target=normalize_target,
            name=name,
            jac_chunk_size=jac_chunk_size,
        )

    def build(self, use_jit=True, verbose=1):
        """Build constant arrays.

        Parameters
        ----------
        use_jit : bool, optional
            Whether to just-in-time compile the objective and derivatives.
        verbose : int, optional
            Level of output.

        """
        from desc.magnetic_fields import SumMagneticField

        eq = self._eq

        if self._eval_grid is None:
            eval_grid = LinearGrid(
                rho=np.array([1.0]),
                M=eq.M_grid,
                N=eq.N_grid,
                NFP=eq.NFP,
                sym=False,
            )
            self._eval_grid = eval_grid
        else:
            eval_grid = self._eval_grid

        self._data_keys = ["R", "Z", "n_rho", "phi", "|e_theta x e_zeta|"]

        timer = Timer()
        if verbose > 0:
            print("Precomputing transforms")
        timer.start("Precomputing transforms")

        self._dim_f = eval_grid.num_nodes

        w = eval_grid.weights
        w *= jnp.sqrt(eval_grid.num_nodes)

        eval_profiles = get_profiles(self._data_keys, obj=eq, grid=eval_grid)
        eval_transforms = get_transforms(self._data_keys, obj=eq, grid=eval_grid)
        eval_data = compute_fun(
            eq,
            self._data_keys,
            params=eq.params_dict,
            transforms=eval_transforms,
            profiles=eval_profiles,
        )

        # pre-compute B_plasma because we are assuming eq is fixed
        Bplasma = (
            jnp.zeros(eval_grid.num_nodes)
            if self._vacuum
            else compute_B_plasma(
                eq,
                eval_grid,
                self._source_grid,
                normal_only=True,
                chunk_size=self._B_plasma_chunk_size,
            )
        )

        from desc.magnetic_fields._coilset_bn import (
            coilset_copy_tables,
            is_fast_coilset,
            make_coil_geometry,
        )

        self._fast_jac = (
            self._fast_jac
            and len(self._field) == 1
            and is_fast_coilset(self._field[0])
            and (self._field_grid is None or isinstance(self._field_grid, _Grid))
        )
        fast = None
        if self._fast_jac:
            coilset = self._field[0]
            self._geom = make_coil_geometry(coilset, self._field_grid)
            M, sgn = coilset_copy_tables(coilset)
            rpz = jnp.array([eval_data["R"], eval_data["phi"], eval_data["Z"]]).T
            fast = {
                "M": jnp.asarray(M),
                "s": jnp.asarray(sgn),
                "X": rpz2xyz(rpz),
                "n": rpz2xyz_vec(eval_data["n_rho"], phi=eval_data["phi"]),
            }
        else:
            self._geom = None

        self._constants = {
            "fast": fast,
            "field": SumMagneticField(self._field),
            "field_grid": self._field_grid,
            "quad_weights": w,
            "eval_data": eval_data,
            "eval_transforms": eval_transforms,
            "eval_profiles": eval_profiles,
            "B_plasma": Bplasma,
        }

        timer.stop("Precomputing transforms")
        if verbose > 1:
            timer.disp("Precomputing transforms")

        if self._normalize:
            scales = compute_scaling_factors(eq)
            self._normalization = scales["B"] * scales["R0"] * scales["a"]

        super().build(use_jit=use_jit, verbose=verbose)

    def compute(self, *field_params, constants=None):
        """Compute normal field error on boundary.

        Parameters
        ----------
        field_params : dict
            Dictionary of the external field's degrees of freedom.
        constants : dict
            Dictionary of constant data, eg transforms, profiles etc. Defaults to
            self.constants. (Deprecated)

        Returns
        -------
        f : ndarray
            Bnorm from B_ext and B_plasma

        """
        constants = self._get_deprecated_constants(constants)

        # B_plasma from equilibrium precomputed
        eval_data = constants["eval_data"]
        B_plasma = constants["B_plasma"]

        if self._fast_jac:
            from desc.magnetic_fields._coilset_bn import coilset_bn

            fast = constants["fast"]
            p = self._coil_params_2d(field_params[0])
            B_ext = coilset_bn(
                self._geom, p, fast["X"], fast["n"], fast["M"], fast["s"]
            )
            return (B_ext + B_plasma) * jnp.sqrt(eval_data["|e_theta x e_zeta|"])

        x = jnp.array([eval_data["R"], eval_data["phi"], eval_data["Z"]]).T

        # B_ext is not pre-computed because field is not fixed
        B_ext = constants["field"].compute_magnetic_field(
            x,
            source_grid=constants["field_grid"],
            basis="rpz",
            params=field_params,
            chunk_size=self._bs_chunk_size,
        )
        B_ext = jnp.sum(B_ext * eval_data["n_rho"], axis=-1)
        f = (B_ext + B_plasma) * jnp.sqrt(eval_data["|e_theta x e_zeta|"])
        return f

    def _coil_params_2d(self, params):
        """CoilSet parameters (list of dicts or flat array) as (C, dim_c)."""
        coilset = self._field[0]
        if not isinstance(params, (jnp.ndarray, np.ndarray)):
            params = coilset.pack_params(params)
        return jnp.reshape(params, (len(coilset), -1))

    def _fast_jacobian(self, op, args, kwargs):
        """Exact Jacobian of compute_<op> wrt the CoilSet parameters, per coil."""
        from desc.magnetic_fields._coilset_bn import coilset_bn_and_jac

        raw_constants = kwargs.get("constants", None)
        constants = self._get_deprecated_constants(raw_constants)
        eval_data = constants["eval_data"]
        fast = constants["fast"]
        p = self._coil_params_2d(args[0])
        bn, J = coilset_bn_and_jac(
            self._geom, p, fast["X"], fast["n"], fast["M"], fast["s"]
        )
        sq = jnp.sqrt(eval_data["|e_theta x e_zeta|"])
        f = (bn + constants["B_plasma"]) * sq
        if op == "unscaled":
            post = lambda f: f
        elif op == "scaled":
            post = lambda f: self._scale(f, constants=raw_constants)
        else:
            post = lambda f: self._scale(self._shift(f), constants=raw_constants)
        # post-processing is elementwise, so its Jacobian is diagonal
        _, d = jax.jvp(post, (f,), (jnp.ones_like(f),))
        return ((d * sq)[:, None] * J,)

    def _use_fast_jac(self):
        return self._fast_jac and self._loss_function is None

    @jit
    def jac_scaled(self, *args, **kwargs):
        """Compute Jacobian matrix of self.compute_scaled wrt x."""
        if self._use_fast_jac():
            return self._fast_jacobian("scaled", args, kwargs)
        return super().jac_scaled(*args, **kwargs)

    @jit
    def jac_scaled_error(self, *args, **kwargs):
        """Compute Jacobian matrix of self.compute_scaled_error wrt x."""
        if self._use_fast_jac():
            return self._fast_jacobian("scaled_error", args, kwargs)
        return super().jac_scaled_error(*args, **kwargs)

    @jit
    def jac_unscaled(self, *args, **kwargs):
        """Compute Jacobian matrix of self.compute_unscaled wrt x."""
        if self._use_fast_jac():
            return self._fast_jacobian("unscaled", args, kwargs)
        return super().jac_unscaled(*args, **kwargs)

    def _set_derivatives(self):
        # the per-coil Jacobian is assembled directly, so Jacobian-vector products
        # use it ("rev" branch of _Objective._jvp) instead of one AD pass per column
        if self._fast_jac and self._loss_function is None:
            self._deriv_mode = "rev"
        else:
            super()._set_derivatives()


class SurfaceQuadraticFlux(_Objective):
    """Target B*n = 0 on a surface.

    Used to find a quadratic-flux-minimizing (QFM) surface, so a
    `FourierRZToroidalSurface` should be passed to the objective.
    Should always be used along with a ``ToroidalFlux`` or ``Volume`` objective to
    ensure that the resulting QFM surface has the desired amount of
    flux enclosed and avoid trivial solutions.

    Note: This objective can be used with ``field_fixed=True`` to find the QFM surface
    by fixing the coils, however the surface is always free to change. For coil
    optimization, use the ``QuadraticFlux`` objective.

    Parameters
    ----------
    surface : FourierRZToroidalSurface
        QFM surface upon which the normal field error will be minimized.
    field : MagneticField
        External field produced by coils or other source, which will be optimized to
        minimize the normal field error on the provided QFM surface. May be fixed
        by passing in ``field_fixed=True``
    eval_grid : Grid, optional
        Collocation grid containing the nodes on the surface at which the
        magnetic field is being calculated and where to evaluate Bn errors.
        Default grid is: ``LinearGrid(rho=np.array([1.0]), M=surface.M_grid,``
        ``N=surface.N_grid, NFP=surface.NFP, sym=False)``
    field_grid : Grid, optional
        Grid used to discretize field (e.g. grid for the magnetic field source from
        coils). Default grid is determined by the specific MagneticField object, see
        the docs of that object's ``compute_magnetic_field`` method for more detail.
    field_fixed : bool
        Whether or not to fix the magnetic field's DOFs during the optimization.
    bs_chunk_size : int or None
        Size to split Biot-Savart computation into chunks of evaluation points.
        If no chunking should be done or the chunk size is the full input
        then supply ``None``.

    """

    __doc__ = __doc__.rstrip() + collect_docs(
        target_default="``target=0``.",
        bounds_default="``target=0``.",
    )

    _static_attrs = _Objective._static_attrs + ["_bs_chunk_size", "_field_fixed"]

    _scalar = False
    _linear = False
    _print_value_fmt = "QFM surface normal field error: "
    _units = "(T m^2)"
    _coordinates = "rtz"

    def __init__(
        self,
        surface,
        field,
        target=None,
        bounds=None,
        weight=1,
        normalize=True,
        normalize_target=True,
        eval_grid=None,
        field_grid=None,
        name="Surface Quadratic Flux",
        field_fixed=False,
        jac_chunk_size=None,
        *,
        bs_chunk_size=None,
        **kwargs,
    ):
        if target is None and bounds is None:
            target = 0
        self._eval_grid = eval_grid
        self._surface = surface
        self._field = field
        self._field_grid = field_grid
        self._field_fixed = field_fixed
        self._bs_chunk_size = bs_chunk_size

        things = [surface]
        if not field_fixed:
            things += [field]
        super().__init__(
            things=things,
            target=target,
            bounds=bounds,
            weight=weight,
            normalize=normalize,
            normalize_target=normalize_target,
            name=name,
            jac_chunk_size=jac_chunk_size,
        )

    def build(self, use_jit=True, verbose=1):
        """Build constant arrays.

        Parameters
        ----------
        use_jit : bool, optional
            Whether to just-in-time compile the objective and derivatives.
        verbose : int, optional
            Level of output.

        """
        surface = self._surface

        if self._eval_grid is None:
            eval_grid = LinearGrid(
                rho=np.array([1.0]),
                M=2 * surface.M,
                N=2 * surface.N,
                NFP=surface.NFP,
                sym=False,
            )
            self._eval_grid = eval_grid
        else:
            eval_grid = self._eval_grid

        self._data_keys = ["R", "Z", "n_rho", "phi", "|e_theta x e_zeta|"]

        timer = Timer()
        if verbose > 0:
            print("Precomputing transforms")
        timer.start("Precomputing transforms")

        self._dim_f = eval_grid.num_nodes

        w = eval_grid.weights
        w *= jnp.sqrt(eval_grid.num_nodes)

        eval_profiles = get_profiles(self._data_keys, obj=surface, grid=eval_grid)
        eval_transforms = get_transforms(self._data_keys, obj=surface, grid=eval_grid)
        eval_data = compute_fun(
            surface,
            self._data_keys,
            params=surface.params_dict,
            transforms=eval_transforms,
            profiles=eval_profiles,
        )

        self._constants = {
            "field": self._field,
            "field_grid": self._field_grid,
            "quad_weights": w,
            "eval_data": eval_data,
            "eval_transforms": eval_transforms,
            "eval_profiles": eval_profiles,
        }

        timer.stop("Precomputing transforms")
        if verbose > 1:
            timer.disp("Precomputing transforms")

        if self._normalize:
            scales = compute_scaling_factors(surface)
            Bscale = 1.0  # surface has no inherent B scale
            self._normalization = Bscale * scales["R0"] * scales["a"]

        super().build(use_jit=use_jit, verbose=verbose)

    def compute(self, params_1, params_2=None, constants=None):
        """Compute normal field on surface.

        Parameters
        ----------
        params_1 : dict
            Dictionary of the surface's degrees of freedom.
        params_2 : dict
            Dictionary of the external field's degrees of freedom, only provided if
            if field_fixed=False.
        constants : dict
            Dictionary of constant data, eg transforms, profiles etc. Defaults to
            self.constants. (Deprecated)

        Returns
        -------
        f : ndarray
            Bnorm on the QFM surface from the external field

        """
        constants = self._get_deprecated_constants(constants)
        field_params = params_2 if not self._field_fixed else None
        surf_params = params_1

        eval_data = compute_fun(
            self._surface,
            self._data_keys,
            surf_params,
            constants["eval_transforms"],
            constants["eval_profiles"],
        )
        x = jnp.array([eval_data["R"], eval_data["phi"], eval_data["Z"]]).T
        if field_params is None:
            field_params = constants["field"].params_dict
        B_ext = constants["field"].compute_magnetic_field(
            x,
            source_grid=constants["field_grid"],
            basis="rpz",
            params=field_params,
            chunk_size=self._bs_chunk_size,
        )
        B_ext = jnp.sum(B_ext * eval_data["n_rho"], axis=-1)
        f = B_ext * jnp.sqrt(eval_data["|e_theta x e_zeta|"])
        return f


class ToroidalFlux(_Objective):
    """Target the toroidal flux in an equilibrium from a magnetic field.

    This objective is needed when performing stage-two coil optimization on
    a vacuum equilibrium, to avoid the trivial solution of minimizing Bn
    by making the coil currents zero. Instead, this objective ensures
    the coils create the necessary toroidal flux for the equilibrium field.

    Will try to use the vector potential method to calculate the toroidal flux
    (Φ = ∮ 𝐀 ⋅ 𝐝𝐥 over the perimeter of a constant zeta plane)
    instead of the brute force method using the magnetic field
    (Φ = ∯ 𝐁 ⋅ 𝐝𝐒 over a constant zeta XS). The vector potential method
    is much more efficient, however not every ``MagneticField`` object
    has a vector potential available to compute, so in those cases
    the magnetic field method is used.

    Parameters
    ----------
    eq : Equilibrium or FourierRZToroidalSurface
        Equilibrium (or QFM surface) for which the toroidal flux will be calculated.
    field : MagneticField
        MagneticField object, the parameters of this will be optimized
        to minimize the objective.
    field_grid : Grid, optional
        Grid containing the nodes to evaluate field source at on
        the winding surface. (used if e.g. field is a CoilSet or
        FourierCurrentPotentialField). Defaults to the default for the
        given field, see the docstring of the field object for the specific default.
    eval_grid : Grid, optional
        Collocation grid containing the nodes to evaluate the normal magnetic field at
        plasma geometry at. Defaults to a LinearGrid(L=eq.L_grid, M=eq.M_grid,
        zeta=jnp.array(0.0), NFP=eq.NFP).
    field_fixed : bool
        Whether to fix the field's DOFs during the optimization.
    eq_fixed : bool
        Whether to fix the equilibrium (or QFM surface) DOFs
        during the optimization.
    bs_chunk_size : int or None
        Size to split Biot-Savart computation into chunks of evaluation points.
        If no chunking should be done or the chunk size is the full input
        then supply ``None``.

    """

    __doc__ = __doc__.rstrip() + collect_docs(
        target_default=(
            "``target=eq.Psi`` if an Equilibrium is passed,"
            + " or ``target=1.0`` if a surface."
        ),
        bounds_default=(
            "``target=eq.Psi`` if an Equilibrium is passed,"
            + " or ``target=1.0`` if a surface."
        ),
        loss_detail=" Note: has no effect for this objective.",
    )

    _static_attrs = _Objective._static_attrs + [
        "_eq_fixed",
        "_field_fixed",
        "_use_vector_potential",
    ]

    _coordinates = "rtz"
    _units = "(Wb)"
    _print_value_fmt = "Toroidal Flux: "

    def __init__(
        self,
        eq,
        field,
        target=None,
        bounds=None,
        weight=1,
        normalize=True,
        normalize_target=True,
        loss_function=None,
        deriv_mode="auto",
        field_grid=None,
        eval_grid=None,
        name="toroidal-flux",
        field_fixed=False,
        eq_fixed=False,
        jac_chunk_size=None,
        *,
        bs_chunk_size=None,
        **kwargs,
    ):
        if target is None and bounds is None:
            target = 1.0 if not hasattr(eq, "Psi") else eq.Psi
        self._field = field
        self._field_grid = field_grid
        self._eval_grid = eval_grid
        self._eq = eq
        self._field_fixed = field_fixed
        self._eq_fixed = eq_fixed
        self._bs_chunk_size = bs_chunk_size
        errorif(
            eq_fixed and field_fixed,
            ValueError,
            "Cannot have both `field_fixed=True` and `eq_fixed=True`",
        )
        things = []
        if not eq_fixed:
            things += [eq]
        if not field_fixed:
            things += [field]
        super().__init__(
            things=things,
            target=target,
            bounds=bounds,
            weight=weight,
            normalize=normalize,
            normalize_target=normalize_target,
            loss_function=loss_function,
            deriv_mode=deriv_mode,
            name=name,
            jac_chunk_size=jac_chunk_size,
        )

    def build(self, use_jit=True, verbose=1):
        """Build constant arrays.

        Parameters
        ----------
        use_jit : bool, optional
            Whether to just-in-time compile the objective and derivatives.
        verbose : int, optional
            Level of output.

        """
        from desc.geometry import FourierRZToroidalSurface

        eq = self._eq
        self._use_vector_potential = True
        try:
            self._field.compute_magnetic_vector_potential(
                [0, 0, 0], chunk_size=self._bs_chunk_size
            )
        except (NotImplementedError, ValueError) as e:
            self._use_vector_potential = False
            errorif(
                isinstance(eq, FourierRZToroidalSurface)
                and not self._use_vector_potential,
                ValueError,
                "Targeting a QFM surface requires the vector potential to be "
                "calculated from the field, however the field cannot calculate "
                f"the vector potential, encountered error {e}",
            )
        if self._eval_grid is None:
            eval_grid = LinearGrid(
                L=eq.L_grid if not self._use_vector_potential else 0,
                M=eq.M_grid if hasattr(eq, "M_grid") else 3 * eq.M,
                zeta=jnp.array(0.0),
                NFP=eq.NFP,
            )
            self._eval_grid = eval_grid
        eval_grid = self._eval_grid

        errorif(
            not np.allclose(eval_grid.nodes[:, 2], eval_grid.nodes[0, 2]),
            ValueError,
            "Evaluation grid should be at constant zeta",
        )
        if self._normalize:
            self._normalization = 1.0 if not hasattr(eq, "Psi") else eq.Psi
        if not isinstance(eq, FourierRZToroidalSurface):
            # ensure vacuum eq, as is unneeded for finite beta
            pres = np.max(np.abs(eq.compute("p")["p"]))
            curr = np.max(np.abs(eq.compute("current")["current"]))
            warnif(
                pres > 1e-8,
                UserWarning,
                f"Pressure appears to be non-zero (max {pres} Pa), "
                + "this objective is unneeded at finite beta.",
            )
            warnif(
                curr > 1e-8,
                UserWarning,
                f"Current appears to be non-zero (max {curr} A), "
                + "this objective is unneeded at finite beta.",
            )

        # eval_grid.num_nodes for quad flux cost
        self._dim_f = 1
        timer = Timer()
        if verbose > 0:
            print("Precomputing transforms")
        timer.start("Precomputing transforms")
        data_keys = ["R", "phi", "Z"]
        if self._use_vector_potential:
            data_keys += ["e_theta"]
        else:
            data_keys += ["|e_rho x e_theta|", "n_zeta"]
        self._data_keys = data_keys
        eval_profiles = get_profiles(self._data_keys, obj=eq, grid=eval_grid)
        eval_transforms = get_transforms(self._data_keys, obj=eq, grid=eval_grid)
        data = compute_fun(
            eq,
            self._data_keys,
            params=eq.params_dict,
            transforms=eval_transforms,
            profiles=eval_profiles,
        )

        plasma_coords = jnp.array([data["R"], data["phi"], data["Z"]]).T

        self._constants = {
            "plasma_coords": plasma_coords,
            "equil_data": data,
            "quad_weights": 1.0,
            "field": self._field,
            "field_grid": self._field_grid,
            "eval_transforms": eval_transforms,
            "eval_profiles": eval_profiles,
            "eval_grid": eval_grid,
        }

        timer.stop("Precomputing transforms")
        if verbose > 1:
            timer.disp("Precomputing transforms")

        super().build(use_jit=use_jit, verbose=verbose)

    def compute(self, params_1, params_2=None, constants=None):
        """Compute toroidal flux.

        Parameters
        ----------
        params_1 : dict
            Dictionary of the external field's degrees of freedom, or the surface's
            degrees of freedom if qfm_surface=True.
        params_2 : dict
            Dictionary of the external field's degrees of freedom, if qfm_surface=True.
        constants : dict
            Dictionary of constant data, eg transforms, profiles etc. Defaults to
            self.constants. (Deprecated)

        Returns
        -------
        f : float
            Toroidal flux from coils and external field

        """
        constants = self._get_deprecated_constants(constants)
        field_params = params_2 if not self._eq_fixed else params_1
        field_params = (
            constants["field"].params_dict if self._field_fixed else field_params
        )
        surf_params = params_1 if not self._eq_fixed else None

        if not self._eq_fixed:
            data = compute_fun(
                self._eq,
                self._data_keys,
                surf_params,
                constants["eval_transforms"],
                constants["eval_profiles"],
            )
            plasma_coords = jnp.array([data["R"], data["phi"], data["Z"]]).T
        else:
            data = constants["equil_data"]
            plasma_coords = constants["plasma_coords"]

        grid = constants["eval_grid"]

        if self._use_vector_potential:
            A = constants["field"].compute_magnetic_vector_potential(
                plasma_coords,
                basis="rpz",
                source_grid=constants["field_grid"],
                params=field_params,
                chunk_size=self._bs_chunk_size,
            )

            A_dot_e_theta = jnp.sum(A * data["e_theta"], axis=1)
            Psi = jnp.sum(grid.spacing[:, 1] * A_dot_e_theta)
        else:
            B = constants["field"].compute_magnetic_field(
                plasma_coords,
                basis="rpz",
                source_grid=constants["field_grid"],
                params=field_params,
                chunk_size=self._bs_chunk_size,
            )

            B_dot_n_zeta = jnp.sum(B * data["n_zeta"], axis=1)
            Psi = jnp.sum(
                grid.spacing[:, 0]
                * grid.spacing[:, 1]
                * data["|e_rho x e_theta|"]
                * B_dot_n_zeta
            )

        return Psi


class LinkingCurrentConsistency(_Objective):
    """Target the self-consistent poloidal linking current between the plasma and coils.

    A self-consistent coil + plasma configuration must have the sum of the signed
    currents in the coils that poloidally link the plasma equal to the total poloidal
    current required to be linked by the plasma according to the loop integral of its
    toroidal magnetic field, given by `G(rho=1)`. This objective computes the difference
    between these two quantities, such that a value of zero means the coils create the
    correct net poloidal current.

    Assumes the coil topology does not change (ie the linking number with the plasma
    is fixed).

    Parameters
    ----------
    eq : Equilibrium
        Equilibrium that will be optimized to satisfy the Objective.
    coil : CoilSet
        Coil(s) that are to be optimized.
    grid : Grid, optional
        Collocation grid containing the nodes to evaluate plasma current at.
        Defaults to ``LinearGrid(M=eq.M_grid, N=eq.N_grid, NFP=eq.NFP, sym=eq.sym)``.
    eq_fixed : bool
        Whether the equilibrium is assumed fixed (should be true for stage 2, false
        for single stage).
    """

    __doc__ = __doc__.rstrip() + collect_docs(
        target_default="``target=0``.",
        bounds_default="``target=0``.",
    )

    _static_attrs = _Objective._static_attrs + ["_eq_fixed"]

    _scalar = True
    _units = "(A)"
    _print_value_fmt = "Linking current error: "

    def __init__(
        self,
        eq,
        coil,
        *,
        grid=None,
        eq_fixed=False,
        target=None,
        bounds=None,
        weight=1,
        normalize=True,
        normalize_target=True,
        loss_function=None,
        deriv_mode="auto",
        jac_chunk_size=None,
        name="linking current",
    ):
        if target is None and bounds is None:
            target = 0
        self._grid = grid
        self._eq_fixed = eq_fixed
        self._linear = eq_fixed
        self._eq = eq
        self._coil = coil

        super().__init__(
            things=[coil] if eq_fixed else [coil, eq],
            target=target,
            bounds=bounds,
            weight=weight,
            normalize=normalize,
            normalize_target=normalize_target,
            loss_function=loss_function,
            deriv_mode=deriv_mode,
            jac_chunk_size=jac_chunk_size,
            name=name,
        )

    def build(self, use_jit=True, verbose=1):
        """Build constant arrays.

        Parameters
        ----------
        use_jit : bool, optional
            Whether to just-in-time compile the objective and derivatives.
        verbose : int, optional
            Level of output.

        """
        eq = self._eq
        coil = self._coil
        grid = self._grid or LinearGrid(
            M=eq.M_grid, N=eq.N_grid, NFP=eq.NFP, sym=eq.sym
        )
        warnif(
            not np.allclose(grid.nodes[:, 0], 1),
            UserWarning,
            "grid includes interior points, should be rho=1.",
        )

        self._dim_f = 1
        self._data_keys = ["G"]

        all_params = tree_map(lambda dim: np.arange(dim), coil.dimensions)
        current_params = tree_map(lambda idx: {"current": idx}, True)
        # indices of coil currents
        self._indices = tree_leaves(broadcast_tree(current_params, all_params))
        self._num_coils = coil.num_coils

        profiles = get_profiles(self._data_keys, obj=eq, grid=grid)
        transforms = get_transforms(self._data_keys, obj=eq, grid=grid)

        # compute linking number of coils with plasma. To do this we add a fake "coil"
        # along the magnetic axis and compute the linking number of that coilset
        from desc.coils import FourierRZCoil, MixedCoilSet

        axis_coil = FourierRZCoil(
            1.0,
            eq.axis.R_n,
            eq.axis.Z_n,
            eq.axis.R_basis.modes[:, 2],
            eq.axis.Z_basis.modes[:, 2],
            eq.axis.NFP,
        )
        dummy_coilset = MixedCoilSet(axis_coil, coil, check_intersection=False)
        # linking number for coils with axis
        link = np.round(dummy_coilset._compute_linking_number())[0, 1:]

        self._constants = {
            "quad_weights": 1.0,
            "link": link,
        }

        if self._eq_fixed:
            data = compute_fun(
                "desc.equilibrium.equilibrium.Equilibrium",
                self._data_keys,
                params=eq.params_dict,
                transforms=transforms,
                profiles=profiles,
            )
            eq_linking_current = 2 * jnp.pi * data["G"][0] / mu_0
            self._constants["eq_linking_current"] = eq_linking_current
        else:
            self._constants["profiles"] = profiles
            self._constants["transforms"] = transforms

        if self._normalize:
            params = tree_leaves(
                coil.params_dict, is_leaf=lambda x: isinstance(x, dict)
            )
            self._normalization = np.sum([np.abs(param["current"]) for param in params])

        super().build(use_jit=use_jit, verbose=verbose)

    def compute(self, coil_params, eq_params=None, constants=None):
        """Compute linking current error.

        Parameters
        ----------
        coil_params : dict
            Dictionary of coilset degrees of freedom, eg ``CoilSet.params_dict``
        eq_params : dict
            Dictionary of equilibrium degrees of freedom, eg ``Equilibrium.params_dict``
            Only required if eq_fixed=False.
        constants : dict
            Dictionary of constant data, eg transforms, profiles etc.
            Defaults to self._constants. (Deprecated)

        Returns
        -------
        f : array of floats
            Linking current error.

        """
        constants = self._get_deprecated_constants(constants)
        if self._eq_fixed:
            eq_linking_current = constants["eq_linking_current"]
        else:
            data = compute_fun(
                "desc.equilibrium.equilibrium.Equilibrium",
                self._data_keys,
                params=eq_params,
                transforms=constants["transforms"],
                profiles=constants["profiles"],
            )
            eq_linking_current = 2 * jnp.pi * data["G"][0] / mu_0

        coil_currents = jnp.concatenate(
            [
                jnp.atleast_1d(param[idx])
                for param, idx in zip(tree_leaves(coil_params), self._indices)
            ]
        )
        coil_currents = self.things[0]._all_currents(coil_currents)
        coil_linking_current = jnp.sum(constants["link"] * coil_currents)
        return eq_linking_current - coil_linking_current


class CoilSetLinkingNumber(_Objective):
    """Prevents coils from becoming interlinked.

    The linking number of 2 curves is (approximately) 0 if they are not linked, and
    (approximately) +/-1 if they are (with the sign indicating the helicity of the
    linking).

    This objective returns a single value for each coil in the coilset, with that number
    being the sum of the absolute value of the linking numbers of that coil with every
    other coil in the coilset, approximating the number of other coils that are linked

    Parameters
    ----------
    coil : CoilSet
        Coil(s) that are to be optimized.
    grid : Grid, list, optional
        Collocation grid used to discretize each coil. Defaults to
        ``LinearGrid(N=50)``

    """

    __doc__ = __doc__.rstrip() + collect_docs(
        target_default="``target=0``.",
        bounds_default="``target=0``.",
        coil=True,
    )

    _scalar = False
    _units = "(dimensionless)"
    _print_value_fmt = "Coil linking number: "

    def __init__(
        self,
        coil,
        grid=None,
        target=None,
        bounds=None,
        weight=1,
        normalize=True,
        normalize_target=True,
        loss_function=None,
        deriv_mode="auto",
        jac_chunk_size=None,
        name="coil-coil linking number",
    ):
        from desc.coils import CoilSet

        if target is None and bounds is None:
            target = 0
        self._grid = grid
        errorif(
            not isinstance(coil, CoilSet),
            ValueError,
            "coil must be of type CoilSet, not an individual Coil",
        )
        super().__init__(
            things=coil,
            target=target,
            bounds=bounds,
            weight=weight,
            normalize=normalize,
            normalize_target=normalize_target,
            loss_function=loss_function,
            deriv_mode=deriv_mode,
            jac_chunk_size=jac_chunk_size,
            name=name,
        )

    def build(self, use_jit=True, verbose=1):
        """Build constant arrays.

        Parameters
        ----------
        use_jit : bool, optional
            Whether to just-in-time compile the objective and derivatives.
        verbose : int, optional
            Level of output.

        """
        coilset = self.things[0]
        grid = self._grid or LinearGrid(N=50)

        self._dim_f = coilset.num_coils
        self._constants = {"coilset": coilset, "grid": grid, "quad_weights": 1.0}

        super().build(use_jit=use_jit, verbose=verbose)

    def compute(self, params, constants=None):
        """Compute linking numbers between coils.

        Parameters
        ----------
        params : dict
            Dictionary of coilset degrees of freedom, eg CoilSet.params_dict
        constants : dict
            Dictionary of constant data, eg transforms, profiles etc.
            Defaults to self._constants. (Deprecated)

        Returns
        -------
        f : array of floats
            For each coil, the sum of the absolute value of the linking numbers between
            that coil and every other coil in the coilset, which approximates the
            number of coils linked with that coil.

        """
        constants = self._get_deprecated_constants(constants)
        link = constants["coilset"]._compute_linking_number(
            params=params, grid=constants["grid"]
        )

        # the diagonal entries of "link" should be excluded
        mask = ~jnp.eye(self._dim_f, dtype=bool)
        return jnp.abs(link).sum(axis=0, where=mask)


class SurfaceCurrentRegularization(_Objective):
    """Target the surface current magnitude.

    If ``regularization="K"``:

    compute::

        w * ||K|| * sqrt(||e_theta x e_zeta||)

    where K is the winding surface current density, w is the
    regularization parameter (the weight on this objective),
    and ||e_theta x e_zeta|| is the magnitude of the surface normal i.e. the
    surface jacobian ||e_theta x e_zeta||

    This is intended to be used with a surface current::

        K = n x ∇ Φ

    i.e. a CurrentPotentialField

    If ``regularization="Phi"``:

    compute::

        w * |Φ| * sqrt(||e_theta x e_zeta||)

    If ``regularization="sqrt(Phi)"``:

    compute::

        w * sqrt(|Φ|) * sqrt(||e_theta x e_zeta||)

    Intended to be used with a QuadraticFlux objective, to form
    a problem similar to the REGCOIL algorithm described in [1]_ (if used with a
    ``FourierCurrentPotentialField``, is equivalent to the ``simple``
    regularization of the ``solve_regularized_surface_current`` method).

    References
    ----------
    .. [1] Landreman, Matt. "An improved current potential method for fast computation
      of stellarator coil shapes." Nuclear Fusion (2017).

    Parameters
    ----------
    surface_current_field : CurrentPotentialField
        Surface current which is producing the magnetic field, the parameters
        of this will be optimized to minimize the objective.
    regularization : str, optional
        Regularization method. One of {'K', 'Phi', 'sqrt(Phi)'}. Default = 'K'.
    source_grid : Grid, optional
        Collocation grid containing the nodes to evaluate current source at on
        the winding surface. If used in conjunction with the QuadraticFlux objective,
        with its ``field_grid`` matching this ``source_grid``, this replicates the
        REGCOIL algorithm described in [1]_ .

    """

    weight_str = (
        "weight : {float, ndarray}, optional"
        "\n\tWeighting to apply to the Objective, relative to other Objectives."
        "\n\tMust be broadcastable to to ``Objective.dim_f``"
        "\n\tWhen used with QuadraticFlux objective, this acts as the regularization"
        "\n\tparameter (with w^2 = lambda), with 0 corresponding to no regularization."
        "\n\tThe larger this parameter is, the less complex the surface current will "
        "be,\n\tbut the worse the normal field."
    )
    __doc__ = __doc__.rstrip() + collect_docs(
        target_default="``target=0``.",
        bounds_default="``target=0``.",
        overwrite={"weight": weight_str},
    )
    _static_attrs = _Objective._static_attrs + ["_regularization"]
    _coordinates = "tz"
    _print_value_fmt = "Surface Current Regularization: "

    def __init__(
        self,
        surface_current_field,
        target=None,
        bounds=None,
        weight=1,
        normalize=True,
        normalize_target=True,
        loss_function=None,
        deriv_mode="auto",
        jac_chunk_size=None,
        regularization="K",
        source_grid=None,
        name="surface-current-regularization",
    ):
        from desc.magnetic_fields import (
            CurrentPotentialField,
            FourierCurrentPotentialField,
        )

        errorif(
            regularization not in ["K", "Phi", "sqrt(Phi)"],
            ValueError,
            "regularization must be one of ['K', 'Phi', 'sqrt(Phi)'], "
            + f"got {regularization}.",
        )
        if target is None and bounds is None:
            target = 0
        assert isinstance(
            surface_current_field, (CurrentPotentialField, FourierCurrentPotentialField)
        ), (
            "surface_current_field must be a CurrentPotentialField or "
            + f"FourierCurrentPotentialField, instead got {type(surface_current_field)}"
        )
        self._regularization = regularization
        self._surface_current_field = surface_current_field
        self._source_grid = source_grid
        self._units = (
            "(A)"
            if self._regularization == "K"
            else "(A*m)" if self._regularization == "Phi" else "(sqrt(A)*m)"
        )

        super().__init__(
            things=[surface_current_field],
            target=target,
            bounds=bounds,
            weight=weight,
            normalize=normalize,
            normalize_target=normalize_target,
            loss_function=loss_function,
            deriv_mode=deriv_mode,
            jac_chunk_size=jac_chunk_size,
            name=name,
        )

    def build(self, use_jit=True, verbose=1):
        """Build constant arrays.

        Parameters
        ----------
        use_jit : bool, optional
            Whether to just-in-time compile the objective and derivatives.
        verbose : int, optional
            Level of output.

        """
        from desc.magnetic_fields import FourierCurrentPotentialField

        surface_current_field = self.things[0]
        if isinstance(surface_current_field, FourierCurrentPotentialField):
            M_Phi = surface_current_field._M_Phi
            N_Phi = surface_current_field._N_Phi
        else:
            M_Phi = surface_current_field.M
            N_Phi = surface_current_field.N

        if self._source_grid is None:
            source_grid = LinearGrid(
                M=3 * M_Phi + 1,
                N=3 * N_Phi + 1,
                NFP=surface_current_field.NFP,
            )
        else:
            source_grid = self._source_grid

        if not np.allclose(source_grid.nodes[:, 0], 1):
            warnings.warn("Source grid includes off-surface pts, should be rho=1")

        # source_grid.num_nodes for the regularization cost
        self._dim_f = source_grid.num_nodes
        self._data_keys = ["Phi", "K", "|e_theta x e_zeta|"]

        timer = Timer()
        if verbose > 0:
            print("Precomputing transforms")
        timer.start("Precomputing transforms")

        surface_transforms = get_transforms(
            self._data_keys,
            obj=surface_current_field,
            grid=source_grid,
            has_axis=source_grid.axis.size,
        )
        if self._normalize:
            Phi = np.mean(
                np.abs(surface_current_field.compute("Phi", grid=source_grid)["Phi"])
            )
            current_norm = np.max([Phi, 1])
            if isinstance(surface_current_field, FourierCurrentPotentialField):
                IG = abs(surface_current_field.I) + abs(surface_current_field.G)
                current_norm = np.max([current_norm, IG])
            scales = compute_scaling_factors(surface_current_field)
            if self._regularization == "K":  # units = A
                self._normalization = current_norm
            elif self._regularization == "Phi":  # units = A*m
                self._normalization = current_norm * scales["a"]
            elif self._regularization == "sqrt(Phi)":  # units = sqrt(A)*m
                self._normalization = np.sqrt(current_norm) * scales["a"]

        self._constants = {
            "surface_transforms": surface_transforms,
            "quad_weights": source_grid.weights * jnp.sqrt(source_grid.num_nodes),
        }

        timer.stop("Precomputing transforms")
        if verbose > 1:
            timer.disp("Precomputing transforms")

        super().build(use_jit=use_jit, verbose=verbose)

    def compute(self, surface_params=None, constants=None):
        """Compute surface current regularization.

        Parameters
        ----------
        surface_params : dict
            Dictionary of surface degrees of freedom,
            eg FourierCurrentPotential.params_dict
        constants : dict
            Dictionary of constant data, eg transforms, profiles etc. Defaults to
            self.constants. (Deprecated)

        Returns
        -------
        f : ndarray
            The surface current density magnitude on the source surface.

        """
        constants = self._get_deprecated_constants(constants)

        surface_data = compute_fun(
            self._surface_current_field,
            self._data_keys,
            params=surface_params,
            transforms=constants["surface_transforms"],
            profiles={},
        )

        if self._regularization == "K":
            K = safenorm(surface_data["K"], axis=-1)
        elif self._regularization == "Phi":
            K = jnp.abs(surface_data["Phi"])
        elif self._regularization == "sqrt(Phi)":
            K = jnp.sqrt(jnp.abs(surface_data["Phi"]))
        return K * jnp.sqrt(surface_data["|e_theta x e_zeta|"])
