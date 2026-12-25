"""Objectives for solving free boundary equilibria."""

import numpy as np
from scipy.constants import mu_0

from desc.backend import custom_jvp, jax, jnp, use_jax, vmap
from desc.compute import get_profiles, get_transforms
from desc.compute.utils import _compute as compute_fun
from desc.grid import LinearGrid
from desc.integrals import DFTInterpolator, FFTInterpolator, virtual_casing_biot_savart
from desc.nestor import Nestor
from desc.objectives.objective_funs import _Objective, collect_docs
from desc.utils import (
    PRINT_WIDTH,
    Timer,
    arrays_and_rebuild,
    errorif,
    parse_argname_change,
    setdefault,
    warnif,
)

from ..integrals.singularities import (
    _can_linearize,
    _can_store_operator,
    _kernel_biot_savart,
    best_params,
    best_ratio,
)
from .linear_objectives import BoundaryRSelfConsistency, BoundaryZSelfConsistency
from .normalization import compute_scaling_factors


def _fixed_field_at_points(field, x, source_grid=None, chunk_size=None):
    """Field of a fixed source at the points ``x``, with a cheap derivative wrt ``x``.

    The field at a point depends only on the coordinates of that point, so its
    derivative is a 3x3 matrix per point: dB = (∂B/∂x) dx. JAX can't see that
    structure through the sum over sources, and pushes every tangent (one per
    optimization variable) through every source point. Here ∂B/∂x is instead found
    for all the points at once from three tangents and then applied to ``dx``, so
    the cost is that of a few field evaluations, however many tangents there are.

    Only valid when the field itself is not being differentiated (``field_fixed``).

    Parameters
    ----------
    field : MagneticField
        Source of the field. Its parameters are held constant.
    x : ndarray, shape(n,3)
        Evaluation points in [R,phi,Z] coordinates.
    source_grid : Grid, int or None or array-like, optional
        Grid used to discretize ``field``.
    chunk_size : int or None
        Size to split computation into chunks of evaluation points.

    Returns
    -------
    B : ndarray, shape(n,3)
        Magnetic field at ``x`` in [R,phi,Z] components.

    """
    if not use_jax:
        return field.compute_magnetic_field(
            x, source_grid=source_grid, basis="rpz", chunk_size=chunk_size
        )

    # field and source_grid can hold traced arrays (they are part of the objective that
    # gets passed to jitted functions), which custom_jvp does not allow closing over.
    # So their arrays are passed as arguments, with tangents that are not used.
    arrays, rebuild = arrays_and_rebuild((field, source_grid))

    def fun(x, arrays):
        field, source_grid = rebuild(arrays)
        return field.compute_magnetic_field(
            x, source_grid=source_grid, basis="rpz", chunk_size=chunk_size
        )

    @custom_jvp
    def B_fixed(x, arrays):
        return fun(x, arrays)

    @B_fixed.defjvp
    def _B_fixed_jvp(primals, tangents):
        x, arrays = primals
        dx = tangents[0]
        # tangent k moves every point along coordinate k, giving ∂B/∂x_k at all points
        units = jnp.broadcast_to(jnp.eye(3)[:, None, :], (3, *x.shape))
        B, dBdx = vmap(
            lambda t: jax.jvp(lambda x: fun(x, arrays), (x,), (t,)), out_axes=(None, 0)
        )(units)
        return B, jnp.einsum("kna,nk->na", dBdx, dx)

    return B_fixed(x, arrays)


class VacuumBoundaryError(_Objective):
    """Target for free boundary conditions on LCFS for vacuum equilibrium.

    Computes the residuals of the following:

    𝐁ₒᵤₜ ⋅ 𝐧 = 0
    𝐁ₒᵤₜ² - 𝐁ᵢₙ² = 0

    Where 𝐁ᵢₙ is the total field inside the LCFS (from fixed boundary calculation)
    𝐁ₒᵤₜ is the total field outside the LCFS (from coils), and 𝐧 is the outward surface
    normal. All residuals are weighted by the local area element ||𝐞_θ × 𝐞_ζ|| Δθ Δζ

    (Technically for vacuum equilibria the second condition is redundant with the first,
    but including it makes things more robust).

    Parameters
    ----------
    eq : Equilibrium
        Equilibrium that will be optimized to satisfy the Objective.
    field : MagneticField
        External field produced by coils or other sources outside the plasma.
    eval_grid : Grid, optional
        Collocation grid containing the nodes to evaluate error at. Should be at rho=1.
        Defaults to ``LinearGrid(M=eq.M_grid, N=eq.N_grid)``
    field_grid : Grid, optional
        Grid used to discretize field. Defaults to the default grid for given field.
    field_fixed : bool
        Whether to assume the field is fixed. For free boundary solve, should
        be fixed. For single stage optimization, should be False (default).
    bs_chunk_size : int or None
        Size to split Biot-Savart computation into chunks of evaluation points.
        If no chunking should be done or the chunk size is the full input
        then supply ``None``.

    """

    __doc__ = __doc__.rstrip() + collect_docs(
        target_default="``target=0``.", bounds_default="``target=0``."
    )

    _static_attrs = _Objective._static_attrs + [
        "_bs_chunk_size",
        "_eq_data_keys",
        "_field_fixed",
    ]

    _scalar = False
    _linear = False
    _print_value_fmt = "Boundary Error: "
    _units = "(T*m^2, T^2*m^2)"
    _coordinates = "rtz"

    @property
    def _jvp_linearize(self):
        # with a fixed field the jacobian of the field wrt position is the expensive
        # part of the derivative, and is the same for every tangent
        return self._field_fixed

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
        eval_grid=None,
        field_grid=None,
        field_fixed=False,
        name="Vacuum boundary error",
        jac_chunk_size=None,
        *,
        bs_chunk_size=None,
        **kwargs,
    ):
        eval_grid = parse_argname_change(eval_grid, kwargs, "grid", "eval_grid")
        if target is None and bounds is None:
            target = 0
        self._eval_grid = eval_grid
        self._eq = eq
        self._field = [field] if not isinstance(field, list) else field
        self._field_grid = field_grid
        self._field_fixed = field_fixed
        self._bs_chunk_size = bs_chunk_size
        things = [eq]
        if not field_fixed:
            things.append(self._field)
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
        from desc.magnetic_fields import SumMagneticField

        eq = self.things[0]
        if self._eval_grid is None:
            grid = LinearGrid(
                rho=np.array([1.0]), M=eq.M_grid, N=eq.N_grid, NFP=eq.NFP, sym=False
            )
        else:
            grid = self._eval_grid

        data = eq.compute(["p", "current"])
        pres = np.max(np.abs(data["p"]))
        curr = np.max(np.abs(data["current"]))
        errorif(
            not np.all(grid.nodes[:, 0] == 1.0),
            ValueError,
            "grid contains nodes not on rho=1",
        )
        warnif(
            pres > 1e-8,
            UserWarning,
            f"Pressure is non-zero (max {pres} Pa), "
            + "VacuumBoundaryError will be incorrect.",
        )
        warnif(
            curr > 1e-8,
            UserWarning,
            f"Current is non-zero (max {curr} A), "
            + "VacuumBoundaryError will be incorrect.",
        )

        self._eq_data_keys = [
            "B",
            "R",
            "phi",
            "Z",
            "n_rho",
            "|e_theta x e_zeta|",
        ]

        timer = Timer()
        if verbose > 0:
            print("Precomputing transforms")
        timer.start("Precomputing transforms")

        profiles = get_profiles(self._eq_data_keys, obj=eq, grid=grid)
        transforms = get_transforms(self._eq_data_keys, obj=eq, grid=grid)

        self._constants = {
            "transforms": transforms,
            "profiles": profiles,
            "field": SumMagneticField(self._field),
            "quad_weights": np.sqrt(np.tile(transforms["grid"].weights, 2)),
        }

        timer.stop("Precomputing transforms")
        if verbose > 1:
            timer.disp("Precomputing transforms")

        self._dim_f = 2 * grid.num_nodes

        if self._normalize:
            scales = compute_scaling_factors(eq)
            Bn_norm = np.ones(grid.num_nodes) * scales["B"] * scales["R0"] * scales["a"]
            B2_norm = (
                np.ones(grid.num_nodes) * scales["B"] ** 2 * scales["R0"] * scales["a"]
            )
            self._normalization = np.concatenate([Bn_norm, B2_norm])

        super().build(use_jit=use_jit, verbose=verbose)

    def compute(self, eq_params, *field_params, constants=None):
        """Compute boundary force error.

        Parameters
        ----------
        eq_params : dict
            Dictionary of equilibrium degrees of freedom, eg Equilibrium.params_dict
        field_params : dict
            Dictionary of field parameters, if field is not fixed.
        constants : dict
            Dictionary of constant data, eg transforms, profiles etc. Defaults to
            self.constants. (Deprecated)

        Returns
        -------
        f : ndarray
            Boundary error. First half is √g𝐁⋅𝐧 in T*m^2, second half is
            √g[[B²]] in T^2*m^2.

        """
        if field_params == ():  # common case for field_fixed=True
            field_params = None
        constants = self._get_deprecated_constants(constants)
        data = compute_fun(
            "desc.equilibrium.equilibrium.Equilibrium",
            self._eq_data_keys,
            params=eq_params,
            transforms=constants["transforms"],
            profiles=constants["profiles"],
        )
        x = jnp.array([data["R"], data["phi"], data["Z"]]).T
        # can always pass in field params. If they're None, it just uses the
        # defaults for the given field.
        if self._field_fixed:
            Bext = _fixed_field_at_points(
                constants["field"], x, self._field_grid, self._bs_chunk_size
            )
        else:
            Bext = constants["field"].compute_magnetic_field(
                x,
                source_grid=self._field_grid,
                basis="rpz",
                params=field_params,
                chunk_size=self._bs_chunk_size,
            )
        Bex_total = Bext
        Bin_total = data["B"]
        Bn = jnp.sum(Bex_total * data["n_rho"], axis=-1)

        bsq_out = jnp.sum(Bex_total * Bex_total, axis=-1)
        bsq_in = jnp.sum(Bin_total * Bin_total, axis=-1)

        g = data["|e_theta x e_zeta|"]
        Bn_err = Bn * g
        Bsq_err = (bsq_in - bsq_out) * g
        return jnp.concatenate([Bn_err, Bsq_err])

    def print_value(self, args, args0=None, fse=None, f0se=None, **kwargs):
        """Print the value of the objective and return a dict of values."""
        out = {}
        f, _, f0, _, has_f0 = self._get_values_to_print(
            args, args0, fse, f0se, **kwargs
        )
        # try to do weighted mean if possible
        constants = self._get_deprecated_constants(kwargs.get("constants", None))
        if constants is None:
            w = jnp.ones_like(f)
        else:
            w = constants["quad_weights"]

        abserr = jnp.all(self.target == 0)
        pre_width = len("Maximum absolute ") if abserr else len("Maximum ")

        # this objective is really 2 residuals concatenated so its helpful to
        # print them individually.
        def _print(fmt, fmax, fmin, fmean, f0max, f0min, f0mean, norm, units):

            print(
                "Maximum "
                + ("absolute " if abserr else "")
                + fmt.format(f0max, fmax)
                + units
            )
            print(
                "Minimum "
                + ("absolute " if abserr else "")
                + fmt.format(f0min, fmin)
                + units
            )
            print(
                "Average "
                + ("absolute " if abserr else "")
                + fmt.format(f0mean, fmean)
                + units
            )

            if self._normalize and units != "(dimensionless)":
                print(
                    "Maximum "
                    + ("absolute " if abserr else "")
                    + fmt.format(f0max / norm, fmax / norm)
                    + "(normalized)"
                )
                print(
                    "Minimum "
                    + ("absolute " if abserr else "")
                    + fmt.format(f0min / norm, fmin / norm)
                    + "(normalized)"
                )
                print(
                    "Average "
                    + ("absolute " if abserr else "")
                    + fmt.format(f0mean / norm, fmean / norm)
                    + "(normalized)"
                )

        formats = [
            "Boundary normal field error: ",
            "Boundary magnetic pressure error: ",
        ]
        units = ["(T*m^2)", "(T^2*m^2)"]
        nn = f.size // 2
        norms = [self.normalization[0], self.normalization[nn]]
        for i, (fmti, norm, units) in enumerate(zip(formats, norms, units)):
            fi = f[i * nn : (i + 1) * nn]
            f0i = f0[i * nn : (i + 1) * nn]
            # target == 0 probably indicates f is some sort of error metric,
            # mean abs makes more sense than mean
            fi = jnp.abs(fi) if abserr else fi
            f0i = jnp.abs(f0i) if abserr else f0i
            wi = w[i * nn : (i + 1) * nn]
            fmax = jnp.max(fi)
            fmin = jnp.min(fi)
            fmean = jnp.mean(fi * wi) / jnp.mean(wi)

            f0max = jnp.max(f0i)
            f0min = jnp.min(f0i)
            f0mean = jnp.mean(f0i * wi) / jnp.mean(wi)
            out[fmti] = {
                "f_max": fmax,
                "f_min": fmin,
                "f_mean": fmean,
                "f_max_norm": fmax / norm,
                "f_min_norm": fmin / norm,
                "f_mean_norm": fmean / norm,
            }
            if has_f0:
                out[fmti]["f0_max"] = f0max
                out[fmti]["f0_min"] = f0min
                out[fmti]["f0_mean"] = f0mean
                out[fmti]["f0_max_norm"] = f0max / norm
                out[fmti]["f0_min_norm"] = f0min / norm
                out[fmti]["f0_mean_norm"] = f0mean / norm
            fmt = (
                f"{fmti:<{PRINT_WIDTH-pre_width}}" + "{:10.3e}  -->  {:10.3e} "
                if has_f0
                else f"{fmti:<{PRINT_WIDTH-pre_width}}" + "{:10.3e} "
            )
            _print(fmt, fmax, fmin, fmean, f0max, f0min, f0mean, norm, units)
        return out


class BoundaryError(_Objective):
    """Target for free boundary conditions on LCFS for finite beta equilibrium.

    Computes the residual of the following:

    𝐁ₒᵤₜ ⋅ 𝐧 = 0
    𝐁ₒᵤₜ² - 𝐁ᵢₙ² - 2μ₀p = 0
    μ₀∇Φ − 𝐧 × [𝐁ₒᵤₜ − 𝐁ᵢₙ]

    Where 𝐁ᵢₙ is the total field inside the LCFS (from fixed boundary calculation)
    𝐁ₒᵤₜ is the total field outside the LCFS (from coils and virtual casing principle),
    𝐧 is the outward surface normal, p is the plasma pressure, and Φ is the surface
    current potential on the LCFS. All residuals are weighted by the local area
    element ||𝐞_θ × 𝐞_ζ|| Δθ Δζ

    The third equation is only included if a sheet current is supplied by making
    the ``equilibrium.surface`` object a FourierCurrentPotentialField, otherwise it
    is trivially satisfied. If it is known that the external field accurately reproduces
    the target equilibrium with low normal field error and pressure at the edge is zero,
    then the sheet current will generally be negligible and can be omitted to save
    effort.

    This objective also works for vacuum equilibria, though in that case
    VacuumBoundaryError will be much faster as it avoids the singular virtual casing
    integral.

    Parameters
    ----------
    eq : Equilibrium
        Equilibrium that will be optimized to satisfy the Objective.
    field : MagneticField
        External field produced by coils.
    s : int or tuple[int]
        Hyperparameter for the singular integration scheme.
        ``s`` is roughly equal to the size of the local singular grid with
        respect to the global grid. More precisely the local singular grid
        is an ``st`` × ``sz`` subset of the full domain (θ,ζ) ∈ [0, 2π)² of
        ``source_grid``. That is a subset of
        ``source_grid.num_theta`` × ``source_grid.num_zeta*source_grid.NFP``.
        If given an integer then ``st=s``, ``sz=s``, otherwise ``st=s[0]``, ``sz=s[1]``.
    q : int
        Order of integration on the local singular grid.
    source_grid, eval_grid : Grid, optional
        Collocation grid containing the nodes to evaluate at for source terms for Biot-
        Savart integral and where to evaluate errors. ``source_grid`` should not be
        stellarator symmetric, and both should be at rho=1.
        Defaults to ``LinearGrid(M=eq.M_grid, N=eq.N_grid)`` for both.
    field_grid : Grid, optional
        Grid used to discretize field. Defaults to default grid for given field.
    field_fixed : bool
        Whether to assume the field is fixed. For free boundary solve, should
        be fixed. For single stage optimization, should be False (default).
    eq_fixed : bool
        Whether to assume the equilibrium is fixed. Default is False.
    bs_chunk_size : int or None
        Size to split Biot-Savart computation into chunks of evaluation points.
        If no chunking should be done or the chunk size is the full input
        then supply ``None``.
    B_plasma_chunk_size : int or None
        Size to split singular integral computation into chunks.
        If no chunking should be done or the chunk size is the full input
        then supply ``None``. Default is ``bs_chunk_size``.

    """

    __doc__ = __doc__.rstrip() + collect_docs(
        target_default="``target=0``.", bounds_default="``target=0``."
    )
    __doc__ += """
    Examples
    --------
    Assigning a surface current to the equilibrium:

    .. code-block:: python

        from desc.magnetic_fields import FourierCurrentPotentialField
        # turn the regular FourierRZToroidalSurface into a current potential on the
        # last closed flux surface
        eq.surface = FourierCurrentPotentialField.from_surface(eq.surface,
                                                              M_Phi=eq.M,
                                                              N_Phi=eq.N,
                                                              )
        objective = BoundaryError(eq, field)

    """

    _static_attrs = _Objective._static_attrs + [
        "_B_plasma_chunk_size",
        "_bs_chunk_size",
        "_eq_data_keys",
        "_eq_fixed",
        "_field_fixed",
        "_linearized_integral",
        "_q",
        "_sheet_current",
        "_sheet_data_keys",
        "_use_same_grid",
    ]

    _scalar = False
    _linear = False
    _print_value_fmt = "Boundary Error: "
    _units = "(T*m^2, T^2*m^2, T*m^2)"

    _coordinates = "rtz"

    @property
    def _jvp_linearize(self):
        # with a fixed field, and the virtual casing integral linearized as a matrix,
        # the expensive parts of the derivative are the same for every tangent
        return self._field_fixed and self._linearized_integral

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
        s=None,
        q=None,
        source_grid=None,
        eval_grid=None,
        field_grid=None,
        field_fixed=False,
        eq_fixed=False,
        name="Boundary error",
        jac_chunk_size=None,
        *,
        bs_chunk_size=None,
        B_plasma_chunk_size=None,
        **kwargs,
    ):
        if target is None and bounds is None:
            target = 0
        self._eq = eq
        self._source_grid = source_grid
        self._eval_grid = eval_grid
        self._st, self._sz = s if isinstance(s, (tuple, list)) else (s, s)
        self._q = q
        self._field = [field] if not isinstance(field, list) else field
        self._field_grid = field_grid
        errorif(
            field_fixed and eq_fixed,
            ValueError,
            "At least one of eq_fixed or field_fixed must be false.",
        )
        self._field_fixed = field_fixed
        self._eq_fixed = eq_fixed
        self._bs_chunk_size = bs_chunk_size
        B_plasma_chunk_size = parse_argname_change(
            B_plasma_chunk_size, kwargs, "loop", "B_plasma_chunk_size"
        )
        if B_plasma_chunk_size == 0:
            B_plasma_chunk_size = None
        self._B_plasma_chunk_size = B_plasma_chunk_size
        self._sheet_current = hasattr(eq.surface, "Phi_mn")
        things = []
        if not eq_fixed:
            things.append(self._eq)
        if not field_fixed:
            things.append(self._field)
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
        from desc.magnetic_fields import SumMagneticField

        eq = self._eq

        if self._source_grid is None:
            # for axisymmetry we still need to know about toroidal effects, so its
            # cheapest to pretend there are extra field periods
            source_grid = LinearGrid(
                rho=np.array([1.0]),
                M=eq.M_grid,
                N=eq.N_grid,
                NFP=eq.NFP if eq.N > 0 else 64,
                sym=False,
            )
        else:
            source_grid = self._source_grid

        if self._eval_grid is None:
            eval_grid = source_grid
        else:
            eval_grid = self._eval_grid

        self._use_same_grid = eval_grid.equiv(source_grid)

        errorif(
            not np.all(source_grid.nodes[:, 0] == 1.0),
            ValueError,
            "source_grid contains nodes not on rho=1",
        )
        errorif(
            not np.all(eval_grid.nodes[:, 0] == 1.0),
            ValueError,
            "eval_grid contains nodes not on rho=1",
        )
        errorif(
            source_grid.sym,
            ValueError,
            "Source grids for singular integrals must be non-symmetric",
        )

        if self._st is None or self._sz is None or self._q is None:
            ratio_data = eq.compute(
                ["|e_theta x e_zeta|", "e_theta", "e_zeta"], grid=source_grid
            )
            st, sz, q = best_params(source_grid, best_ratio(ratio_data))
            self._st = setdefault(self._st, st)
            self._sz = setdefault(self._sz, sz)
            self._q = setdefault(self._q, q)

        try:
            interpolator = FFTInterpolator(
                eval_grid, source_grid, self._st, self._sz, self._q
            )
        except AssertionError as e:
            warnif(
                True,
                msg="Could not build fft interpolator, switching to dft which is slow."
                "\nReason: " + str(e),
            )
            interpolator = DFTInterpolator(
                eval_grid, source_grid, self._st, self._sz, self._q
            )

        # whether the matrix can be stored, to reuse it between chunks of tangents
        self._linearized_integral = _can_linearize(
            interpolator, _kernel_biot_savart
        ) and _can_store_operator(interpolator, _kernel_biot_savart)

        edge_pres = np.max(np.abs(eq.compute("p", grid=eval_grid)["p"]))
        warnif(
            (edge_pres * mu_0 > 1e-6) and not self._sheet_current,
            UserWarning,
            f"Boundary pressure is nonzero (max {edge_pres} Pa), "
            + "a sheet current should be included.",
        )

        self._eq_data_keys = [
            "K_vc",
            "B",
            "|B|^2",
            "R",
            "phi",
            "Z",
            "e^rho",
            "n_rho",
            "|e_theta x e_zeta|",
            "p",
        ]

        timer = Timer()
        if verbose > 0:
            print("Precomputing transforms")
        timer.start("Precomputing transforms")

        source_profiles = get_profiles(self._eq_data_keys, obj=eq, grid=source_grid)
        source_transforms = get_transforms(self._eq_data_keys, obj=eq, grid=source_grid)
        if self._use_same_grid:
            eval_profiles = source_profiles
            eval_transforms = source_transforms
        else:
            eval_profiles = get_profiles(self._eq_data_keys, obj=eq, grid=eval_grid)
            eval_transforms = get_transforms(self._eq_data_keys, obj=eq, grid=eval_grid)

        neq = 3 if self._sheet_current else 2  # number of equations we're using

        self._constants = {
            "eval_transforms": eval_transforms,
            "eval_profiles": eval_profiles,
            "source_transforms": source_transforms,
            "source_profiles": source_profiles,
            "interpolator": interpolator,
            "field": SumMagneticField(self._field),
            "quad_weights": np.sqrt(np.tile(eval_transforms["grid"].weights, neq)),
        }

        if self._sheet_current:
            self._sheet_data_keys = ["K"]
            self._constants["sheet_source_transforms"] = get_transforms(
                self._sheet_data_keys, obj=eq.surface, grid=source_grid
            )
            self._constants["sheet_eval_transforms"] = (
                self._constants["sheet_source_transforms"]
                if self._use_same_grid
                else get_transforms(
                    self._sheet_data_keys, obj=eq.surface, grid=eval_grid
                )
            )
            # The sheet sits on the plasma boundary, which the rest of this objective
            # takes from R_lmn, Z_lmn at rho=1. Mapping R_lmn, Z_lmn to the surface
            # coefficients (instead of reading Rb_lmn, Zb_lmn) keeps the sheet on that
            # same surface, and lets derivatives through ProximalProjection reach the
            # sheet geometry, since the proximal tangent leaves Rb_lmn, Zb_lmn at zero.
            obj_bdryR = BoundaryRSelfConsistency(eq=eq)
            obj_bdryZ = BoundaryZSelfConsistency(eq=eq)
            obj_bdryR.build(verbose=0)
            obj_bdryZ.build(verbose=0)
            self._constants["A_Rlmn_to_Rb"] = jnp.asarray(obj_bdryR._A)
            self._constants["A_Zlmn_to_Zb"] = jnp.asarray(obj_bdryZ._A)

        if self._eq_fixed:
            source_data = compute_fun(
                "desc.equilibrium.equilibrium.Equilibrium",
                self._eq_data_keys,
                params=self._eq.params_dict,
                transforms=source_transforms,
                profiles=source_profiles,
            )
            eval_data = (
                source_data
                if self._use_same_grid
                else compute_fun(
                    "desc.equilibrium.equilibrium.Equilibrium",
                    self._eq_data_keys,
                    params=self._eq.params_dict,
                    transforms=eval_transforms,
                    profiles=eval_profiles,
                )
            )

            # sheet current stuff
            if self._sheet_current:
                p = self._eq.surface
                sheet_params = {
                    "R_lmn": jnp.dot(
                        self._constants["A_Rlmn_to_Rb"], self._eq.params_dict["R_lmn"]
                    ),
                    "Z_lmn": jnp.dot(
                        self._constants["A_Zlmn_to_Zb"], self._eq.params_dict["Z_lmn"]
                    ),
                    "I": self._eq.params_dict["I"],
                    "G": self._eq.params_dict["G"],
                    "Phi_mn": self._eq.params_dict["Phi_mn"],
                }
                sheet_source_data = compute_fun(
                    p,
                    self._sheet_data_keys,
                    params=sheet_params,
                    transforms=self._constants["sheet_source_transforms"],
                    profiles={},
                )
                sheet_eval_data = (
                    sheet_source_data
                    if self._use_same_grid
                    else compute_fun(
                        p,
                        self._sheet_data_keys,
                        params=sheet_params,
                        transforms=self._constants["sheet_eval_transforms"],
                        profiles={},
                    )
                )

                self._constants["sheet_eval_data"] = sheet_eval_data
                source_data["K_vc"] += sheet_source_data["K"]

            Bplasma = virtual_casing_biot_savart(
                eval_data,
                source_data,
                interpolator,
                chunk_size=self._B_plasma_chunk_size,
            )
            # need extra factor of B/2 bc we're evaluating on plasma surface
            Bplasma = Bplasma + eval_data["B"] / 2

            self._constants["source_data"] = source_data
            self._constants["eval_data"] = eval_data
            self._constants["Bplasma"] = Bplasma

        timer.stop("Precomputing transforms")
        if verbose > 1:
            timer.disp("Precomputing transforms")

        self._dim_f = neq * eval_grid.num_nodes

        if self._normalize:
            scales = compute_scaling_factors(eq)
            Bn_norm = (
                np.ones(eval_grid.num_nodes) * scales["B"] * scales["R0"] * scales["a"]
            )
            B2_norm = (
                np.ones(eval_grid.num_nodes)
                * scales["B"] ** 2
                * scales["R0"]
                * scales["a"]
            )
            self._normalization = np.concatenate([Bn_norm, B2_norm])
            if self._sheet_current:
                self._normalization = np.concatenate([self._normalization, Bn_norm])

        super().build(use_jit=use_jit, verbose=verbose)

    def compute(self, *params, constants=None):
        """Compute boundary force error.

        Parameters
        ----------
        params : dict
            One or more dictionaries of parameters. If field_fixed=True, then params[0]
            is the equilibrium parameters, e.g. Equilibrium.params_dict. If
            eq_fixed=True, then params[0:] are field parameters, e.g.
            MagneticField.params_dict. Otherwise, params[0] are the equilibrium
            params and params[1:] are the field params.
        constants : dict
            Dictionary of constant data, eg transforms, profiles etc. Defaults to
            self.constants. (Deprecated)

        Returns
        -------
        f : ndarray
            Boundary error. First half is √g𝐁⋅𝐧 in T*m^2, second half is
            √g[[B² + 2μ₀p]] in T^2*m^2. If sheet current is included, third half is
            √g||μ₀𝐊 − 𝐧 × [𝐁]|| in T*m^2

        """
        if self._eq_fixed:
            field_params = params
            eq_params = None
        elif self._field_fixed:
            eq_params = params[0]
            field_params = None
        else:
            eq_params = params[0]
            field_params = params[1:]
        constants = self._get_deprecated_constants(constants)

        if self._eq_fixed:
            source_data = constants["source_data"]
            eval_data = constants["eval_data"]
            Bplasma = constants["Bplasma"]
            if self._sheet_current:
                sheet_eval_data = constants["sheet_eval_data"]
        else:
            source_data = compute_fun(
                "desc.equilibrium.equilibrium.Equilibrium",
                self._eq_data_keys,
                params=eq_params,
                transforms=constants["source_transforms"],
                profiles=constants["source_profiles"],
            )
            eval_data = (
                source_data
                if self._use_same_grid
                else compute_fun(
                    "desc.equilibrium.equilibrium.Equilibrium",
                    self._eq_data_keys,
                    params=eq_params,
                    transforms=constants["eval_transforms"],
                    profiles=constants["eval_profiles"],
                )
            )

            if self._sheet_current:
                p = self._eq.surface
                sheet_params = {
                    "R_lmn": jnp.dot(constants["A_Rlmn_to_Rb"], eq_params["R_lmn"]),
                    "Z_lmn": jnp.dot(constants["A_Zlmn_to_Zb"], eq_params["Z_lmn"]),
                    "I": eq_params["I"],
                    "G": eq_params["G"],
                    "Phi_mn": eq_params["Phi_mn"],
                }
                sheet_source_data = compute_fun(
                    p,
                    self._sheet_data_keys,
                    params=sheet_params,
                    transforms=constants["sheet_source_transforms"],
                    profiles={},
                )
                sheet_eval_data = (
                    sheet_source_data
                    if self._use_same_grid
                    else compute_fun(
                        p,
                        self._sheet_data_keys,
                        params=sheet_params,
                        transforms=constants["sheet_eval_transforms"],
                        profiles={},
                    )
                )
                source_data["K_vc"] += sheet_source_data["K"]

            Bplasma = virtual_casing_biot_savart(
                eval_data,
                source_data,
                constants["interpolator"],
                chunk_size=self._B_plasma_chunk_size,
            )
            # need extra factor of B/2 bc we're evaluating on plasma surface
            Bplasma = Bplasma + eval_data["B"] / 2

        x = jnp.array([eval_data["R"], eval_data["phi"], eval_data["Z"]]).T
        # can always pass in field params. If they're None, it just uses the
        # defaults for the given field.
        if self._field_fixed:
            Bext = _fixed_field_at_points(
                constants["field"], x, self._field_grid, self._bs_chunk_size
            )
        else:
            Bext = constants["field"].compute_magnetic_field(
                x,
                source_grid=self._field_grid,
                basis="rpz",
                params=field_params,
                chunk_size=self._bs_chunk_size,
            )
        Bex_total = Bext + Bplasma
        Bin_total = eval_data["B"]
        Bn = jnp.sum(Bex_total * eval_data["n_rho"], axis=-1)

        bsq_out = jnp.sum(Bex_total * Bex_total, axis=-1)
        bsq_in = jnp.sum(Bin_total * Bin_total, axis=-1)

        g = eval_data["|e_theta x e_zeta|"]
        Bn_err = Bn * g
        Bsq_err = jnp.where(
            eval_data["p"] == 0,
            (bsq_in - bsq_out) * g,
            (bsq_in - bsq_out + eval_data["p"] * 2 * mu_0) * g,
        )
        Bjump = Bex_total - Bin_total
        if self._sheet_current:
            Kerr = mu_0 * sheet_eval_data["K"] - jnp.cross(eval_data["n_rho"], Bjump)
            Kerr = jnp.linalg.norm(Kerr, axis=-1) * g
            return jnp.concatenate([Bn_err, Bsq_err, Kerr])
        else:
            return jnp.concatenate([Bn_err, Bsq_err])

    def print_value(self, args, args0=None, fse=None, f0se=None, **kwargs):
        """Print the value of the objective and return a dict of values."""
        out = {}
        f, _, f0, _, has_f0 = self._get_values_to_print(
            args, args0, fse, f0se, **kwargs
        )
        # try to do weighted mean if possible
        constants = self._get_deprecated_constants(kwargs.get("constants", None))
        if constants is None:
            w = jnp.ones_like(f)
        else:
            w = constants["quad_weights"]

        abserr = jnp.all(self.target == 0)
        pre_width = len("Maximum absolute ") if abserr else len("Maximum ")

        # this objective is really 3 residuals concatenated so its helpful to
        # print them individually.
        def _print(fmt, fmax, fmin, fmean, f0max, f0min, f0mean, norm, unit):

            print(
                "Maximum "
                + ("absolute " if abserr else "")
                + fmt.format(f0max, fmax)
                + unit
            )
            print(
                "Minimum "
                + ("absolute " if abserr else "")
                + fmt.format(f0min, fmin)
                + unit
            )
            print(
                "Average "
                + ("absolute " if abserr else "")
                + fmt.format(f0mean, fmean)
                + unit
            )

            if self._normalize and units != "(dimensionless)":
                print(
                    "Maximum "
                    + ("absolute " if abserr else "")
                    + fmt.format(f0max / norm, fmax / norm)
                    + "(normalized)"
                )
                print(
                    "Minimum "
                    + ("absolute " if abserr else "")
                    + fmt.format(f0min / norm, fmin / norm)
                    + "(normalized)"
                )
                print(
                    "Average "
                    + ("absolute " if abserr else "")
                    + fmt.format(f0mean / norm, fmean / norm)
                    + "(normalized)"
                )

        formats = [
            "Boundary normal field error: ",
            "Boundary magnetic pressure error: ",
            "Boundary field jump error: ",
        ]
        units = ["(T*m^2)", "(T^2*m^2)", "(T*m^2)"]
        if self._sheet_current:
            nn = f.size // 3
            norms = [
                self.normalization[0],
                self.normalization[nn],
                self.normalization[-1],
            ]
        else:
            nn = f.size // 2
            formats = formats[:-1]
            units = units[:-1]
            norms = [self.normalization[0], self.normalization[nn]]
        for i, (fmti, norm, unit) in enumerate(zip(formats, norms, units)):
            fi = f[i * nn : (i + 1) * nn]
            f0i = f0[i * nn : (i + 1) * nn]
            # target == 0 probably indicates f is some sort of error metric,
            # mean abs makes more sense than mean
            fi = jnp.abs(fi) if abserr else fi
            f0i = jnp.abs(f0i) if abserr else f0i
            wi = w[i * nn : (i + 1) * nn]
            fmax = jnp.max(fi)
            fmin = jnp.min(fi)
            fmean = jnp.mean(fi * wi) / jnp.mean(wi)

            f0max = jnp.max(f0i)
            f0min = jnp.min(f0i)
            f0mean = jnp.mean(f0i * wi) / jnp.mean(wi)
            out[fmti] = {
                "f_max": fmax,
                "f_min": fmin,
                "f_mean": fmean,
                "f_max_norm": fmax / norm,
                "f_min_norm": fmin / norm,
                "f_mean_norm": fmean / norm,
            }
            if has_f0:
                out[fmti]["f0_max"] = f0max
                out[fmti]["f0_min"] = f0min
                out[fmti]["f0_mean"] = f0mean
                out[fmti]["f0_max_norm"] = f0max / norm
                out[fmti]["f0_min_norm"] = f0min / norm
                out[fmti]["f0_mean_norm"] = f0mean / norm
            fmt = (
                f"{fmti:<{PRINT_WIDTH-pre_width}}" + "{:10.3e}  -->  {:10.3e} "
                if has_f0
                else f"{fmti:<{PRINT_WIDTH-pre_width}}" + "{:10.3e} "
            )
            _print(fmt, fmax, fmin, fmean, f0max, f0min, f0mean, norm, unit)
        return out


class BoundaryErrorNESTOR(_Objective):
    """Pressure balance across LCFS.

    Uses NESTOR algorithm to compute B_vac such that (B_vac + B_coil)*n=0,
    then calculates the pressure mismatch across the boundary:

        1/2mu0*(B_vac + B_coil)^2 - 1/2mu0*B_plasma^2 - p

    Residuals are weighted by the local area element ||𝐞_θ × 𝐞_ζ|| Δθ Δζ

    Note: This objective is still experimental and may not work in all cases.
    Recommend using ``BoundaryError`` or ``VacuumBoundaryError``

    Parameters
    ----------
    eq : Equilibrium
        Equilibrium that will be optimized to satisfy the Objective.
    field : MagneticField
        External field produced by coils.
    mf, nf : integer
        maximum poloidal and toroidal mode numbers to use for NESTOR scalar potential.
    ntheta, nzeta : int
        number of grid points in poloidal, toroidal directions to use in NESTOR.
    field_grid : Grid, optional
        Grid used to discretize field.

    """

    __doc__ = __doc__.rstrip() + collect_docs(
        target_default="``target=0``.", bounds_default="``target=0``."
    )

    _scalar = False
    _linear = False
    _print_value_fmt = "Boundary magnetic pressure error: "
    _units = "(T^2*m^2)"
    _coordinates = "rtz"

    def __init__(
        self,
        eq,
        field,
        target=None,
        bounds=None,
        weight=1,
        mf=None,
        nf=None,
        ntheta=None,
        nzeta=None,
        field_grid=None,
        normalize=True,
        normalize_target=True,
        loss_function=None,
        deriv_mode="auto",
        name="NESTOR Boundary",
        jac_chunk_size=None,
    ):
        if target is None and bounds is None:
            target = 0
        self._mf = mf
        self._nf = nf
        self._ntheta = ntheta
        self._nzeta = nzeta
        self._field = [field] if not isinstance(field, list) else field
        self._field_grid = field_grid
        super().__init__(
            things=eq,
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
        from desc.magnetic_fields import SumMagneticField

        eq = self.things[0]
        self._mf = eq.M + 1 if self._mf is None else self._mf
        self._nf = eq.N if self._nf is None else self._nf
        self._ntheta = 4 * eq.M + 1 if self._ntheta is None else self._ntheta
        self._nzeta = 4 * eq.N + 1 if self._nzeta is None else self._nzeta

        nest = Nestor(
            eq,
            SumMagneticField(self._field),
            self._mf,
            self._nf,
            self._ntheta,
            self._nzeta,
            self._field_grid,
        )
        grid = LinearGrid(rho=1, theta=self._ntheta, zeta=self._nzeta, NFP=eq.NFP)
        self._data_keys = ["current", "|B|^2", "p", "|e_theta x e_zeta|"]

        timer = Timer()
        if verbose > 0:
            print("Precomputing transforms")
        timer.start("Precomputing transforms")

        profiles = get_profiles(self._data_keys, obj=eq, grid=grid)
        transforms = get_transforms(self._data_keys, obj=eq, grid=grid)

        self._constants = {
            "transforms": transforms,
            "profiles": profiles,
            "nestor": nest,
            "quad_weights": np.sqrt(transforms["grid"].weights),
        }

        timer.stop("Precomputing transforms")
        if verbose > 1:
            timer.disp("Precomputing transforms")

        self._dim_f = grid.num_nodes

        if self._normalize:
            scales = compute_scaling_factors(eq)
            self._normalization = scales["B"] ** 2 * scales["R0"] * scales["a"]

        super().build(use_jit=use_jit, verbose=verbose)

    def compute(self, params, constants=None):
        """Compute boundary magnetic pressure error.

        Parameters
        ----------
        params : dict
            Dictionary of equilibrium degrees of freedom, eg Equilibrium.params_dict
        constants : dict
            Dictionary of constant data, eg transforms, profiles etc. Defaults to
            self.constants. (Deprecated)

        Returns
        -------
        f : ndarray
            Boundary magnetic pressure error (T^2*m^2).

        """
        constants = self._get_deprecated_constants(constants)
        data = compute_fun(
            "desc.equilibrium.equilibrium.Equilibrium",
            self._data_keys,
            params=params,
            transforms=constants["transforms"],
            profiles=constants["profiles"],
        )

        ctor = jnp.mean(data["current"])
        out = constants["nestor"].compute(params["R_lmn"], params["Z_lmn"], ctor)
        grid = constants["nestor"]._Rb_transform.grid
        bsq = out[1]["|B|^2"].reshape(grid.num_zeta, grid.num_theta).T.flatten()
        bv = bsq

        bp = data["|B|^2"]
        g = data["|e_theta x e_zeta|"]
        return (bv - bp - data["p"] * (2 * mu_0)) * g
