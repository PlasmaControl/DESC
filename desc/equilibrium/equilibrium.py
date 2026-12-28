"""Core class representing MHD equilibrium."""

import copy
import numbers
import os
import warnings
from collections.abc import MutableSequence
from typing import overload

import numpy as np
from scipy import special
from scipy.constants import mu_0

from desc.backend import execute_on_cpu, jnp
from desc.basis import (
    FourierZernikeBasis,
    FourierZernikeRidgeBasis,
    fourier,
    zernike_radial,
)
from desc.compat import ensure_positive_jacobian
from desc.compute import compute as compute_fun
from desc.compute import data_index
from desc.compute.utils import (
    _grow_seeds,
    _parse_parameterization,
    get_data_deps,
    get_params,
    get_profiles,
    get_transforms,
)
from desc.geometry import (
    FourierRZCurve,
    FourierRZToroidalRidgeSurface,
    FourierRZToroidalSurface,
    ZernikeRZToroidalSection,
)
from desc.grid import Grid, LinearGrid, QuadratureGrid, _Grid
from desc.input_reader import InputReader
from desc.io import IOAble
from desc.objectives import (
    ObjectiveFunction,
    get_equilibrium_objective,
    get_fixed_axis_constraints,
    get_fixed_boundary_constraints,
)
from desc.optimizable import Optimizable, optimizable_parameter
from desc.optimize import LinearConstraintProjection, Optimizer
from desc.perturbations import perturb
from desc.profiles import HermiteSplineProfile, SplineProfile, _Profile
from desc.transform import Transform
from desc.utils import (
    ResolutionWarning,
    check_nonnegint,
    check_posint,
    copy_coeffs,
    errorif,
    get_ess_scale,
    only1,
    setdefault,
    warnif,
)

from ..compute.data_index import is_0d_vol_grid, is_1dr_rad_grid, is_1dz_tor_grid
from .coords import (
    _map_poloidal_coordinates,
    get_rtz_grid,
    is_nested,
    map_coordinates,
    to_sfl,
)
from .initial_guess import set_initial_guess
from .utils import (
    ensure_consistent_profile_eq_resolution,
    parse_axis,
    parse_profile,
    parse_surface,
)

_kinetic_profile_names = [
    "_electron_temperature",
    "_electron_density",
    "_ion_temperature",
    "_ion_density",
    "_atomic_number",
]


class Equilibrium(IOAble, Optimizable):
    """Equilibrium is an object that represents a plasma equilibrium.

    It contains information about a plasma state, including the shapes of flux surfaces
    and profile inputs. It can compute additional information, such as the magnetic
    field and plasma currents, as well as "solving" itself by finding the equilibrium
    fields, and perturbing those fields to find nearby equilibria.

    Note that any passed-in profiles with resolution lower than eq.L will be
    automatically increased in resolution to match eq.L. Higher resolution profiles will
    be left untouched.

    Parameters
    ----------
    Psi : float (optional)
        total toroidal flux (in Webers) within LCFS. Default 1.0
    NFP : int (optional)
        number of field periods Default ``surface.NFP`` or 1
    L : int (optional)
        Radial resolution. Default 2*M for ``spectral_indexing=='fringe'``, else M
    M : int (optional)
        Poloidal resolution. Default surface.M or 1
    N : int (optional)
        Toroidal resolution. Default surface.N or 0
    L_grid : int (optional)
        resolution of real space nodes in radial direction
    M_grid : int (optional)
        resolution of real space nodes in poloidal direction
    N_grid : int (optional)
        resolution of real space nodes in toroidal direction
    pressure : Profile or ndarray shape(k,2) (optional)
        Pressure profile or array of mode numbers and spectral coefficients.
        Default is a PowerSeriesProfile with zero pressure
    iota : Profile or ndarray shape(k,2) (optional)
        Rotational transform profile or array of mode numbers and spectral coefficients
    current : Profile or ndarray shape(k,2) (optional)
        Toroidal current profile or array of mode numbers and spectral coefficients
        Default is a PowerSeriesProfile with zero toroidal current
    electron_temperature : Profile or ndarray shape(k,2) (optional)
        Electron temperature (eV) profile or array of mode numbers and spectral
        coefficients. Must be supplied with corresponding density.
        Cannot specify both kinetic profiles and pressure.
    electron_density : Profile or ndarray shape(k,2) (optional)
        Electron density (m^-3) profile or array of mode numbers and spectral
        coefficients. Must be supplied with corresponding temperature.
        Cannot specify both kinetic profiles and pressure.
    ion_temperature : Profile or ndarray shape(k,2) (optional)
        Ion temperature (eV) profile or array of mode numbers and spectral coefficients.
        Default is to assume electrons and ions have the same temperature.
    ion_density : Profile or ndarray shape(k,2) (optional)
        Ion density (m^-3) profile or array of mode numbers and spectral
        coefficients. If not supplied, ion density will be computed as ni = ne / Zeff.
    atomic_number : Profile or ndarray shape(k,2) (optional)
        Effective atomic number (Z_eff) profile or ndarray of mode numbers and spectral
        coefficients. Default is 1.
    anisotropy : Profile or ndarray
        Anisotropic pressure profile or array of mode numbers and spectral coefficients.
        Default is a PowerSeriesProfile with zero anisotropic pressure.
    surface: Surface or ndarray shape(k,5) (optional)
        Fixed boundary surface shape, as a Surface object or array of
        spectral mode numbers and coefficients of the form [l, m, n, R, Z].
        Default is a FourierRZToroidalSurface with major radius 10 and minor radius 1
    axis : Curve or ndarray shape(k,3) (optional)
        Initial guess for the magnetic axis as a Curve object or ndarray
        of mode numbers and spectral coefficients of the form [n, R, Z].
        Default is the centroid of the surface.
    sym : bool (optional)
        Whether to enforce stellarator symmetry. Default surface.sym or False.
    spectral_indexing : str (optional)
        Type of Zernike indexing scheme to use. Default ``'ansi'``
    check_orientation : bool
        ensure that this equilibrium has a right handed orientation. Do not set to False
        unless you are sure the parameterization you have given is right handed
        (ie, e_theta x e_zeta points outward from the surface).
    ensure_nested : bool
        If True, and the default initial guess does not produce nested surfaces,
        run a small optimization problem to attempt to refine initial guess to improve
        coordinate mapping.

    """

    _io_attrs_ = [
        "_sym",
        "_R_sym",
        "_Z_sym",
        "_Psi",
        "_NFP",
        "_L",
        "_M",
        "_N",
        "_R_lmn",
        "_Z_lmn",
        "_L_lmn",
        "_R_basis",
        "_Z_basis",
        "_L_basis",
        "_surface",
        "_axis",
        "_pressure",
        "_iota",
        "_current",
        "_electron_temperature",
        "_electron_density",
        "_ion_temperature",
        "_ion_density",
        "_atomic_number",
        "_anisotropy",
        "_spectral_indexing",
        "_bdry_mode",
        "_L_grid",
        "_M_grid",
        "_N_grid",
    ]
    _static_attrs = Optimizable._static_attrs + [
        "_sym",
        "_R_sym",
        "_Z_sym",
        "_NFP",
        "_L",
        "_M",
        "_N",
        "_L_grid",
        "_M_grid",
        "_N_grid",
        "_spectral_indexing",
        "_bdry_mode",
        "_R_basis",
        "_Z_basis",
        "_L_basis",
    ]

    @execute_on_cpu
    def __init__(
        self,
        Psi=1.0,
        NFP=None,
        L=None,
        M=None,
        N=None,
        L_grid=None,
        M_grid=None,
        N_grid=None,
        pressure=None,
        iota=None,
        current=None,
        electron_temperature=None,
        electron_density=None,
        ion_temperature=None,
        ion_density=None,
        atomic_number=None,
        anisotropy=None,
        surface=None,
        axis=None,
        sym=None,
        spectral_indexing=None,
        check_orientation=True,
        ensure_nested=True,
        **kwargs,
    ):
        errorif(
            not isinstance(float(Psi), numbers.Real),
            ValueError,
            f"Psi should be a real integer or float, got {type(Psi)}",
        )
        self._Psi = jnp.float64(float(Psi))

        errorif(
            spectral_indexing
            not in [
                None,
                "ansi",
                "fringe",
            ],
            ValueError,
            "spectral_indexing should be one of 'ansi', 'fringe', None, got "
            + f"{spectral_indexing}",
        )
        self._spectral_indexing = setdefault(
            spectral_indexing, getattr(surface, "spectral_indexing", "ansi")
        )

        NFP = check_posint(NFP, "NFP")
        self._NFP = int(
            setdefault(NFP, getattr(surface, "NFP", getattr(axis, "NFP", 1)))
        )

        # stellarator symmetry for bases
        errorif(
            sym
            not in [
                None,
                True,
                False,
            ],
            ValueError,
            f"sym should be one of True, False, None, got {sym}",
        )
        self._sym = bool(setdefault(sym, getattr(surface, "sym", False)))
        self._R_sym = "cos" if self.sym else False
        self._Z_sym = "sin" if self.sym else False

        # surface
        self._surface, self._bdry_mode = parse_surface(
            surface, self.NFP, self.sym, self.spectral_indexing
        )

        # magnetic axis
        self._axis = parse_axis(axis, self.NFP, self.sym, self.surface)

        # resolution
        L = check_nonnegint(L, "L")
        M = check_nonnegint(M, "M")
        N = check_nonnegint(N, "N")
        L_grid = check_nonnegint(L_grid, "L_grid")
        M_grid = check_nonnegint(M_grid, "M_grid")
        N_grid = check_nonnegint(N_grid, "N_grid")

        self._N = int(setdefault(N, self.surface.N))
        self._M = int(setdefault(M, self.surface.M))
        self._L = int(
            setdefault(
                L,
                max(
                    self.surface.L,
                    self.M if (self.spectral_indexing == "ansi") else 2 * self.M,
                ),
            )
        )
        self._L_grid = setdefault(L_grid, 2 * self.L)
        self._M_grid = setdefault(M_grid, 2 * self.M)
        self._N_grid = setdefault(N_grid, 2 * self.N)

        self._surface.change_resolution(self.L, self.M, self.N, sym=self.sym)
        self._axis.change_resolution(self.N, sym=self.sym)

        # bases
        self._R_basis = FourierZernikeBasis(
            L=self.L,
            M=self.M,
            N=self.N,
            NFP=self.NFP,
            sym=self._R_sym,
            spectral_indexing=self.spectral_indexing,
        )
        self._Z_basis = FourierZernikeBasis(
            L=self.L,
            M=self.M,
            N=self.N,
            NFP=self.NFP,
            sym=self._Z_sym,
            spectral_indexing=self.spectral_indexing,
        )
        self._L_basis = FourierZernikeBasis(
            L=self.L,
            M=self.M,
            N=self.N,
            NFP=self.NFP,
            sym=self._Z_sym,
            spectral_indexing=self.spectral_indexing,
        )

        # profiles
        self._pressure = None
        self._iota = None
        self._current = None
        self._electron_temperature = None
        self._electron_density = None
        self._ion_temperature = None
        self._ion_density = None
        self._atomic_number = None

        if current is None and iota is None:
            current = 0
        use_kinetic = any(
            [electron_temperature is not None, electron_density is not None]
        )
        errorif(
            current is not None and iota is not None,
            ValueError,
            "Cannot specify both iota and current profiles.",
        )
        errorif(
            ((pressure is not None) or (anisotropy is not None)) and use_kinetic,
            ValueError,
            "Cannot specify both pressure and kinetic profiles.",
        )
        errorif(
            use_kinetic and (electron_temperature is None or electron_density is None),
            ValueError,
            "Must give at least electron temperature and density to use "
            + "kinetic profiles.",
        )
        if use_kinetic and atomic_number is None:
            atomic_number = 1
        if use_kinetic and ion_temperature is None:
            ion_temperature = electron_temperature
        if not use_kinetic and pressure is None:
            pressure = 0

        self.electron_temperature = parse_profile(
            electron_temperature, "electron temperature"
        )
        self.electron_density = parse_profile(electron_density, "electron density")
        self.ion_temperature = parse_profile(ion_temperature, "ion temperature")
        self.ion_density = parse_profile(ion_density, "ion density")
        self.atomic_number = parse_profile(atomic_number, "atomic number")
        self.pressure = parse_profile(pressure, "pressure")
        self.anisotropy = parse_profile(anisotropy, "anisotropy")
        self._iota = self._current = None
        self.iota = parse_profile(iota, "iota")
        self.current = parse_profile(current, "current")

        # ensure profiles have the right resolution
        for profile in [
            "pressure",
            "iota",
            "current",
            "electron_temperature",
            "electron_density",
            "ion_temperature",
            "ion_density",
            "atomic_number",
            "anisotropy",
        ]:
            p = getattr(self, profile)
            ensure_consistent_profile_eq_resolution(p, self, name=profile)

        # ensure number of field periods agree before setting guesses
        eq_NFP = self.NFP
        surf_NFP = self.surface.NFP if hasattr(self.surface, "NFP") else self.NFP
        axis_NFP = self._axis.NFP
        errorif(
            not (eq_NFP == surf_NFP == axis_NFP),
            ValueError,
            "Unequal number of field periods for equilibrium "
            + f"{eq_NFP}, surface {surf_NFP}, and axis {axis_NFP}",
        )

        # make sure symmetry agrees
        errorif(
            self.sym != self.surface.sym,
            ValueError,
            "Surface and Equilibrium must have the same symmetry",
        )
        self._R_lmn = np.zeros(self.R_basis.num_modes)
        self._Z_lmn = np.zeros(self.Z_basis.num_modes)
        self._L_lmn = np.zeros(self.L_basis.num_modes)

        if ("R_lmn" in kwargs) or ("Z_lmn" in kwargs):
            assert ("R_lmn" in kwargs) and ("Z_lmn" in kwargs), "Must give both R and Z"
            self.R_lmn = kwargs.pop("R_lmn")
            self.Z_lmn = kwargs.pop("Z_lmn")
            self.L_lmn = kwargs.pop("L_lmn", jnp.zeros(self.L_basis.num_modes))
        else:
            self.set_initial_guess(ensure_nested=ensure_nested)
        if check_orientation:
            ensure_positive_jacobian(self)
        if kwargs.get("check_kwargs", True):
            errorif(
                len(kwargs),
                TypeError,
                f"Equilibrium got unexpected kwargs: {kwargs.keys()}",
            )

    def _set_up(self):
        """Set unset attributes after loading.

        To ensure object has all properties needed for current DESC version.
        Allows for backwards-compatibility with equilibria saved/ran with older
        DESC versions.
        """
        for attribute in self._io_attrs_:
            if not hasattr(self, attribute):
                setattr(self, attribute, None)

        if self.current is not None and hasattr(self.current, "_get_transform"):
            # Need to rebuild derivative matrices to get higher order derivatives
            # on equilibrium's saved before GitHub pull request #586.
            self.current._transform = self.current._get_transform(self.current.grid)

        # ensure things that should be ints are ints
        self._L = int(self._L)
        self._M = int(self._M)
        self._N = int(self._N)
        self._NFP = int(self._NFP)
        self._L_grid = int(self._L_grid)
        self._M_grid = int(self._M_grid)
        self._N_grid = int(self._N_grid)

    def _sort_args(self, args):
        """Put arguments in a canonical order. Returns unique sorted elements.

        For Equilibrium, alphabetical order seems to lead to some numerical instability
        so we enforce a particular order that has worked well.
        """
        arg_order = (
            "R_lmn",
            "Z_lmn",
            "L_lmn",
            "p_l",
            "i_l",
            "c_l",
            "Psi",
            "Te_l",
            "ne_l",
            "Ti_l",
            "ni_l",
            "Zeff_l",
            "a_lmn",
            "Ra_n",
            "Za_n",
            "Rb_lmn",
            "Zb_lmn",
            "I",
            "G",
            "Phi_mn",
        )
        assert sorted(args) == sorted(arg_order)
        return [arg for arg in arg_order if arg in args]

    def __repr__(self):
        """String form of the object."""
        return (
            type(self).__name__
            + " at "
            + str(hex(id(self)))
            + " (L={}, M={}, N={}, NFP={}, sym={}, spectral_indexing={})".format(
                self.L, self.M, self.N, self.NFP, self.sym, self.spectral_indexing
            )
        )

    def set_initial_guess(self, *args, ensure_nested=True):
        """Set the initial guess for the flux surfaces, eg R_lmn, Z_lmn, L_lmn.

        Parameters
        ----------
        eq : Equilibrium
            Equilibrium to initialize
        args :
            either:
              - No arguments, in which case eq.surface will be scaled for the guess.
              - Another Surface object, which will be scaled to generate the guess.
                Optionally a Curve object may also be supplied for the magnetic axis.
              - Another Equilibrium, whose flux surfaces will be used.
              - File path to a VMEC or DESC equilibrium, which will be loaded and used.
              - Grid and 2-3 ndarrays, specifying the flux surface locations (R, Z, and
                optionally lambda) at fixed flux coordinates. All arrays should have the
                same length. Optionally, an ndarray of shape(k,3) may be passed instead
                of a grid.
        ensure_nested : bool
            If True, and the default initial guess does not produce nested surfaces,
            run a small optimization problem to attempt to refine initial guess to
            improve coordinate mapping.

        Examples
        --------
        Use existing equil.surface and scales down for guess:

        >>> equil.set_initial_guess()

        Use supplied Surface and scales down for guess. Assumes axis is centroid
        of user supplied surface:

        >>> equil.set_initial_guess(surface)

        Optionally, an interior surface may be scaled by giving the surface a
        flux label:

        >>> surf = FourierRZToroidalSurface(rho=0.7)
        >>> equil.set_initial_guess(surf)

        Use supplied Surface and a supplied Curve for axis and scales between
        them for guess:

        >>> equil.set_initial_guess(surface, curve)

        Use the flux surfaces from an existing Equilibrium:

        >>> equil.set_initial_guess(equil2)

        Use flux surfaces from existing Equilibrium or VMEC output stored on disk:

        >>> equil.set_initial_guess(path_to_saved_DESC_or_VMEC_output)

        Use flux surfaces specified by points:
        nodes should either be a Grid or an ndarray, shape(k,3) giving the locations
        in rho, theta, zeta coordinates. R, Z, and optionally lambda should be
        array-like, shape(k,) giving the corresponding real space coordinates

        >>> equil.set_initial_guess(nodes, R, Z, lambda)

        """
        set_initial_guess(self, *args, ensure_nested=ensure_nested)

    def copy(self, deepcopy=True):
        """Return a (deep)copy of this equilibrium."""
        if deepcopy:
            new = copy.deepcopy(self)
        else:
            new = copy.copy(self)
        return new

    @execute_on_cpu
    def change_resolution(
        self,
        L=None,
        M=None,
        N=None,
        L_grid=None,
        M_grid=None,
        N_grid=None,
        NFP=None,
        sym=None,
    ):
        """Set the spectral resolution and real space grid resolution.

        Parameters
        ----------
        L : int
            Maximum radial Zernike mode number.
        M : int
            Maximum poloidal Fourier mode number.
        N : int
            Maximum toroidal Fourier mode number.
        L_grid : int
            Radial real space grid resolution.
        M_grid : int
            Poloidal real space grid resolution.
        N_grid : int
            Toroidal real space grid resolution.
        NFP : int
            Number of field periods.
        sym : bool
            Whether to enforce stellarator symmetry.

        """
        warnif(
            L is not None and L < self.L,
            UserWarning,
            "Reducing radial (L) resolution can make plasma boundary inconsistent. "
            + "Recommend calling `eq.surface = eq.get_surface_at(rho=1.0)`",
        )
        self._L = int(setdefault(L, self.L))
        self._M = int(setdefault(M, self.M))
        self._N = int(setdefault(N, self.N))
        self._L_grid = int(setdefault(L_grid, self.L_grid))
        self._M_grid = int(setdefault(M_grid, self.M_grid))
        self._N_grid = int(setdefault(N_grid, self.N_grid))
        self._NFP = int(setdefault(NFP, self.NFP))
        self._sym = bool(setdefault(sym, self.sym))

        old_modes_R = self.R_basis.modes
        old_modes_Z = self.Z_basis.modes
        old_modes_L = self.L_basis.modes

        self.R_basis.change_resolution(
            self.L, self.M, self.N, NFP=self.NFP, sym="cos" if self.sym else self.sym
        )
        self.Z_basis.change_resolution(
            self.L, self.M, self.N, NFP=self.NFP, sym="sin" if self.sym else self.sym
        )
        self.L_basis.change_resolution(
            self.L, self.M, self.N, NFP=self.NFP, sym="sin" if self.sym else self.sym
        )

        for profile in [
            "pressure",
            "iota",
            "current",
            "electron_temperature",
            "electron_density",
            "ion_temperature",
            "ion_density",
            "atomic_number",
            "anisotropy",
        ]:
            p = getattr(self, profile)
            if hasattr(p, "change_resolution"):
                p.change_resolution(max(p.basis.L, self.L))

        self.surface.change_resolution(
            self.L, self.M, self.N, NFP=self.NFP, sym=self.sym
        )
        self.axis.change_resolution(self.N, NFP=self.NFP, sym=self.sym)

        self._R_lmn = copy_coeffs(self.R_lmn, old_modes_R, self.R_basis.modes)
        self._Z_lmn = copy_coeffs(self.Z_lmn, old_modes_Z, self.Z_basis.modes)
        self._L_lmn = copy_coeffs(self.L_lmn, old_modes_L, self.L_basis.modes)

    @overload
    def get_surface_at(
        self, rho: float, theta: None = None, zeta: None = None
    ) -> FourierRZToroidalSurface: ...

    @overload
    def get_surface_at(
        self, rho: None = None, theta: None = None, *, zeta: float
    ) -> ZernikeRZToroidalSection: ...

    @overload
    def get_surface_at(
        self, rho: None, theta: None, zeta: float
    ) -> ZernikeRZToroidalSection: ...

    @execute_on_cpu
    def get_surface_at(
        self, rho: float | None = None, theta: None = None, zeta: float | None = None
    ) -> FourierRZToroidalSurface | ZernikeRZToroidalSection:
        """Return a representation for a given coordinate surface.

        Parameters
        ----------
        rho, theta, zeta : float or None
            radial, poloidal, or toroidal coordinate for the surface. Only
            one may be specified.

        Returns
        -------
        surf : Surface
            object representing the given surface, either a FourierRZToroidalSurface
            for surfaces of constant rho, or a ZernikeRZToroidalSection for
            surfaces of constant zeta.

        """
        errorif(
            not only1(rho is not None, theta is not None, zeta is not None),
            ValueError,
            f"Only one coordinate can be specified, got {rho}, {theta}, {zeta}",
        )
        errorif(
            theta is not None,
            NotImplementedError,
            "Constant theta surfaces have not been implemented yet",
        )
        if rho is not None:
            assert (rho >= 0) and (rho <= 1)
            surface = FourierRZToroidalSurface(sym=self.sym, NFP=self.NFP, rho=rho)
            surface.change_resolution(self.M, self.N)

            AR = np.zeros((surface.R_basis.num_modes, self.R_basis.num_modes))
            AZ = np.zeros((surface.Z_basis.num_modes, self.Z_basis.num_modes))

            Js = []
            zernikeR = zernike_radial(
                rho, self.R_basis.modes[:, 0], self.R_basis.modes[:, 1]
            )
            for i, (l, m, n) in enumerate(self.R_basis.modes):
                j = np.argwhere(
                    np.logical_and(
                        surface.R_basis.modes[:, 1] == m,
                        surface.R_basis.modes[:, 2] == n,
                    )
                )
                Js.append(j.flatten())
            Js = np.array(Js)
            # Broadcasting at once is faster. We need to use np.arange to avoid
            # setting the value to the whole row.
            AR[Js[:, 0], np.arange(self.R_basis.num_modes)] = zernikeR

            Js = []
            zernikeZ = zernike_radial(
                rho, self.Z_basis.modes[:, 0], self.Z_basis.modes[:, 1]
            )
            for i, (l, m, n) in enumerate(self.Z_basis.modes):
                j = np.argwhere(
                    np.logical_and(
                        surface.Z_basis.modes[:, 1] == m,
                        surface.Z_basis.modes[:, 2] == n,
                    )
                )
                Js.append(j.flatten())
            Js = np.array(Js)
            # Broadcasting at once is faster. We need to use np.arange to avoid
            # setting the value to the whole row.
            AZ[Js[:, 0], np.arange(self.Z_basis.num_modes)] = zernikeZ

            Rb = AR @ self.R_lmn
            Zb = AZ @ self.Z_lmn
            surface.R_lmn = Rb
            surface.Z_lmn = Zb
            return surface

        if zeta is not None:
            assert (zeta >= 0) and (zeta <= 2 * np.pi)
            surface = ZernikeRZToroidalSection(sym=self.sym, zeta=zeta)
            surface.change_resolution(self.L, self.M)

            AR = np.zeros((surface.R_basis.num_modes, self.R_basis.num_modes))
            AZ = np.zeros((surface.Z_basis.num_modes, self.Z_basis.num_modes))

            for i, (l, m, n) in enumerate(self.R_basis.modes):
                j = np.argwhere(
                    np.logical_and(
                        surface.R_basis.modes[:, 0] == l,
                        surface.R_basis.modes[:, 1] == m,
                    )
                )
                AR[j, i] = fourier(zeta, n, self.NFP)

            for i, (l, m, n) in enumerate(self.Z_basis.modes):
                j = np.argwhere(
                    np.logical_and(
                        surface.Z_basis.modes[:, 0] == l,
                        surface.Z_basis.modes[:, 1] == m,
                    )
                )
                AZ[j, i] = fourier(zeta, n, self.NFP)
            Rb = AR @ self.R_lmn
            Zb = AZ @ self.Z_lmn
            surface.R_lmn = Rb
            surface.Z_lmn = Zb
            return surface

    def get_profile(self, name, grid=None, kind="spline", **kwargs) -> _Profile:
        """Return a profile of the desired quantity.

        Parameters
        ----------
        name : str
            Name of the quantity to compute.
            If list is given, then two names are expected: the quantity to spline
            and its radial derivative.
        grid : Grid, optional
            Grid of coordinates to evaluate at. Defaults to the quadrature grid.
            Note profile will only be a function of the radial coordinate.
        kind : {"power_series", "spline", "fourier_zernike"}
            Type of returned profile.

        Returns
        -------
        profile : Profile
            Radial profile of the desired quantity.

        """
        assert kind in {"power_series", "spline", "fourier_zernike"}
        if grid is None:
            grid = QuadratureGrid(self.L_grid, self.M_grid, self.N_grid, self.NFP)
        data = self.compute(name, grid=grid, **kwargs)
        knots = grid.compress(grid.nodes[:, 0])
        if isinstance(name, str):
            f = grid.compress(data[name])
            p = SplineProfile(f, knots, name=name)
        else:
            f, df = map(grid.compress, (data[name[0]], data[name[1]]))
            p = HermiteSplineProfile(f, df, knots, name=name)
        if kind == "power_series":
            p = p.to_powerseries(order=min(self.L, grid.num_rho), xs=knots, sym=True)
        if kind == "fourier_zernike":
            p = p.to_fourierzernike(L=min(self.L, grid.num_rho), xs=knots)
        return p

    def get_axis(self):
        """Return a representation for the magnetic axis.

        Returns
        -------
        axis : FourierRZCurve
            object representing the magnetic axis.
        """
        # value of Zernike polynomials at rho=0 for unique radial modes (+/-1)
        sign_l = np.atleast_2d(((np.arange(0, self.L + 1, 2) / 2) % 2) * -2 + 1).T
        # indices where m=0
        idx0_R = np.where(self.R_basis.modes[:, 1] == 0)[0]
        idx0_Z = np.where(self.Z_basis.modes[:, 1] == 0)[0]
        # indices where l=0 & m=0
        idx00_R = np.where((self.R_basis.modes[:, :2] == [0, 0]).all(axis=1))[0]
        idx00_Z = np.where((self.Z_basis.modes[:, :2] == [0, 0]).all(axis=1))[0]
        # this reshaping assumes the FourierZernike bases are sorted
        R_n = np.sum(
            sign_l * np.reshape(self.R_lmn[idx0_R], (-1, idx00_R.size), order="F"),
            axis=0,
        )
        modes_R = self.R_basis.modes[idx00_R, 2]
        if len(idx00_Z):
            Z_n = np.sum(
                sign_l * np.reshape(self.Z_lmn[idx0_Z], (-1, idx00_Z.size), order="F"),
                axis=0,
            )
            modes_Z = self.Z_basis.modes[idx00_Z, 2]
        else:  # catch cases such as axisymmetry with stellarator symmetry
            Z_n = 0
            modes_Z = 0
        axis = FourierRZCurve(R_n, Z_n, modes_R, modes_Z, NFP=self.NFP, sym=self.sym)
        return axis

    def compute(  # noqa: C901
        self,
        names,
        grid=None,
        params=None,
        transforms=None,
        profiles=None,
        data=None,
        override_grid=True,
        **kwargs,
    ):
        """Compute the quantity given by name on grid.

        If ``grid.coordinates!="rtz"`` then this method may take longer to run
        than usual as a coordinate mapping subproblem will need to be solved.

        Parameters
        ----------
        names : str or array-like of str
            Name(s) of the quantity(s) to compute.
        grid : Grid, optional
            Grid of coordinates to evaluate at. Defaults to the quadrature grid.
        params : dict of ndarray
            Parameters from the equilibrium, such as R_lmn, Z_lmn, i_l, p_l, etc
            Defaults to attributes of self.
        transforms : dict of Transform
            Transforms for R, Z, lambda, etc. Default is to build from grid
        profiles : dict of Profile
            Profile objects for pressure, iota, current, etc. Defaults to attributes
            of self
        data : dict[str, jnp.ndarray]
            Data computed so far, generally output from other compute functions.
            Any vector v = v¹ R̂ + v² ϕ̂ + v³ Ẑ should be given in components
            v = [v¹, v², v³] where R̂, ϕ̂, Ẑ are the normalized basis vectors
            of the cylindrical coordinates R, ϕ, Z.
        override_grid : bool
            If True, override the user supplied grid if necessary and use a full
            resolution grid to compute quantities and then downsample to user requested
            grid. If False, uses only the user specified grid, which may lead to
            inaccurate values for surface or volume averages.

        Returns
        -------
        data : dict of ndarray
            Computed quantity and intermediate variables.

        """
        if isinstance(names, str):
            names = [names]
        if grid is None:
            grid = QuadratureGrid(self.L_grid, self.M_grid, self.N_grid, self.NFP)
        errorif(
            not isinstance(grid, _Grid),
            TypeError,
            msg="must pass in a Grid object for argument grid!"
            f" instead got type {type(grid)}",
        )
        # a check for Redl to prevent computing on-axis or
        # at a rho=1.0 point where profiles vanish
        if (
            any(["Redl" in name for name in names])
            and self.electron_density is not None
        ):
            warnif(
                grid.axis.size,
                UserWarning,
                "Redl formula is undefined at rho=0, "
                "but grid has grid points at rho=0, note that on-axis"
                "current will be NaN.",
            )
            rho = grid.compress(grid.nodes[:, 0], "rho")

            # check if profiles may go to zero
            # if they are exactly zero this would cause NaNs since the profiles
            # vanish.
            warnif(
                np.any(np.isclose(self.electron_density(rho), 0.0, atol=1e-8)),
                UserWarning,
                "Redl formula is undefined where kinetic profiles vanish, "
                "but given electron density vanishes at at least one provided"
                "rho grid point.",
            )
            warnif(
                self.ion_density is not None
                and np.any(np.isclose(self.ion_density(rho), 0.0, atol=1e-8)),
                UserWarning,
                "Redl formula is undefined where kinetic profiles vanish, "
                "but given ion density vanishes at at least one provided"
                "rho grid point.",
            )
            warnif(
                np.any(np.isclose(self.electron_temperature(rho), 0.0, atol=1e-8)),
                UserWarning,
                "Redl formula is undefined where kinetic profiles vanish, "
                "but given electron temperature vanishes at at least one provided"
                "rho grid point.",
            )
            warnif(
                np.any(np.isclose(self.ion_temperature(rho), 0.0, atol=1e-8)),
                UserWarning,
                "Redl formula is undefined where kinetic profiles vanish, "
                "but given ion temperature vanishes at at least one provided"
                "rho grid point.",
            )

        if grid.coordinates != "rtz":
            inbasis = {
                "r": "rho",
                "t": "theta",
                "v": "theta_PEST",
                "a": "alpha",
                "z": "zeta",
                "p": "phi",
            }
            rtz_nodes = self.map_coordinates(
                grid.nodes,
                inbasis=[inbasis[char] for char in grid.coordinates],
                outbasis=("rho", "theta", "zeta"),
                period=grid.period,
                tol=kwargs.pop("tol", 1e-6),
                maxiter=kwargs.pop("maxiter", 30),
            )
            grid = Grid(
                nodes=rtz_nodes,
                coordinates="rtz",
                source_grid=grid,
                sort=False,
                jitable=False,
            )

        method = kwargs.pop("method", "auto")
        if params is None:
            params = get_params(
                names,
                obj=self,
                has_axis=grid.axis.size,
                basis=kwargs.get("basis", "rpz"),
            )
        if profiles is None:
            profiles = get_profiles(
                names, obj=self, grid=grid, basis=kwargs.get("basis", "rpz")
            )
        if transforms is None:
            transforms = get_transforms(
                names,
                obj=self,
                grid=grid,
                method=method,
                **kwargs,
            )
        if data is None:
            data = {}

        p = _parse_parameterization(self)
        deps = set(
            get_data_deps(names, obj=p, has_axis=grid.axis.size, data=data) + names
        )

        def need_src(name):
            # Need to compute these on grid that is paired to the source grid, since
            # the compute logic assume input data is evaluated on those coordinates.
            # We exclude these from the depXdx sets below since the grids we will
            # use to compute those dependencies are coordinate-blind.
            # Example, "fieldline length" has coordinates="r", but requires computing
            # on field line following source grid.
            return bool(data_index[p][name]["source_grid_requirement"])

        # Need to call _grow_seeds so that e.g. "max(fieldline length)" which does not
        # need a source grid to evaluate, still computes "fieldline length"
        # on a grid whose source grid follows field lines.
        # Maybe this can help explain:
        # https://github.com/PlasmaControl/DESC/pull/1024#discussion_r1664918897.
        need_src_deps = _grow_seeds(p, set(filter(need_src, deps)), deps)

        dep0d = {
            dep for dep in deps if is_0d_vol_grid(dep, p) and dep not in need_src_deps
        }
        deps_after_0d = set(
            get_data_deps(
                names, obj=p, has_axis=grid.axis.size, data=data.keys() | dep0d
            )
            + names
        )
        dep1dr = {
            dep
            for dep in deps_after_0d
            if is_1dr_rad_grid(dep, p) and dep not in need_src_deps
        }
        deps_after_0d_1dr = set(
            get_data_deps(
                names, obj=p, has_axis=grid.axis.size, data=data.keys() | dep0d | dep1dr
            )
            + names
        )
        dep1dz = {
            dep
            for dep in deps_after_0d_1dr
            if is_1dz_tor_grid(dep, p) and dep not in need_src_deps
            # These don't need a special grid, since the transforms are always
            # built on the (rho, theta, zeta) coordinate grid.
            and dep not in ["phi", "zeta"]
        }

        # Whether we need to calculate any dependencies on a special grid.
        calc0d = bool(dep0d)
        calc1dr = bool(dep1dr)
        calc1dz = bool(dep1dz)
        # If the grid samples the full volume, then it is sufficient.
        if grid.L >= self.L_grid and grid.M >= self.M_grid and grid.N >= self.N_grid:
            if isinstance(grid, QuadratureGrid):
                calc0d = calc1dr = grid.N * grid.NFP < self.N_grid * self.NFP
                calc1dz = False
            if isinstance(grid, LinearGrid):
                calc1dr = grid.N * grid.NFP < self.N_grid * self.NFP
                calc1dz = False
        else:
            # Warn if best way to compute accurately is increasing resolution.
            for dep in deps:
                req = data_index[p][dep]["resolution_requirement"]
                msg = lambda direction: (
                    f"Dependency {dep} may require more {direction}"
                    " resolution to compute accurately."
                )
                warnif(
                    # if need more radial resolution
                    "r" in req and grid.L < self.L_grid
                    # and won't override grid to one with more radial resolution
                    and not (
                        override_grid
                        and (is_1dz_tor_grid(dep, p) or is_0d_vol_grid(dep, p))
                    ),
                    ResolutionWarning,
                    msg("radial") + f" got L_grid={grid.L} < {self._L_grid}.",
                )
                warnif(
                    # if need more poloidal resolution
                    "t" in req and grid.M < self.M_grid
                    # and won't override grid to one with more poloidal resolution
                    and not (
                        override_grid
                        and (
                            is_1dr_rad_grid(dep, p)
                            or is_1dz_tor_grid(dep, p)
                            or is_0d_vol_grid(dep, p)
                        )
                    ),
                    ResolutionWarning,
                    msg("poloidal") + f" got M_grid={grid.M} < {self._M_grid}.",
                )
                warnif(
                    # if need more toroidal resolution
                    "z" in req and (grid.N * grid.NFP < self.N_grid * self.NFP)
                    # and won't override grid to one with more toroidal resolution
                    and not (
                        override_grid
                        and (is_1dr_rad_grid(dep, p) or is_0d_vol_grid(dep, p))
                    ),
                    ResolutionWarning,
                    msg("toroidal") + f" got N_grid*grid.NFP={grid.N}*{grid.NFP} "
                    f"< {self._N_grid}*{self.NFP}.",
                )

        # Now compute dependencies on the proper grids, passing in any available
        # seed data which is already computed and interpolatable.
        # There isn't a single non-repeating order for computing that ensures the
        # dependencies of the dependencies are computed on the proper grid. However,
        # 0d -> 1dr -> 1dz -> rest covers most cases. In cases where it
        # doesn't, the expectation is that developer registers the compute function
        # with a resolution requirement or the user precomputes it.

        if calc0d and override_grid:
            grid0d = QuadratureGrid(self.L_grid, self.M_grid, self.N_grid, self.NFP)
            data0d_seed = {key: data[key] for key in data if is_0d_vol_grid(key, p)}
            data0d = compute_fun(
                self,
                list(dep0d),
                params=params,
                transforms=get_transforms(
                    dep0d,
                    obj=self,
                    grid=grid0d,
                    method=method,
                    **kwargs,
                ),
                profiles=get_profiles(
                    dep0d, obj=self, grid=grid0d, basis=kwargs.get("basis", "rpz")
                ),
                # If a dependency of something is already computed, use it
                # instead of recomputing it on a potentially bad grid.
                data=data0d_seed,
                **kwargs,
            )
            # These should all be 0d quantities so don't need to compress/expand.
            data0d = {
                key: data0d[key] for key in data0d if key in dep0d and key not in data
            }
            data.update(data0d)

        if (calc1dr or calc1dz) and override_grid:
            data0d_seed = {key: data[key] for key in data if is_0d_vol_grid(key, p)}
        else:
            data0d_seed = {}
        if calc1dr and override_grid:
            grid1dr = LinearGrid(
                rho=grid.compress(grid.nodes[:, 0], surface_label="rho"),
                M=self.M_grid,
                N=self.N_grid,
                NFP=self.NFP,
                sym=self.sym
                and all(
                    data_index[p][dep]["grid_requirement"].get("sym", True)
                    # TODO (#1206)
                    and not data_index[p][dep]["grid_requirement"].get(
                        "can_fft2", False
                    )
                    for dep in dep1dr
                ),
            )
            data1dr_seed = {
                key: grid1dr.copy_data_from_other(data[key], grid, surface_label="rho")
                for key in data
                if is_1dr_rad_grid(key, p)
            }
            data1dr = compute_fun(
                self,
                list(dep1dr),
                params=params,
                transforms=get_transforms(
                    dep1dr,
                    obj=self,
                    grid=grid1dr,
                    method=method,
                    **kwargs,
                ),
                profiles=get_profiles(
                    dep1dr, obj=self, grid=grid1dr, basis=kwargs.get("basis", "rpz")
                ),
                # If a dependency of something is already computed, use it
                # instead of recomputing it on a potentially bad grid.
                data=data1dr_seed | data0d_seed,
                **kwargs,
            )
            # Need to make this data broadcast with the data on the original grid.
            data1dr = {
                key: grid.copy_data_from_other(
                    data1dr[key], grid1dr, surface_label="rho"
                )
                for key in data1dr
                if key in dep1dr and key not in data
            }
            data.update(data1dr)

        if calc1dz and override_grid:
            grid1dz = LinearGrid(
                zeta=grid.compress(grid.nodes[:, 2], surface_label="zeta"),
                L=self.L_grid,
                M=self.M_grid,
                NFP=grid.NFP,  # ex: self.NFP>1 but grid.NFP=1 for plot_3d
                sym=self.sym
                and all(
                    data_index[p][dep]["grid_requirement"].get("sym", True)
                    # TODO (#1206)
                    and not data_index[p][dep]["grid_requirement"].get(
                        "can_fft2", False
                    )
                    for dep in dep1dz
                ),
            )
            data1dz_seed = {
                key: grid1dz.copy_data_from_other(data[key], grid, surface_label="zeta")
                for key in data
                if is_1dz_tor_grid(key, p)
            }
            data1dz = compute_fun(
                self,
                list(dep1dz),
                params=params,
                transforms=get_transforms(
                    dep1dz,
                    obj=self,
                    grid=grid1dz,
                    method=method,
                    **kwargs,
                ),
                profiles=get_profiles(
                    dep1dz, obj=self, grid=grid1dz, basis=kwargs.get("basis", "rpz")
                ),
                # If a dependency of something is already computed, use it
                # instead of recomputing it on a potentially bad grid.
                data=data1dz_seed | data0d_seed,
                **kwargs,
            )
            # Need to make this data broadcast with the data on the original grid.
            data1dz = {
                key: grid.copy_data_from_other(
                    data1dz[key], grid1dz, surface_label="zeta"
                )
                for key in data1dz
                if key in dep1dz and key not in data
            }
            data.update(data1dz)

        data = compute_fun(
            self,
            names,
            params=params,
            transforms=transforms,
            profiles=profiles,
            data=data,
            **kwargs,
        )
        return data

    def map_coordinates(
        self,
        coords,
        inbasis,
        outbasis=("rho", "theta", "zeta"),
        guess=None,
        params=None,
        period=(np.inf, np.inf, np.inf),
        tol=1e-6,
        maxiter=30,
        full_output=False,
        **kwargs,
    ):
        """Transform coordinates given in ``inbasis`` to ``outbasis``.

        Solves for the computational coordinates that correspond to ``inbasis``,
        then evaluates ``outbasis`` at those locations.

        Performance can often improve significantly given a reasonable initial guess.

        Parameters
        ----------
        coords : ndarray
            Shape (k, 3).
            2D array of input coordinates. Each row is a different point in space.
        inbasis, outbasis : tuple of str
            Labels for input and output coordinates, e.g. ("R", "phi", "Z") or
            ("rho", "alpha", "zeta") or any combination thereof. Labels should be the
            same as the compute function data key.
        guess : jnp.ndarray
            Shape (k, 3).
            Initial guess for the computational coordinates ['rho', 'theta', 'zeta']
            corresponding to ``coords`` in ``inbasis``. If not given, then heuristics
            based on ``inbasis`` or a nearest neighbor search on a grid may be used.
            In general, this must be given to be compatible with JIT.
        params : dict
            Values of equilibrium parameters to use, e.g. ``eq.params_dict``.
        period : tuple of float
            Assumed periodicity for each quantity in ``inbasis``.
            Use ``np.inf`` to denote no periodicity.
            Default is no periodicity.
        tol : float
            Stopping tolerance.
        maxiter : int
            Maximum number of Newton iterations.
        full_output : bool, optional
            If True, also return a tuple where the first element is the residual from
            the root finding and the second is the number of iterations. The
            residual identifies failed inversions, which are returned as computed
            (see Returns).
        kwargs : dict, optional
            Additional keyword arguments to pass to ``root`` such as ``maxiter_ls``,
            ``alpha``.

        Returns
        -------
        out : jnp.ndarray
            Shape (k, 3).
            Coordinates mapped from ``inbasis`` to ``outbasis``. If the inversion fails
            to converge, the output is still evaluated at the final solver iterate;
            failed results are not automatically replaced with NaN. Use
            ``full_output=True`` to obtain the residual for each point and reject
            results with a non-finite residual or a residual greater than ``tol``.
        info : tuple
            2 element tuple containing residuals and number of iterations
            for each point. Only returned if ``full_output`` is True.

        """
        return map_coordinates(
            self,
            coords,
            inbasis,
            outbasis,
            guess,
            params,
            period,
            tol,
            maxiter,
            full_output,
            **kwargs,
        )

    def _get_rtz_grid(
        self,
        radial,
        poloidal,
        toroidal,
        coordinates,
        period=(np.inf, np.inf, np.inf),
        jitable=True,
        **kwargs,
    ):
        """Return DESC grid in (rho, theta, zeta) coordinates from given coordinates.

        Create a tensor-product grid from the given coordinates, and return the same
        grid in DESC coordinates.

        Parameters
        ----------
        radial : ndarray
            Sorted unique radial coordinates.
        poloidal : ndarray
            Sorted unique poloidal coordinates.
        toroidal : ndarray
            Sorted unique toroidal coordinates.
        coordinates : str
            Input coordinates that are specified by the arguments, respectively.
            raz : rho, alpha, zeta
            rvp : rho, theta_PEST, phi
            rtz : rho, theta, zeta
        period : tuple of float
            Assumed periodicity of the given coordinates.
            Use ``np.inf`` to denote no periodicity.
        jitable : bool, optional
            If false the returned grid has additional attributes.
            Required to be false to retain nodes at magnetic axis.

        Returns
        -------
        desc_grid : Grid
            DESC coordinate grid for the given coordinates.

        """
        return get_rtz_grid(
            self, radial, poloidal, toroidal, coordinates, period, jitable, **kwargs
        )

    @staticmethod
    def _map_poloidal_coordinates(
        iota,
        poloidal,
        zeta,
        L_lmn,
        lmbda,
        varepsilon=None,
        inbasis="alpha",
        outbasis="theta",
        guess=None,
        *,
        tol=1e-6,
        maxiter=30,
        **kwargs,
    ):
        return _map_poloidal_coordinates(
            iota,
            poloidal,
            zeta,
            L_lmn,
            lmbda,
            varepsilon,
            inbasis,
            outbasis,
            guess,
            tol=tol,
            maxiter=maxiter,
            **kwargs,
        )

    def _compute_iota_under_jit(self, rho, params=None, profiles=None, **kwargs):
        """Compute rotational transform in JITable manner.

        Parameters
        ----------
        rho : jnp.ndarray
            Surface to compute rotational transform.
        params : dict[str,jnp.ndarray]
            Parameters from the equilibrium, such as R_lmn, Z_lmn, i_l, p_l, etc
            Defaults to ``eq.params_dict``.
        profiles
            Optional profiles.

        Returns
        -------
        iota : jnp.ndarray
            Shape (len(rho), ).

        """
        setdefault(params, self.params_dict)
        if profiles is None:
            profiles = get_profiles("iota", self)
        if profiles["iota"] is None:
            iota_profile = self.get_profile(["iota", "iota_r"], params=params, **kwargs)
        else:
            iota_profile = profiles["iota"]

        if jnp.ndim(rho) < 2:
            zero = jnp.zeros_like(rho)
            rho = jnp.column_stack([rho, zero, zero])
        return iota_profile.compute(Grid(rho, jitable=True))

    @execute_on_cpu
    def is_nested(self, grid=None, R_lmn=None, Z_lmn=None, L_lmn=None, msg=None):
        """Check that an equilibrium has properly nested flux surfaces in a plane.

        Does so by checking coordinate Jacobian (sqrt(g)) sign.
        If coordinate Jacobian switches sign somewhere in the volume, this
        indicates that it is zero at some point, meaning surfaces are touching and
        the equilibrium is not nested.

        NOTE: If grid resolution used is too low, or the solution is just barely
        unnested, this function may fail to return the correct answer.

        Parameters
        ----------
        grid  :  Grid, optional
            Grid on which to evaluate the coordinate Jacobian and check for the sign.
            (Default to QuadratureGrid with eq's current grid resolutions)
        R_lmn, Z_lmn, L_lmn : ndarray, optional
            spectral coefficients for R, Z, lambda. Defaults to eq.R_lmn, eq.Z_lmn
        msg : {None, "auto", "manual"}
            Warning to throw if unnested.

        Returns
        -------
        is_nested : bool
            whether the surfaces are nested

        """
        return is_nested(self, grid, R_lmn, Z_lmn, L_lmn, msg)

    def to_sfl(
        self,
        L=None,
        M=None,
        N=None,
        L_grid=None,
        M_grid=None,
        N_grid=None,
        rcond=None,
        copy=False,
        tol=1e-9,
        maxiter=30,
    ):
        """Transform this equilibrium to use straight field line PEST coordinates.

        Uses a least squares fit to find FourierZernike coefficients of R, Z, Rb, Zb
        with respect to the straight field line coordinates, rather than the boundary
        coordinates. The new lambda value will be zero.

        The flux surfaces of the returned equilibrium usually differ from the original
        by 1% when the default resolution parameters are used.

        Parameters
        ----------
        L : int, optional
            Radial resolution to use for SFL equilibrium.
            Default is ``3*eq.L``.
        M : int, optional
            Poloidal resolution to use for SFL equilibrium.
            Default is ``4*eq.M``.
        N : int, optional
            toroidal resolution to use for SFL equilibrium.
            Default is ``3*eq.N``.
        L_grid : int, optional
            Radial grid resolution to use for fit to Zernike series.
            Default is ``1.5*L``.
        M_grid : int, optional
            Poloidal grid resolution to use for fit to Zernike series.
            Default is ``1.5*M``.
        N_grid : int, optional
            Toroidal grid resolution to use for fit to Fourier series.
            Default is ``N``.
        rcond : float, optional
            Cutoff for small singular values in the least squares fit.
        copy : bool, optional
            Whether to update the existing equilibrium or make a copy (Default).
        tol : float
            Tolerance for coordinate mapping.
            Default is ``1e-9``.
        maxiter : int
            Maximum number of Newton iterations.

        Returns
        -------
        eq_PEST : Equilibrium
            Equilibrium transformed to a straight field line coordinate representation.

        """
        return to_sfl(
            self, L, M, N, L_grid, M_grid, N_grid, rcond, copy, tol=tol, maxiter=maxiter
        )

    @property
    def surface(self) -> FourierRZToroidalSurface:
        """Surface: Geometric surface defining boundary conditions."""
        return self._surface

    @surface.setter
    def surface(self, new):
        assert isinstance(
            new, FourierRZToroidalSurface
        ), f"surface should be of type FourierRZToroidalSurface or subclass, got {new}"
        assert (
            self.sym == new.sym
        ), "Surface and Equilibrium must have the same symmetry"
        assert self.NFP == new.NFP, "Surface and Equilibrium must have the same NFP"
        new.change_resolution(self.L, self.M, self.N)
        self._surface = new

    @property
    def axis(self) -> FourierRZCurve:
        """Curve: object representing the magnetic axis."""
        return self._axis

    @axis.setter
    def axis(self, new):
        assert isinstance(
            new, FourierRZCurve
        ), f"axis should be of type FourierRZCurve or a subclass, got {new}"
        assert self.sym == new.sym, "Axis and Equilibrium must have the same symmetry"
        assert self.NFP == new.NFP, "Axis and Equilibrium must have the same NFP"
        new.change_resolution(self.N)
        self._axis = new

    @property
    def spectral_indexing(self):
        """str: Type of indexing used for the spectral basis."""
        return self._spectral_indexing

    @property
    def sym(self):
        """bool: Whether this equilibrium is stellarator symmetric."""
        return self._sym

    @property
    def bdry_mode(self):
        """str: Method for specifying boundary condition."""
        return self._bdry_mode

    @optimizable_parameter
    @property
    def Psi(self):
        """float: Total toroidal flux within the last closed flux surface in Webers."""
        return self._Psi

    @Psi.setter
    def Psi(self, Psi):
        self._Psi = jnp.float64(float(np.squeeze(Psi)))

    @property
    def NFP(self):
        """int: Number of (toroidal) field periods."""
        return self._NFP

    @property
    def L(self):
        """int: Maximum radial mode number."""
        return self._L

    @property
    def M(self):
        """int: Maximum poloidal fourier mode number."""
        return self._M

    @property
    def N(self):
        """int: Maximum toroidal fourier mode number."""
        return self._N

    @optimizable_parameter
    @property
    def R_lmn(self):
        """ndarray: Spectral coefficients of R."""
        return self._R_lmn

    @R_lmn.setter
    def R_lmn(self, R_lmn):
        R_lmn = jnp.atleast_1d(jnp.asarray(R_lmn))
        errorif(
            R_lmn.size != self._R_lmn.size,
            ValueError,
            "R_lmn should have the same size as R_basis, "
            + f"got {len(R_lmn)} for basis with {self.R_basis.num_modes} modes",
        )
        self._R_lmn = R_lmn

    @optimizable_parameter
    @property
    def Z_lmn(self):
        """ndarray: Spectral coefficients of Z."""
        return self._Z_lmn

    @Z_lmn.setter
    def Z_lmn(self, Z_lmn):
        Z_lmn = jnp.atleast_1d(jnp.asarray(Z_lmn))
        errorif(
            Z_lmn.size != self._Z_lmn.size,
            ValueError,
            "Z_lmn should have the same size as Z_basis, "
            + f"got {len(Z_lmn)} for basis with {self.Z_basis.num_modes} modes",
        )
        self._Z_lmn = Z_lmn

    @optimizable_parameter
    @property
    def L_lmn(self):
        """ndarray: Spectral coefficients of lambda."""
        return self._L_lmn

    @L_lmn.setter
    def L_lmn(self, L_lmn):
        L_lmn = jnp.atleast_1d(jnp.asarray(L_lmn))
        errorif(
            L_lmn.size != self._L_lmn.size,
            ValueError,
            "L_lmn should have the same size as L_basis, "
            + f"got {len(L_lmn)} for basis with {self.L_basis.num_modes} modes",
        )
        self._L_lmn = L_lmn

    @optimizable_parameter
    @property
    def Rb_lmn(self):
        """ndarray: Spectral coefficients of R at the boundary."""
        return self.surface.R_lmn

    @Rb_lmn.setter
    def Rb_lmn(self, Rb_lmn):
        self.surface.R_lmn = Rb_lmn

    @optimizable_parameter
    @property
    def Zb_lmn(self):
        """ndarray: Spectral coefficients of Z at the boundary."""
        return self.surface.Z_lmn

    @Zb_lmn.setter
    def Zb_lmn(self, Zb_lmn):
        self.surface.Z_lmn = Zb_lmn

    @optimizable_parameter
    @property
    def I(self):  # noqa: E743
        """float: Net toroidal current on the sheet current at the LCFS."""
        return self.surface.I if hasattr(self.surface, "I") else np.empty(0)

    @I.setter
    def I(self, new):  # noqa: E743
        errorif(
            not hasattr(self.surface, "I"),
            ValueError,
            "Attempt to set I on an equilibrium without sheet current",
        )
        self.surface.I = new

    @optimizable_parameter
    @property
    def G(self):
        """float: Net poloidal current on the sheet current at the LCFS."""
        return self.surface.G if hasattr(self.surface, "G") else np.empty(0)

    @G.setter
    def G(self, new):
        errorif(
            not hasattr(self.surface, "G"),
            ValueError,
            "Attempt to set G on an equilibrium without sheet current",
        )
        self.surface.G = new

    @optimizable_parameter
    @property
    def Phi_mn(self):
        """ndarray: coeffs of single-valued part of surface current potential."""
        return self.surface.Phi_mn if hasattr(self.surface, "Phi_mn") else np.empty(0)

    @Phi_mn.setter
    def Phi_mn(self, new):
        errorif(
            not hasattr(self.surface, "Phi_mn"),
            ValueError,
            "Attempt to set Phi_mn on an equilibrium without sheet current",
        )
        self.surface.Phi_mn = new

    @optimizable_parameter
    @property
    def Ra_n(self):
        """ndarray: R coefficients for axis Fourier series."""
        return self.axis.R_n

    @Ra_n.setter
    def Ra_n(self, Ra_n):
        self.axis.R_n = Ra_n

    @optimizable_parameter
    @property
    def Za_n(self):
        """ndarray: Z coefficients for axis Fourier series."""
        return self.axis.Z_n

    @Za_n.setter
    def Za_n(self, Za_n):
        self.axis.Z_n = Za_n

    @property
    def pressure(self) -> _Profile:
        """Profile: Pressure (Pa) profile."""
        return self._pressure

    @pressure.setter
    def pressure(self, new):
        self._pressure = parse_profile(new, "pressure")
        self._pressure = ensure_consistent_profile_eq_resolution(
            self._pressure, self, name="pressure"
        )
        has_kinetic = any(
            [getattr(self, name, None) is not None for name in _kinetic_profile_names]
        )  # don't warn if pressure is being set to None
        warnif(
            has_kinetic and new is not None,
            UserWarning,
            "Pressure profile is being assigned to an "
            "equilibrium which already has at least one kinetic profile assigned to"
            " it. The default is to use the equilibrium's assigned pressure profile"
            " for all computations. It is recommended to remove the unneeded "
            "profile(s) to avoid unexpected behavior, by setting them to None",
        )

    @optimizable_parameter
    @property
    def p_l(self):
        """ndarray: Coefficients of pressure profile."""
        return np.empty(0) if self.pressure is None else self.pressure.params

    @p_l.setter
    def p_l(self, p_l):
        errorif(
            self.pressure is None,
            ValueError,
            "Attempt to set pressure on an equilibrium with fixed kinetic profiles",
        )
        self.pressure.params = p_l

    @property
    def anisotropy(self) -> _Profile:
        """Profile: Anisotropy profile."""
        return self._anisotropy

    @anisotropy.setter
    def anisotropy(self, new):
        self._anisotropy = parse_profile(new, "anisotropy")

    @optimizable_parameter
    @property
    def a_lmn(self):
        """ndarray: Coefficients of anisotropy profile."""
        return np.empty(0) if self.anisotropy is None else self.anisotropy.params

    @a_lmn.setter
    def a_lmn(self, a_lmn):
        errorif(
            self.anisotropy is None,
            ValueError,
            "Attempt to set anisotropy on an equilibrium without anisotropy profile",
        )
        self.anisotropy.params = a_lmn

    @property
    def electron_temperature(self) -> _Profile:
        """Profile: Electron temperature (eV) profile."""
        return self._electron_temperature

    @electron_temperature.setter
    def electron_temperature(self, new):
        self._electron_temperature = parse_profile(new, "electron temperature")
        self._electron_temperature = ensure_consistent_profile_eq_resolution(
            self._electron_temperature, self, name="electron temperature"
        )

        warnif(
            self._pressure is not None,
            UserWarning,
            "Electron temperature profile is being assigned to an "
            "equilibrium which already has an existing pressure profile. The default "
            "is to use the equilibrium's assigned pressure profile for all"
            " computations. It is recommended to remove the unneeded profile(s) "
            "to avoid unexpected behavior, by setting them to None.",
        )

    @optimizable_parameter
    @property
    def Te_l(self):
        """ndarray: Coefficients of electron temperature profile."""
        return (
            np.empty(0)
            if self.electron_temperature is None
            else self.electron_temperature.params
        )

    @Te_l.setter
    def Te_l(self, Te_l):
        errorif(
            self.electron_temperature is None,
            ValueError,
            "Attempt to set electron temperature on an equilibrium with fixed pressure",
        )
        self.electron_temperature.params = Te_l

    @property
    def electron_density(self) -> _Profile:
        """Profile: Electron density (m^-3) profile."""
        return self._electron_density

    @electron_density.setter
    def electron_density(self, new):
        self._electron_density = parse_profile(new, "electron density")
        self._electron_density = ensure_consistent_profile_eq_resolution(
            self._electron_density, self, name="electron density"
        )

        warnif(
            self._pressure is not None,
            UserWarning,
            "Electron density profile is being assigned to an "
            "equilibrium which already has an existing pressure profile. The default "
            "is to use the equilibrium's assigned pressure profile for all"
            " computations. It is recommended to remove the unneeded profile(s) "
            "to avoid unexpected behavior, by setting them to None.",
        )

    @optimizable_parameter
    @property
    def ne_l(self):
        """ndarray: Coefficients of electron density profile."""
        return (
            np.empty(0)
            if self.electron_density is None
            else self.electron_density.params
        )

    @ne_l.setter
    def ne_l(self, ne_l):
        errorif(
            self.electron_density is None,
            ValueError,
            "Attempt to set electron density on an equilibrium with fixed pressure",
        )
        self.electron_density.params = ne_l

    @property
    def ion_temperature(self) -> _Profile:
        """Profile: ion temperature (eV) profile."""
        return self._ion_temperature

    @ion_temperature.setter
    def ion_temperature(self, new):
        self._ion_temperature = parse_profile(new, "ion temperature")
        self._ion_temperature = ensure_consistent_profile_eq_resolution(
            self._ion_temperature, self, name="ion temperature"
        )
        warnif(
            self._pressure is not None,
            UserWarning,
            "Ion density profile is being assigned to an "
            "equilibrium which already has an existing pressure profile. The default "
            "is to use the equilibrium's assigned pressure profile for all"
            " computations. It is recommended to remove the unneeded profile(s) "
            "to avoid unexpected behavior, by setting them to None.",
        )

    @optimizable_parameter
    @property
    def Ti_l(self):
        """ndarray: Coefficients of ion temperature profile."""
        return (
            np.empty(0) if self.ion_temperature is None else self.ion_temperature.params
        )

    @Ti_l.setter
    def Ti_l(self, Ti_l):
        errorif(
            self.ion_temperature is None,
            ValueError,
            "Attempt to set ion temperature on an equilibrium with fixed pressure",
        )
        self.ion_temperature.params = Ti_l

    @property
    def ion_density(self):
        """Profile: Ion density (m^-3) profile."""
        return self._ion_density

    @ion_density.setter
    def ion_density(self, new):
        self._ion_density = parse_profile(new, "ion density")
        self._ion_density = ensure_consistent_profile_eq_resolution(
            self._ion_density, self, name="ion density"
        )

        warnif(
            self._pressure is not None,
            UserWarning,
            "Ion density profile is being assigned to an "
            "equilibrium which already has an existing pressure profile. The default "
            "is to use the equilibrium's assigned pressure profile for all"
            " computations. It is recommended to remove the unneeded profile(s) "
            "to avoid unexpected behavior, by setting them to None.",
        )

    @optimizable_parameter
    @property
    def ni_l(self):
        """ndarray: Coefficients of ion density profile."""
        return np.empty(0) if self.ion_density is None else self.ion_density.params

    @ni_l.setter
    def ni_l(self, ni_l):
        errorif(
            self.ion_density is None,
            ValueError,
            "Attempt to set ion density on an equilibrium with fixed pressure",
        )
        self.ion_density.params = ni_l

    @property
    def atomic_number(self):
        """Profile: Effective atomic number (Z_eff) profile."""
        return self._atomic_number

    @atomic_number.setter
    def atomic_number(self, new):
        self._atomic_number = parse_profile(new, "atomic number")
        self._atomic_number = ensure_consistent_profile_eq_resolution(
            self._atomic_number, self, name="atomic number"
        )

        warnif(
            self._pressure is not None,
            UserWarning,
            "Atomic number profile is being assigned to an "
            "equilibrium which already has an existing pressure profile. The default "
            "is to use the equilibrium's assigned pressure profile for all"
            " computations. It is recommended to remove the unneeded profile(s) "
            "to avoid unexpected behavior, by setting them to None.",
        )

    @optimizable_parameter
    @property
    def Zeff_l(self):
        """ndarray: Coefficients of effective atomic number profile."""
        return np.empty(0) if self.atomic_number is None else self.atomic_number.params

    @Zeff_l.setter
    def Zeff_l(self, Zeff_l):
        errorif(
            self.atomic_number is None,
            ValueError,
            "Attempt to set atomic number on an equilibrium with fixed pressure",
        )
        self.atomic_number.params = Zeff_l

    @property
    def iota(self) -> _Profile:
        """Profile: Rotational transform (iota) profile."""
        return self._iota

    @iota.setter
    def iota(self, new):
        self._iota = parse_profile(new, "iota")
        self._iota = ensure_consistent_profile_eq_resolution(
            self._iota, self, name="iota"
        )
        if self.iota is None:
            return
        warnif(
            self.current is not None,
            UserWarning,
            "Setting rotational transform profile on an equilibrium "
            + "with fixed toroidal current, removing existing toroidal"
            " current profile.",
        )
        self._current = None

    @optimizable_parameter
    @property
    def i_l(self):
        """ndarray: Coefficients of iota profile."""
        return np.empty(0) if self.iota is None else self.iota.params

    @i_l.setter
    def i_l(self, i_l):
        errorif(
            self.iota is None,
            ValueError,
            "Attempt to set parameters of rotational transform on an equilibrium"
            + "with fixed toroidal current",
        )
        self.iota.params = i_l

    @property
    def current(self) -> _Profile:
        """Profile: Toroidal current profile (I)."""
        return self._current

    @current.setter
    def current(self, new):
        self._current = parse_profile(new, "current")
        self._current = ensure_consistent_profile_eq_resolution(
            self._current, self, name="current"
        )
        if self.current is None:
            return
        warnif(
            self.iota is not None,
            UserWarning,
            "Setting toroidal current profile on an equilibrium "
            + "with fixed rotational transform, removing existing rotational"
            " transform profile.",
        )
        self._iota = None
        axis_current = np.squeeze(self.current(0.0))
        warnif(
            np.abs(axis_current) > 1e-8,
            UserWarning,
            f"Current on axis is nonzero, got {axis_current:.3e} Amps",
        )

    @optimizable_parameter
    @property
    def c_l(self):
        """ndarray: Coefficients of current profile."""
        return np.empty(0) if self.current is None else self.current.params

    @c_l.setter
    def c_l(self, c_l):
        errorif(
            self.current is None,
            ValueError,
            "Attempt to set parameters of toroidal current on an equilibrium with "
            + "fixed rotational transform",
        )
        self.current.params = c_l
        axis_current = np.squeeze(self.current(0.0))
        warnif(
            np.abs(axis_current) > 1e-8,
            UserWarning,
            f"Current on axis is nonzero, got {axis_current:.3e} Amps",
        )

    @property
    def R_basis(self):
        """FourierZernikeBasis: Spectral basis for R."""
        return self._R_basis

    @property
    def Z_basis(self):
        """FourierZernikeBasis: Spectral basis for Z."""
        return self._Z_basis

    @property
    def L_basis(self):
        """FourierZernikeBasis: Spectral basis for lambda."""
        return self._L_basis

    @property
    def L_grid(self):
        """int: Radial resolution of grid in real space."""
        return self._L_grid

    @L_grid.setter
    def L_grid(self, L_grid):
        if self.L_grid != L_grid:
            self._L_grid = L_grid

    @property
    def M_grid(self):
        """int: Poloidal resolution of grid in real space."""
        return self._M_grid

    @M_grid.setter
    def M_grid(self, M_grid):
        if self.M_grid != M_grid:
            self._M_grid = M_grid

    @property
    def N_grid(self):
        """int: Toroidal resolution of grid in real space."""
        return self._N_grid

    @N_grid.setter
    def N_grid(self, N_grid):
        if self.N_grid != N_grid:
            self._N_grid = N_grid

    @property
    def resolution(self):
        """dict: Spectral and real space resolution parameters of the Equilibrium."""
        return {
            "L": self.L,
            "M": self.M,
            "N": self.N,
            "L_grid": self.L_grid,
            "M_grid": self.M_grid,
            "N_grid": self.N_grid,
        }

    def resolution_summary(self):
        """Print a summary of the spectral and real space resolution."""
        print("Spectral indexing: {}".format(self.spectral_indexing))
        print("Spectral resolution (L,M,N)=({},{},{})".format(self.L, self.M, self.N))
        print(
            "Node resolution (L,M,N)=({},{},{})".format(
                self.L_grid, self.M_grid, self.N_grid
            )
        )

    @classmethod
    def from_near_axis(
        cls,
        na_eq,
        r=0.1,
        L=None,
        M=8,
        N=None,
        ntheta=None,
        spectral_indexing="ansi",
        w=2,
    ):
        """Initialize an Equilibrium from a near-axis solution.

        Parameters
        ----------
        na_eq : Qsc or Qic
            Near-axis solution generated by pyQSC or pyQIC.
        r : float
            Radius of the desired boundary surface (in meters).
        L : int (optional)
            Radial resolution. Default 2*M for ``spectral_indexing=='fringe'``, else M
        M : int (optional)
            Poloidal resolution. Default is 8
        N : int (optional)
            Toroidal resolution. Default is M.
            If N=np.inf, the max resolution provided by na_eq.nphi is used.
        ntheta : int, optional
            Number of poloidal grid points used in the conversion. Default 2*M+1
        spectral_indexing : str (optional)
            Type of Zernike indexing scheme to use. Default ``'ansi'``
        w : float
            Weight exponent for fit. Surfaces are fit using a weighted least squares
            using weight = 1/rho**w, so that points near axis are captured more
            accurately.

        Returns
        -------
        eq : Equilibrium
            Equilibrium approximation of the near-axis solution.

        """
        try:
            # default resolution parameters
            if L is None:
                if spectral_indexing == "ansi":
                    L = M
                elif spectral_indexing == "fringe":
                    L = 2 * M
            if N is None:
                N = M
            if N == np.inf:
                N = int((na_eq.nphi - 1) / 2)

            if ntheta is None:
                ntheta = 2 * M + 1

            inputs = {
                "Psi": np.pi * r**2 * na_eq.Bbar,
                "NFP": na_eq.nfp,
                "L": L,
                "M": M,
                "N": N,
                "sym": not na_eq.lasym,
                "spectral_indexing": spectral_indexing,
                "pressure": np.array([[0, -na_eq.p2 * r**2], [2, na_eq.p2 * r**2]]),
                "iota": None,
                "current": np.array([[2, 2 * np.pi / mu_0 * na_eq.I2 * r**2]]),
                "axis": FourierRZCurve(
                    R_n=np.concatenate((np.flipud(na_eq.rs[1:]), na_eq.rc)),
                    Z_n=np.concatenate((np.flipud(na_eq.zs[1:]), na_eq.zc)),
                    NFP=na_eq.nfp,
                ),
                "surface": None,
            }
        except AttributeError as e:
            raise ValueError("Input must be a pyQSC or pyQIC solution.") from e

        rho, _ = special.js_roots(L, 2, 2)
        grid = LinearGrid(rho=rho, theta=ntheta, zeta=na_eq.phi, NFP=na_eq.nfp)
        basis_R = FourierZernikeBasis(
            L=L,
            M=M,
            N=N,
            NFP=na_eq.nfp,
            sym="cos" if not na_eq.lasym else False,
            spectral_indexing=spectral_indexing,
        )
        basis_Z = FourierZernikeBasis(
            L=L,
            M=M,
            N=N,
            NFP=na_eq.nfp,
            sym="sin" if not na_eq.lasym else False,
            spectral_indexing=spectral_indexing,
        )

        transform_R = Transform(grid, basis_R, method="direct1")
        transform_Z = Transform(grid, basis_Z, method="direct1")
        A_R = transform_R.matrices["direct1"][0][0][0]
        A_Z = transform_Z.matrices["direct1"][0][0][0]

        W = 1 / grid.nodes[:, 0].flatten() ** w
        A_R = A_R * W[:, None]
        A_Z = A_Z * W[:, None]
        A_L = A_Z  # can just reuse Z for L, works for both sym and asym cases

        rho = grid.nodes[grid.unique_rho_idx, 0]
        R_1D = np.zeros((grid.num_nodes,))
        Z_1D = np.zeros((grid.num_nodes,))
        L_1D = np.zeros((grid.num_nodes,))
        phi_cyl_ax = np.linspace(0, 2 * np.pi / na_eq.nfp, na_eq.nphi, endpoint=False)
        nu_B_ax = na_eq.nu_spline(phi_cyl_ax)
        phi_B = phi_cyl_ax + nu_B_ax
        for rho_i in rho:
            R_2D, Z_2D, phi0_2D = na_eq.Frenet_to_cylindrical(r * rho_i, ntheta)
            nu_B = phi_B - phi0_2D
            idx = np.nonzero(grid.nodes[:, 0] == rho_i)[0]
            R_1D[idx] = R_2D.flatten(order="F")
            Z_1D[idx] = Z_2D.flatten(order="F")
            L_1D[idx] = -nu_B.flatten(order="F") * na_eq.iota

        inputs["R_lmn"] = np.linalg.lstsq(A_R, R_1D * W, rcond=None)[0]
        inputs["Z_lmn"] = np.linalg.lstsq(A_Z, Z_1D * W, rcond=None)[0]
        inputs["L_lmn"] = np.linalg.lstsq(A_L, L_1D * W, rcond=None)[0]

        eq = Equilibrium(**inputs)
        eq.surface = eq.get_surface_at(rho=1)

        return eq

    @classmethod
    def from_input_file(cls, path, **kwargs):
        """Create an Equilibrium from information in a DESC or VMEC input file.

        Parameters
        ----------
        path : Path-like or str
            Path to DESC or VMEC input file.
        **kwargs : dict, optional
            keyword arguments to pass to the constructor of the
            Equilibrium being created.

        Returns
        -------
        Equilibrium : Equilibrium
            Equilibrium generated from the given input file.

        """
        path = os.path.expanduser(path)
        inputs = InputReader().parse_inputs(path)[-1]
        if (inputs["bdry_ratio"] is not None) and (inputs["bdry_ratio"] != 1):
            warnings.warn(
                "`bdry_ratio` is intended as an input for the continuation method."
                "`bdry_ratio`=1 uses the given surface modes as is, any other scalar "
                "value will scale the non-axisymmetric  modes by that value. The "
                "final value of `bdry_ratio` in the input file is "
                f"{inputs['bdry_ratio']}, this means the created Equilibrium won't "
                "have the given surface but a scaled version instead."
            )
        inputs["surface"][:, 1:3] = inputs["surface"][:, 1:3].astype(int)
        # remove the keys (pertaining to continuation and solver tols)
        # that an Equilibrium does not need
        unused_keys = [
            "pres_ratio",
            "bdry_ratio",
            "curr_ratio",
            "pert_order",
            "ftol",
            "xtol",
            "gtol",
            "maxiter",
            "objective",
            "optimizer",
            "bdry_mode",
            "output_path",
            "verbose",
        ]
        [inputs.pop(key, None) for key in unused_keys]
        inputs.update(kwargs)
        return cls(**inputs)

    def solve(
        self,
        objective="force",
        constraints=None,
        optimizer="lsq-exact",
        ftol=None,
        xtol=None,
        gtol=None,
        maxiter=None,
        x_scale="auto",
        options=None,
        verbose=1,
        copy=False,
    ):
        """Solve to find the equilibrium configuration.

        Parameters
        ----------
        objective : {"force", "forces", "energy"}
            Objective function to solve. Default = force balance on unified grid.
            ObjectiveFunction can also be passed.
        constraints : Tuple
            set of constraints to enforce. Default = fixed boundary/profiles
        optimizer : str or Optimizer (optional)
            optimizer to use
        ftol, xtol, gtol : float
            stopping tolerances. `None` will use defaults for given optimizer.
        maxiter : int
            Maximum number of solver steps.
        x_scale : array, list[dict | ``'ess'``], ``'ess'`` or ``'auto'``, optional
            Characteristic scale of each variable. Setting ``x_scale`` is equivalent
            to reformulating the problem in scaled variables ``xs = x / x_scale``.
            An alternative view is that the size of a trust region along jth
            dimension is proportional to ``x_scale[j]``. Improved convergence may
            be achieved by setting ``x_scale`` such that a step of a given size
            along any of the scaled variables has a similar effect on the cost
            function. Default is ``'auto'``, which iteratively updates the scale using
            the inverse norms of the columns of the Jacobian or Hessian matrix.
            If set to ``'ess'``, the scale is set using Exponential Spectral Scaling,
            this scaling is set with two parameters, ``ess_alpha`` and ``ess_order``
            which are passed through ``options``. ``ess_alpha`` is the decay rate of
            the scaling, and ``ess_order`` is the norm order for multi-index modes,
            which can be ``1``, ``2``, or ``np.inf``. If not provided in ``options``,
            the defaults are: ``ess_alpha=1.2``, ``ess_order=np.inf'`` and
            ``ess_min_value=1e-7`` (minimum allowed scale value). If an array, should
            be the same size as sum(thing.dim_x for thing in things). If a list, the
            list should have 1 element for each thing, and each element should either
            be ``'ess'`` to use exponential spectral scaling for that thing, or a dict
            with the same keys and dimensions as thing.params_dict to specify scales
            manually.
        options : dict
            Dictionary of additional options to pass to optimizer.
        verbose : int
            Level of output.
        copy : bool
            Whether to return the current equilibrium or a copy (leaving the original
            unchanged).

        Returns
        -------
        eq : Equilibrium
            Either this equilibrium or a copy, depending on "copy" argument.
        result : OptimizeResult
            The optimization result represented as a ``OptimizeResult`` object.
            Important attributes are: ``x`` the solution array, ``success`` a
            Boolean flag indicating if the optimizer exited successfully and
            ``message`` which describes the cause of the termination. See
            `OptimizeResult` for a description of other attributes.
            Additionally, stores the before and after values of the objectives
            and constraints in the ``Objective values`` key.

        """
        is_linear_proj = isinstance(objective, LinearConstraintProjection)
        if is_linear_proj and constraints is not None:
            raise ValueError(
                "If a LinearConstraintProjection is passed, "
                "no constraints should be passed."
            )
        if constraints is None and not is_linear_proj:
            constraints = get_fixed_boundary_constraints(eq=self)
        if not isinstance(objective, ObjectiveFunction):
            objective = get_equilibrium_objective(eq=self, mode=objective)
        if not isinstance(optimizer, Optimizer):
            optimizer = Optimizer(optimizer)
        if not isinstance(constraints, (list, tuple)) and not is_linear_proj:
            constraints = tuple([constraints])

        warnif(
            self.N > self.N_grid or self.M > self.M_grid or self.L > self.L_grid,
            msg="Equilibrium has one or more spectral resolutions "
            + "greater than the corresponding collocation grid resolution! "
            + "This is not recommended and may result in poor convergence. "
            + "Set grid resolutions to be higher, (i.e. eq.N_grid=2*eq.N) "
            + "to avoid this warning.",
        )
        errorif(
            self.bdry_mode == "poincare",
            NotImplementedError,
            "Solving equilibrium with poincare XS as BC is not supported yet "
            + "on master branch.",
        )

        things, result = optimizer.optimize(
            self,
            objective,
            constraints,
            ftol=ftol,
            xtol=xtol,
            gtol=gtol,
            x_scale=x_scale,
            verbose=verbose,
            maxiter=maxiter,
            options=options,
            copy=copy,
        )

        return things[0], result

    def optimize(
        self,
        objective,
        constraints,
        optimizer="proximal-lsq-exact",
        ftol=None,
        xtol=None,
        gtol=None,
        ctol=None,
        maxiter=None,
        x_scale="auto",
        options=None,
        verbose=1,
        copy=False,
    ):
        """Optimize an equilibrium for an objective.

        Parameters
        ----------
        objective : ObjectiveFunction
            Objective function to optimize.
        constraints : Objective or tuple of Objective
            Objective function representing the constraints to satisfy.
        optimizer : str or Optimizer (optional)
            optimizer to use
        ftol, xtol, gtol, ctol : float
            stopping tolerances. `None` will use defaults for given optimizer.
        maxiter : int
            Maximum number of solver steps.
        x_scale : array, list[dict | ``'ess'``], ``'ess'`` or ``'auto'``, optional
            Characteristic scale of each variable. Setting ``x_scale`` is equivalent
            to reformulating the problem in scaled variables ``xs = x / x_scale``.
            An alternative view is that the size of a trust region along jth
            dimension is proportional to ``x_scale[j]``. Improved convergence may
            be achieved by setting ``x_scale`` such that a step of a given size
            along any of the scaled variables has a similar effect on the cost
            function. Default is ``'auto'``, which iteratively updates the scale using
            the inverse norms of the columns of the Jacobian or Hessian matrix.
            If set to ``'ess'``, the scale is set using Exponential Spectral Scaling,
            this scaling is set with two parameters, ``ess_alpha`` and ``ess_order``
            which are passed through ``options``. ``ess_alpha`` is the decay rate of
            the scaling, and ``ess_order`` is the norm order for multi-index modes,
            which can be ``1``, ``2``, or ``np.inf``. If not provided in ``options``,
            the defaults are: ``ess_alpha=1.2``, ``ess_order=np.inf'`` and
            ``ess_min_value=1e-7`` (minimum allowed scale value). If an array, should
            be the same size as sum(thing.dim_x for thing in things). If a list, the
            list should have 1 element for each thing, and each element should either
            be ``'ess'`` to use exponential spectral scaling for that thing, or a dict
            with the same keys and dimensions as thing.params_dict to specify scales
            manually.
        options : dict
            Dictionary of additional options to pass to optimizer.
        verbose : int
            Level of output.
        copy : bool
            Whether to return the current equilibrium or a copy (leaving the original
            unchanged).

        Returns
        -------
        eq : Equilibrium
            Either this equilibrium or a copy, depending on "copy" argument.
        result : OptimizeResult
            The optimization result represented as a ``OptimizeResult`` object.
            Important attributes are: ``x`` the solution array, ``success`` a
            Boolean flag indicating if the optimizer exited successfully and
            ``message`` which describes the cause of the termination. See
            `OptimizeResult` for a description of other attributes.
            Additionally, stores the before and after values of the objectives
            and constraints in the ``Objective values`` key.

        """
        if not isinstance(optimizer, Optimizer):
            optimizer = Optimizer(optimizer)
        if not isinstance(constraints, (list, tuple)):
            constraints = tuple([constraints])
        warnif(
            not any([con._equilibrium for con in constraints]),
            UserWarning,
            "Detected no equilibrium constraints passed, equilibrium optimization "
            "problems usually require equilibrium constraints in order to produce "
            "meaningful, physical results. Consider adding `ForceBalance` as a "
            "constraint.",
        )

        things, result = optimizer.optimize(
            self,
            objective,
            constraints,
            ftol=ftol,
            xtol=xtol,
            gtol=gtol,
            ctol=ctol,
            x_scale=x_scale,
            verbose=verbose,
            maxiter=maxiter,
            options=options,
            copy=copy,
        )

        return things[0], result

    def perturb(
        self,
        deltas,
        objective=None,
        constraints=None,
        order=2,
        tr_ratio=0.1,
        weight="auto",
        include_f=True,
        verbose=1,
        copy=False,
    ):
        """Perturb an equilibrium.

        Parameters
        ----------
        objective : ObjectiveFunction
            Objective function to satisfy. Default = force balance.
        constraints : Objective or tuple of Objective
            Constraint function to satisfy. Default = fixed-boundary.
        deltas : dict of ndarray
            Deltas for perturbations. Keys should names of Equilibrium attributes
            ("p_l",  "Rb_lmn", "L_lmn" etc.) and values of arrays of desired change in
            the attribute.
        order : {0,1,2,3}
            Order of perturbation (0=none, 1=linear, 2=quadratic, etc.)
        tr_ratio : float or array of float
            Radius of the trust region, as a fraction of ||x||.
            Enforces ||dx1|| <= tr_ratio*||x|| and ||dx2|| <= tr_ratio*||dx1||.
            If a scalar, uses the same ratio for all steps. If an array, uses the first
            element for the first step and so on.
        weight : ndarray, "auto", or None, optional
            1d or 2d array for weighted least squares. 1d arrays are turned into
            diagonal matrices. Default is to weight by (mode number)**2. None applies
            no weighting.
        include_f : bool, optional
            Whether to include the 0th order objective residual in the perturbation
            equation. Including this term can improve force balance if the perturbation
            step is large, but can result in too large a step if the perturbation
            is small.
        verbose : int
            Level of output.
        copy : bool, optional
            Whether to update the existing equilibrium or make a copy (Default).

        Returns
        -------
        eq_new : Equilibrium
            Perturbed equilibrium.

        """
        is_linear_proj = isinstance(objective, LinearConstraintProjection)
        if is_linear_proj and constraints is not None:
            raise ValueError(
                "If a LinearConstraintProjection is passed, "
                "no constraints should be passed. Passed constraints:"
                f"{constraints}."
            )
        if objective is None:
            objective = get_equilibrium_objective(eq=self)
        if constraints is None and not is_linear_proj:
            if "Ra_n" in deltas or "Za_n" in deltas:
                constraints = get_fixed_axis_constraints(eq=self)
            else:
                constraints = get_fixed_boundary_constraints(eq=self)

        eq = perturb(
            self,
            objective=objective,
            constraints=constraints,
            deltas=deltas,
            order=order,
            tr_ratio=tr_ratio,
            weight=weight,
            include_f=include_f,
            verbose=verbose,
            copy=copy,
        )

        return eq

    def _get_ess_scale(self, alpha=1.2, order=np.inf, min_value=1e-7):
        """Create x_scale using exponential spectral scaling.

        Parameters
        ----------
        alpha : float, optional
            Decay rate of the scaling. Default is 1.2
        order : int, optional
            Order of norm to use for multi-index mode numbers. Options are:
            - 1: Diamond pattern using |l| + |m| + |n|
            - 2: Circular pattern using sqrt(l² + m² + n²)
            - np.inf : Square pattern using max(|l|,|m|,|n|)
            Default is 'np.inf'
        min_value : float, optional
            Minimum allowed scale value. Default is 1e-7

        Returns
        -------
        dict of ndarray
            Array of scale values for each parameter
        """
        # this is the all ones scale:
        scales = super()._get_ess_scale(alpha, order, min_value)
        bdry_scale = self.surface._get_ess_scale(alpha, order, min_value)
        axis_scale = self.axis._get_ess_scale(alpha, order, min_value)
        # we use ESS for the following:
        modes = {
            "R_lmn": self.R_basis.modes,
            "Z_lmn": self.Z_basis.modes,
            "L_lmn": self.L_basis.modes,
        }
        # note there is no ESS for profiles, since they may not be polynomials, and
        # even if they are, they're usually low order and not in an orthogonal basis
        # so its not clear if ESS is appropriate.
        scales.update(get_ess_scale(modes, alpha, order, min_value))

        scales["Ra_n"] = axis_scale["R_n"]
        scales["Za_n"] = axis_scale["Z_n"]
        scales["Rb_lmn"] = bdry_scale["R_lmn"]
        scales["Zb_lmn"] = bdry_scale["Z_lmn"]
        if hasattr(self.surface, "Phi_mn"):
            scales["Phi_mn"] = bdry_scale["Phi_mn"]
        return scales


class RidgeEquilibrium(Equilibrium):
    """Equilibrium whose boundary has sharp corners on the X-lines of a separatrix.

    R and Z are written on a ``FourierZernikeRidgeBasis``,

        X = A + Re(Q_γ(z)) B_1 + Im(Q_γ(z)) B_2,   z = ρ exp(iα_b),  α_b = θ - ι_b ζ,

    whose ρ = 1 trace is the ``FourierRZToroidalRidgeSurface`` of the boundary: the
    cross-sections have m_b corners, on the X-lines α_b = 2πk/m_b, which wind with
    ι_b = NFP n_b / m_b. The stream function is tied to the Jacobian,

        λ = λ_0 + λ_1 - E,   λ_1 = A_θ[√g - <√g>_θ] / <√g>_θ,

    with λ_0 the ordinary Fourier-Zernike series (``L_lmn``) and E the ridge
    subtraction that makes λ constant along the X-lines (see ``desc.compute._ridge``).
    λ_1 has no coefficients of its own: it is computed from the map, with <.>_θ the
    average over θ at fixed (ρ, ζ) and A_θ the zero-mean antiderivative in θ, so that
    1 + ∂_θ λ_1 = √g / <√g>_θ. Near the corners √g has the sharp structure of the
    ridge basis, which a smooth λ_0 cannot follow; λ_1 carries it, and λ_0 is left
    with the smooth remainder.
    The tie is part of this class's λ in DESC's compute system, so every quantity
    computed for it (``ForceBalance``, ``compute``, the plotting functions) uses it.

    The X-lines are field lines only if ι(1) = ι_b, so the rotational transform is
    prescribed and must equal ι_b on the boundary. The flatness of the smooth block at
    the corners (``FixCornerFlatness``) and λ_0 constant on the X-lines
    (``FixXLineLambda``) are added to every solve.

    Two more conditions on the profiles keep the current density bounded along ρ = 1
    between the corners. They are not checked, and a solve does not require them:

    * dι/dρ finite at ρ = 1. The current density has a term proportional to dι/dρ, which
      no other term of the ridge basis can cancel if it diverges. This holds for any
      ``PowerSeriesProfile``, but not for the ι of a physical separatrix, where ι - ι_b
      goes as 1/ln(1/(1-ρ)).
    * (dp/dρ)/(ι - ι_b) with a finite limit at ρ = 1. This is sufficient to bound the
      resonant pressure-driven parallel current on the rational boundary, and is not
      specific to the ridge basis.

    The initial guess extends every block of the surface inward as ρ^|m|, with Q_γ at
    ρ exp(iα_b), and λ_0 = 0.

    Parameters
    ----------
    surface : FourierRZToroidalRidgeSurface
        Boundary of the plasma, right handed. It gives NFP, sym, m_b, n_b and γ.
    Psi : float (optional)
        Total toroidal flux (in Webers) within the boundary. Default 1.0.
    L, M, N : int (optional)
        Radial, poloidal and toroidal resolution of the smooth block A. Default M and
        N of the surface, and L = M.
    L_b, M_b, N_b : int (optional)
        Radial, poloidal and toroidal resolution of the sharp blocks B_1, B_2. Default
        M_b and N_b of the surface, and L_b = M_b.
    L_lambda, M_lambda, N_lambda : int (optional)
        Radial, poloidal and toroidal resolution of λ_0. Default L, M and N. λ_0 has
        its own resolution because R and Z carry the sharp blocks on top of the smooth
        block A, so they have more degrees of freedom than a λ_0 at (L, M, N); raising
        the λ_0 resolution (e.g. M_lambda = M + 2) brings the two closer.
    L_grid, M_grid, N_grid : int (optional)
        Resolution of the real space nodes. Default twice the largest resolution of
        the blocks.
    pressure : Profile or ndarray shape(k,2) (optional)
        Pressure profile or array of mode numbers and spectral coefficients. Default
        zero. (dp/dρ)/(ι - ι_b) should have a finite limit at ρ = 1, see above.
    iota : Profile or ndarray shape(k,2)
        Rotational transform profile or array of mode numbers and spectral
        coefficients, with ι(1) = ι_b. dι/dρ should be finite at ρ = 1, see above.
    spectral_indexing : str (optional)
        Type of Zernike indexing scheme to use. Default ``'ansi'``.

    """

    _io_attrs_ = Equilibrium._io_attrs_ + ["_L_b", "_M_b", "_N_b"]
    _static_attrs = Equilibrium._static_attrs + ["_L_b", "_M_b", "_N_b"]

    @execute_on_cpu
    def __init__(
        self,
        surface,
        Psi=1.0,
        L=None,
        M=None,
        N=None,
        L_b=None,
        M_b=None,
        N_b=None,
        L_lambda=None,
        M_lambda=None,
        N_lambda=None,
        L_grid=None,
        M_grid=None,
        N_grid=None,
        pressure=None,
        iota=None,
        spectral_indexing="ansi",
    ):
        errorif(
            not isinstance(surface, FourierRZToroidalRidgeSurface),
            TypeError,
            f"surface must be a FourierRZToroidalRidgeSurface, got {type(surface)}",
        )
        errorif(
            surface._compute_orientation() == -1,
            ValueError,
            "The surface is left handed; flip θ and n_b of its data.",
        )
        errorif(
            not isinstance(float(Psi), numbers.Real),
            ValueError,
            f"Psi should be a real integer or float, got {type(Psi)}",
        )
        self._Psi = jnp.float64(float(Psi))
        self._spectral_indexing = spectral_indexing
        self._NFP = surface.NFP
        self._sym = surface.sym
        self._R_sym = "cos" if self.sym else False
        self._Z_sym = "sin" if self.sym else False

        # resolution
        self._M = int(setdefault(check_nonnegint(M, "M"), surface.M))
        self._N = int(setdefault(check_nonnegint(N, "N"), surface.N))
        self._L = int(setdefault(check_nonnegint(L, "L"), self.M))
        self._M_b = int(setdefault(check_nonnegint(M_b, "M_b"), surface.M_b))
        self._N_b = int(setdefault(check_nonnegint(N_b, "N_b"), surface.N_b))
        self._L_b = int(setdefault(check_nonnegint(L_b, "L_b"), self.M_b))
        L_b, M_b, N_b = self.L_b, self.M_b, self.N_b
        self._L_grid = setdefault(L_grid, 2 * max(self.L, L_b))
        self._M_grid = setdefault(M_grid, 2 * max(self.M, M_b))
        self._N_grid = setdefault(N_grid, 2 * max(self.N, N_b))

        # the boundary, at the resolution of the blocks
        self._surface = surface.copy()
        self._surface.change_resolution(self.M, self.N, M_b, N_b)
        self._bdry_mode = "lcfs"

        # bases
        kwargs = dict(
            L=self.L,
            M=self.M,
            N=self.N,
            L_b=L_b,
            M_b=M_b,
            N_b=N_b,
            NFP=self.NFP,
            m_b=surface.m_b,
            n_b=surface.n_b,
            gamma=surface.gamma,
            spectral_indexing=self.spectral_indexing,
        )
        self._R_basis = FourierZernikeRidgeBasis(**kwargs, sym=self._R_sym)
        self._Z_basis = FourierZernikeRidgeBasis(**kwargs, sym=self._Z_sym)
        self._L_basis = FourierZernikeBasis(
            L=int(setdefault(check_nonnegint(L_lambda, "L_lambda"), self.L)),
            M=int(setdefault(check_nonnegint(M_lambda, "M_lambda"), self.M)),
            N=int(setdefault(check_nonnegint(N_lambda, "N_lambda"), self.N)),
            NFP=self.NFP,
            sym=self._Z_sym,
            spectral_indexing=self.spectral_indexing,
        )

        # profiles: prescribed iota and pressure only
        errorif(iota is None, ValueError, "A RidgeEquilibrium needs an iota profile.")
        self._current = None
        self._electron_temperature = self._electron_density = None
        self._ion_temperature = self._ion_density = self._atomic_number = None
        self._anisotropy = None
        self.pressure = 0 if pressure is None else pressure
        self._iota = None
        self.iota = iota

        self._axis = FourierRZCurve(NFP=self.NFP, sym=self.sym, name="axis")
        self._axis.change_resolution(self.N, sym=self.sym)
        self._R_lmn = np.zeros(self.R_basis.num_modes)
        self._Z_lmn = np.zeros(self.Z_basis.num_modes)
        self._L_lmn = np.zeros(self.L_basis.num_modes)
        self.set_initial_guess()

    def _set_up(self):
        """Set unset attributes after loading.

        Equilibria saved before L_b, M_b and N_b were saved get them from R_basis.
        """
        super()._set_up()
        if self._L_b is None or self._M_b is None or self._N_b is None:
            self._L_b, self._M_b, self._N_b = (
                self.R_basis.L_b,
                self.R_basis.M_b,
                self.R_basis.N_b,
            )
        self._L_b, self._M_b, self._N_b = int(self._L_b), int(self._M_b), int(self._N_b)

    def set_initial_guess(self):
        """Set R_lmn, Z_lmn from the surface, λ_0 = 0, and the axis.

        Every block of the surface is extended inward as ``ρ^|m|``: the coefficient of
        the mode ``(l = |m|, m, n)`` of each block is that of the surface's mode (m, n)
        of the same block. The axis is the map's ρ = 0 (``AxisRSelfConsistency``).
        """
        from desc.objectives import AxisRSelfConsistency, AxisZSelfConsistency

        for X in ("R", "Z"):
            basis = getattr(self, X + "_basis")
            surface_basis = getattr(self.surface, X + "_basis")
            surface_lmn = np.asarray(getattr(self.surface, X + "_lmn"))
            x_lmn = np.zeros(basis.num_modes)
            for k, (_, m, n) in enumerate(surface_basis.modes):
                b = surface_basis.blocks[k]
                x_lmn[basis.get_idx(abs(m), m, n, block=b)] = surface_lmn[k]
            setattr(self, X + "_lmn", x_lmn)
        self.L_lmn = np.zeros(self.L_basis.num_modes)
        for cls, X in ((AxisRSelfConsistency, "R"), (AxisZSelfConsistency, "Z")):
            con = cls(self)
            con.build(verbose=0)
            setattr(self, X + "a_n", con._A @ np.asarray(getattr(self, X + "_lmn")))

    @property
    def L_b(self):
        """int: Maximum radial mode number of the sharp blocks B_1, B_2."""
        return self._L_b

    @property
    def M_b(self):
        """int: Maximum poloidal mode number of the sharp blocks B_1, B_2."""
        return self._M_b

    @property
    def N_b(self):
        """int: Maximum toroidal mode number of the sharp blocks B_1, B_2."""
        return self._N_b

    @property
    def m_b(self):
        """int: Number of corners (X-lines)."""
        return self.R_basis.m_b

    @property
    def n_b(self):
        """int: Toroidal winding of the X-lines."""
        return self.R_basis.n_b

    @property
    def iota_b(self):
        """float: Rotational transform of the X-lines, ι_b = NFP n_b / m_b."""
        return self.R_basis.iota_b

    @property
    def gamma(self):
        """float: Exponent of the ridge function; the corners have an angle γπ."""
        return self.R_basis.gamma

    @property
    def iota(self):
        """Profile: Rotational transform (iota) profile, with ι(1) = ι_b."""
        return self._iota

    @iota.setter
    def iota(self, new):
        new = parse_profile(new, "iota")
        errorif(new is None, ValueError, "A RidgeEquilibrium needs an iota profile.")
        iota_1 = float(np.asarray(new(np.array([1.0]))).squeeze())
        errorif(
            not np.isclose(iota_1, self.iota_b, rtol=0, atol=1e-12),
            ValueError,
            f"iota(1) = {iota_1} must equal iota_b = NFP n_b / m_b = {self.iota_b}: "
            "otherwise the X-lines are not field lines.",
        )
        Equilibrium.iota.fset(self, new)

    def compute(self, names, grid=None, **kwargs):
        """Compute the quantity given by name on grid, with the tied λ.

        As ``Equilibrium.compute``, but refuses quantities that need a derivative of λ
        that the tied λ does not provide (see ``desc.compute._ridge``).
        """
        from desc.compute._ridge import UNTIED_LAMBDA_KEYS
        from desc.compute.utils import get_data_deps

        names = [names] if isinstance(names, str) else list(names)
        untied = sorted(
            set(get_data_deps(names, obj=self) + names) & UNTIED_LAMBDA_KEYS
        )
        errorif(
            len(untied) > 0,
            NotImplementedError,
            f"The tied lambda does not provide {untied}, needed for {names}.",
        )
        return super().compute(names, grid=grid, **kwargs)

    def change_resolution(
        self,
        L=None,
        M=None,
        N=None,
        L_b=None,
        M_b=None,
        N_b=None,
        L_lambda=None,
        M_lambda=None,
        N_lambda=None,
        L_grid=None,
        M_grid=None,
        N_grid=None,
    ):
        """Change the resolution of the blocks, of λ_0 and of the real space grid.

        Every coefficient of R, Z and λ_0 is copied to the mode with the same
        (l, m, n), and block, of the new bases: new modes are zero and dropped modes are
        truncated. So raising the resolution keeps the map and λ_0 exactly. The
        boundary and the axis are then reset to the traces of the new map, which only
        differ from the old ones if modes were dropped.

        Parameters
        ----------
        L, M, N : int (optional)
            Resolution of the smooth block A. Default the current.
        L_b, M_b, N_b : int (optional)
            Resolution of the sharp blocks B_1, B_2. Default the current.
        L_lambda, M_lambda, N_lambda : int (optional)
            Resolution of λ_0. Default the current.
        L_grid, M_grid, N_grid : int (optional)
            Resolution of the real space nodes. Default twice the largest resolution
            of the blocks, as for a new RidgeEquilibrium.

        """
        from desc.objectives import (
            AxisRSelfConsistency,
            AxisZSelfConsistency,
            BoundaryRSelfConsistency,
            BoundaryZSelfConsistency,
        )

        self._L = int(setdefault(L, self.L))
        self._M = int(setdefault(M, self.M))
        self._N = int(setdefault(N, self.N))
        self._L_b = int(setdefault(L_b, self.L_b))
        self._M_b = int(setdefault(M_b, self.M_b))
        self._N_b = int(setdefault(N_b, self.N_b))
        L_b, M_b, N_b = self.L_b, self.M_b, self.N_b
        self._L_grid = int(setdefault(L_grid, 2 * max(self.L, L_b)))
        self._M_grid = int(setdefault(M_grid, 2 * max(self.M, M_b)))
        self._N_grid = int(setdefault(N_grid, 2 * max(self.N, N_b)))

        for X in ("R", "Z"):
            basis = getattr(self, X + "_basis")
            modes_old, blocks_old = basis.modes.copy(), basis.blocks.copy()
            c_old = np.asarray(getattr(self, X + "_lmn"))
            basis.change_resolution(self.L, self.M, self.N, L_b, M_b, N_b)
            c_new = np.zeros(basis.num_modes)
            for b in range(3):
                new = basis.block_slice(b)
                c_new[new] = copy_coeffs(
                    c_old[blocks_old == b],
                    modes_old[blocks_old == b],
                    basis.modes[new],
                )
            setattr(self, "_" + X + "_lmn", c_new)
        modes_old = self.L_basis.modes.copy()
        self.L_basis.change_resolution(
            int(setdefault(L_lambda, self.L_basis.L)),
            int(setdefault(M_lambda, self.L_basis.M)),
            int(setdefault(N_lambda, self.L_basis.N)),
        )
        self._L_lmn = copy_coeffs(self.L_lmn, modes_old, self.L_basis.modes)

        ## the boundary and the axis: the traces of the new map
        self._surface.change_resolution(self.M, self.N, M_b, N_b)
        for cls, src, dst in (
            (BoundaryRSelfConsistency, "R_lmn", "Rb_lmn"),
            (BoundaryZSelfConsistency, "Z_lmn", "Zb_lmn"),
            (AxisRSelfConsistency, "R_lmn", "Ra_n"),
            (AxisZSelfConsistency, "Z_lmn", "Za_n"),
        ):
            con = cls(self)
            con.build(verbose=0)
            setattr(self, dst, con._A @ np.asarray(getattr(self, src)))

    def get_surface_at(self, rho=None, theta=None, zeta=None):
        """Not implemented for a RidgeEquilibrium: use ``surface`` for ρ = 1."""
        raise NotImplementedError(
            "A RidgeEquilibrium has no surface but its boundary, eq.surface."
        )

    def __repr__(self):
        """String form of the object."""
        return (
            type(self).__name__
            + " at "
            + str(hex(id(self)))
            + f" (L={self.L}, M={self.M}, N={self.N}, L_b={self.L_b}, "
            + f"M_b={self.M_b}, N_b={self.N_b}, NFP={self.NFP}, "
            + f"m_b={self.m_b}, n_b={self.n_b}, gamma={self.gamma}, sym={self.sym})"
        )


class EquilibriaFamily(IOAble, MutableSequence):
    """EquilibriaFamily stores a list of Equilibria.

    Has methods for solving complex equilibria using a multi-grid continuation method.

    Parameters
    ----------
    args : Equilibrium, dict or list of dict
        Should be either:

        * An Equilibrium (or several)
        * A dictionary of inputs (or several) to create a equilibria
        * A single list of dictionaries, one for each equilibrium in a continuation.
        * Nothing, to create an empty family.

        For more information see inputs required by ``'Equilibrium'``.
    """

    _io_attrs_ = ["_equilibria"]

    def __init__(self, *args):
        # we use ensure_nested=False here for all but the first iteration
        # because it is assumed the family
        # will be solved with a continuation method, so there's no need for the
        # fancy coordinate mapping stuff since it will just be overwritten during
        # solve_continuation
        self.equilibria = []
        if len(args) == 1 and isinstance(args[0], list):
            for i, inp in enumerate(args[0]):
                # ensure that first step is nested
                ensure_nested_bool = True if i == 0 else False
                self.equilibria.append(
                    Equilibrium(
                        **inp, ensure_nested=ensure_nested_bool, check_kwargs=False
                    )
                )
        else:
            for i, arg in enumerate(args):
                if isinstance(arg, Equilibrium):
                    self.equilibria.append(arg)
                elif isinstance(arg, dict):
                    ensure_nested_bool = True if i == 0 else False
                    self.equilibria.append(
                        Equilibrium(
                            **arg, ensure_nested=ensure_nested_bool, check_kwargs=False
                        )
                    )
                else:
                    raise TypeError(
                        "Args to create EquilibriaFamily should either be "
                        + "Equilibrium or dictionary"
                    )

    def solve_continuation(
        self,
        objective="force",
        optimizer="lsq-exact",
        pert_order=2,
        ftol=None,
        xtol=None,
        gtol=None,
        maxiter=100,
        verbose=1,
        checkpoint_path=None,
    ):
        """Solve for an equilibrium by continuation method.

        Steps through an EquilibriaFamily, solving each equilibrium, and uses
        perturbations to step between different profiles/boundaries.

        Uses the previous step as an initial guess for each solution.

        Parameters
        ----------
        eqfam : EquilibriaFamily or list of Equilibria
            Equilibria to solve for at each step.
        objective : str or ObjectiveFunction (optional)
            function to solve for equilibrium solution
        optimizer : str or Optimizer (optional)
            optimizer to use
        pert_order : int or array of int
            order of perturbations to use. If array-like, should be same length as
            family to specify different values for each step.
        ftol, xtol, gtol : float or array-like of float
            stopping tolerances for subproblem at each step. `None` will use defaults
            for given optimizer.
        maxiter : int or array-like of int
            maximum number of iterations in each equilibrium subproblem.
        verbose : integer
            * 0: no output
            * 1: summary of each iteration
            * 2: as above plus timing information
            * 3: as above plus detailed solver output
        checkpoint_path : str or path-like
            file to save checkpoint data (Default value = None)

        Returns
        -------
        eqfam : EquilibriaFamily
            family of equilibria for the intermediate steps, where the last member is
            the final desired configuration,

        """
        from desc.continuation import solve_continuation

        return solve_continuation(
            self,
            objective,
            optimizer,
            pert_order,
            ftol,
            xtol,
            gtol,
            maxiter,
            verbose,
            checkpoint_path,
        )

    @classmethod
    def solve_continuation_automatic(
        cls,
        eq,
        objective="force",
        optimizer="lsq-exact",
        pert_order=2,
        ftol=None,
        xtol=None,
        gtol=None,
        maxiter=100,
        verbose=1,
        checkpoint_path=None,
        **kwargs,
    ):
        """Solve for an equilibrium using an automatic continuation method.

        By default, the method first solves for a no pressure tokamak, then a finite
        beta tokamak, then a finite beta stellarator. Currently hard coded to take a
        fixed number of perturbation steps based on conservative estimates and testing.
        In the future, continuation stepping will be done adaptively.

        Parameters
        ----------
        eq : Equilibrium
            Unsolved Equilibrium with the final desired boundary, profiles, resolution.
        objective : str or ObjectiveFunction (optional)
            function to solve for equilibrium solution
        optimizer : str or Optimizer (optional)
            optimizer to use
        pert_order : int
            order of perturbations to use.
        ftol, xtol, gtol : float
            stopping tolerances for subproblem at each step. `None` will use defaults
            for given optimizer.
        maxiter : int
            maximum number of iterations in each equilibrium subproblem.
        verbose : integer
            * 0: no output
            * 1: summary of each iteration
            * 2: as above plus timing information
            * 3: as above plus detailed solver output
        checkpoint_path : str or path-like
            file to save checkpoint data (Default value = None)
        **kwargs : dict, optional
            * ``mres_step``: int, default 6. The amount to increase Mpol by at each
              continuation step
            * ``pres_step``: float, ``0<=pres_step<=1``, default 0.5. The amount to
              increase pres_ratio by at each continuation step
            * ``bdry_step``: float, ``0<=bdry_step<=1``, default 0.25. The amount to
              increase bdry_ratio by at each continuation step

        Returns
        -------
        eqfam : EquilibriaFamily
            family of equilibria for the intermediate steps, where the last member is
            the final desired configuration,

        """
        from desc.continuation import solve_continuation_automatic

        return solve_continuation_automatic(
            eq,
            objective,
            optimizer,
            pert_order,
            ftol,
            xtol,
            gtol,
            maxiter,
            verbose,
            checkpoint_path,
            **kwargs,
        )

    @property
    def equilibria(self) -> list[Equilibrium]:
        """list: Equilibria contained in the family."""
        return self._equilibria

    @equilibria.setter
    def equilibria(self, equil):
        if isinstance(equil, tuple):
            equil = list(equil)
        elif isinstance(equil, np.ndarray):
            equil = equil.tolist()
        elif not isinstance(equil, list):
            equil = [equil]
        if len(equil) and not all([isinstance(eq, Equilibrium) for eq in equil]):
            raise ValueError(
                "Members of EquilibriaFamily should be of type Equilibrium or subclass."
            )
        self._equilibria = list(equil)

    def __getitem__(self, i) -> Equilibrium:
        return self._equilibria[i]

    def __setitem__(self, i, new_item):
        if not isinstance(new_item, Equilibrium):
            raise ValueError(
                "Members of EquilibriaFamily should be of type Equilibrium or subclass."
            )
        self._equilibria[i] = new_item

    def __delitem__(self, i):
        del self._equilibria[i]

    def __len__(self):
        return len(self._equilibria)

    def insert(self, i, new_item):
        """Insert a new Equilibrium into the family at position i."""
        if not isinstance(new_item, Equilibrium):
            raise ValueError(
                "Members of EquilibriaFamily should be of type Equilibrium or subclass."
            )
        self._equilibria.insert(i, new_item)
