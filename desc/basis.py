"""Classes for spectral bases and functions for evaluation."""

import functools
from abc import ABC, abstractmethod
from math import factorial

import mpmath
import numpy as np

from desc.backend import custom_jvp, fori_loop, jit, jnp, sign
from desc.grid import Grid, _Grid
from desc.io import IOAble
from desc.utils import check_nonnegint, check_posint, flatten_list

__all__ = [
    "PowerSeries",
    "FourierSeries",
    "DoubleFourierSeries",
    "ZernikePolynomial",
    "ChebyshevDoubleFourierBasis",
    "FourierZernikeBasis",
    "BSplineDoubleFourierBasis",
    "ChebyshevPolynomial",
]


class _Basis(IOAble, ABC):
    """Basis is an abstract base class for spectral basis sets."""

    _io_attrs_ = [
        "_L",
        "_M",
        "_N",
        "_NFP",
        "_modes",
        "_sym",
        "_spectral_indexing",
    ]

    _static_attrs = [
        "_fft_poloidal",
        "_fft_toroidal",
        "_L",
        "_M",
        "_N",
        "_NFP",
        "_sym",
        "_spectral_indexing",
    ]

    def __init__(self):
        self._enforce_symmetry()
        self._sort_modes()
        # ensure things that should be ints are ints
        self._L = int(self._L)
        self._M = int(self._M)
        self._N = int(self._N)
        self._NFP = int(self._NFP)
        self._modes = self._modes.astype(int)
        (
            self._unique_L_idx,
            self._inverse_L_idx,
            self._unique_M_idx,
            self._inverse_M_idx,
            self._unique_N_idx,
            self._inverse_N_idx,
            self._unique_LM_idx,
            self._inverse_LM_idx,
        ) = self._find_unique_inverse_modes()

    def _set_up(self):
        """Do things after loading or changing resolution."""
        # Also recreates any attributes not in _io_attrs on load from input file.
        # See IOAble class docstring for more info.
        self._enforce_symmetry()
        self._sort_modes()
        # ensure things that should be ints are ints
        self._L = int(self._L)
        self._M = int(self._M)
        self._N = int(self._N)
        self._NFP = int(self._NFP)
        self._modes = self._modes.astype(int)
        (
            self._unique_L_idx,
            self._inverse_L_idx,
            self._unique_M_idx,
            self._inverse_M_idx,
            self._unique_N_idx,
            self._inverse_N_idx,
            self._unique_LM_idx,
            self._inverse_LM_idx,
        ) = self._find_unique_inverse_modes()

    def _enforce_symmetry(self):
        """Enforce stellarator symmetry."""
        assert self.sym in [
            "sin",
            "sine",
            "cos",
            "cosine",
            "even",
            "cos(t)",
            "no n=0",
            False,
            None,
        ], f"Unknown symmetry type {self.sym}"
        if self.sym in ["cos", "cosine"]:  # cos(m*t-n*z) symmetry
            self._modes = self.modes[
                np.asarray(sign(self.modes[:, 1]) == sign(self.modes[:, 2]))
            ]
        elif self.sym in ["sin", "sine"]:  # sin(m*t-n*z) symmetry
            self._modes = self.modes[
                np.asarray(sign(self.modes[:, 1]) != sign(self.modes[:, 2]))
            ]
        elif self.sym == "even":  # even powers of rho
            self._modes = self.modes[np.asarray(self.modes[:, 0] % 2 == 0)]
        elif self.sym == "cos(t)":  # cos(m*t) terms only
            self._modes = self.modes[np.asarray(sign(self.modes[:, 1]) >= 0)]
        elif self.sym == "no n=0":  # no n=0 mode
            self._modes = self.modes[np.asarray(self.modes[:, 2] != 0)]
        elif self.sym is None:
            self._sym = False

    def _find_unique_inverse_modes(self):
        """Find unique values of modes and their indices."""
        __, unique_L_idx, inverse_L_idx = np.unique(
            self.modes[:, 0], return_index=True, return_inverse=True
        )
        __, unique_M_idx, inverse_M_idx = np.unique(
            self.modes[:, 1], return_index=True, return_inverse=True
        )
        __, unique_N_idx, inverse_N_idx = np.unique(
            self.modes[:, 2], return_index=True, return_inverse=True
        )
        __, unique_LM_idx, inverse_LM_idx = np.unique(
            self.modes[:, :2], axis=0, return_index=True, return_inverse=True
        )

        return (
            unique_L_idx,
            inverse_L_idx,
            unique_M_idx,
            inverse_M_idx,
            unique_N_idx,
            inverse_N_idx,
            unique_LM_idx,
            inverse_LM_idx,
        )

    def _sort_modes(self):
        """Sorts modes for use with FFT."""
        sort_idx = np.lexsort((self.modes[:, 1], self.modes[:, 0], self.modes[:, 2]))
        self._modes = self.modes[sort_idx]

    def get_idx(self, L=0, M=0, N=0, error=True):
        """Get the index of the ``'modes'`` array corresponding to given mode numbers.

        Parameters
        ----------
        L : int
            Radial mode number.
        M : int
            Poloidal mode number.
        N : int
            Toroidal mode number.
        error : bool
            Whether to raise exception if the mode is not in the basis (default),
            or to return an empty array.

        Returns
        -------
        idx : int
            Index of given mode numbers.

        """
        mode = np.array([L, M, N])
        idx = np.where((mode == self.modes).all(axis=-1))[0].squeeze()
        if not idx.size:
            if error:
                raise ValueError(
                    "mode ({}, {}, {}) is not in basis {}".format(L, M, N, str(self))
                )
            return idx
        return int(idx)

    @abstractmethod
    def _get_modes(self):
        """ndarray: Mode numbers for the basis."""

    @abstractmethod
    def evaluate(self, grid, derivatives=np.array([0, 0, 0]), modes=None):
        """Evaluate basis functions at specified nodes.

        Parameters
        ----------
        grid : Grid or ndarray of float, size(num_nodes,3)
            Node coordinates, in (rho,theta,zeta).
        derivatives : ndarray of int, shape(3,)
            order of derivatives to compute in (rho,theta,zeta)
        modes : ndarray of in, shape(num_modes,3), optional
            basis modes to evaluate (if None, full basis is used)

        Returns
        -------
        y : ndarray, shape(num_nodes,num_modes)
            basis functions evaluated at nodes

        """

    @abstractmethod
    def change_resolution(self):
        """Change resolution of the basis to the given resolutions."""

    @property
    def L(self):
        """int: Maximum radial resolution."""
        return self.__dict__.setdefault("_L", 0)

    @property
    def M(self):
        """int:  Maximum poloidal resolution."""
        return self.__dict__.setdefault("_M", 0)

    @property
    def N(self):
        """int: Maximum toroidal resolution."""
        return self.__dict__.setdefault("_N", 0)

    @property
    def NFP(self):
        """int: Number of field periods."""
        return self.__dict__.setdefault("_NFP", 1)

    @property
    def sym(self):
        """str: Type of symmetry."""
        # one of: {'even', 'sin', 'cos', 'cos(t)', False}
        return self.__dict__.setdefault("_sym", False)

    @property
    def modes(self):
        """ndarray: Mode numbers [l,m,n]."""
        return self.__dict__.setdefault("_modes", np.array([]).reshape((0, 3)))

    @property
    def num_modes(self):
        """int: Total number of modes in the spectral basis."""
        return self.modes.shape[0]

    @property
    def spectral_indexing(self):
        """str: Type of indexing used for the spectral basis."""
        return self.__dict__.setdefault("_spectral_indexing", "linear")

    @property
    def fft_poloidal(self):
        """bool: whether this basis is compatible with fft in the poloidal direction."""
        if not hasattr(self, "_fft_poloidal"):
            self._fft_poloidal = False
        return self._fft_poloidal

    @property
    def fft_toroidal(self):
        """bool: whether this basis is compatible with fft in the toroidal direction."""
        if not hasattr(self, "_fft_toroidal"):
            self._fft_toroidal = False
        return self._fft_toroidal

    @property
    def unique_L_idx(self):
        """ndarray: Indices of unique radial modes."""
        return self._unique_L_idx

    @property
    def unique_M_idx(self):
        """ndarray: Indices of unique poloidal modes."""
        return self._unique_M_idx

    @property
    def unique_N_idx(self):
        """ndarray: Indices of unique toroidal modes."""
        return self._unique_N_idx

    @property
    def unique_LM_idx(self):
        """ndarray: Indices of unique radial/poloidal mode pairs."""
        return self._unique_LM_idx

    @property
    def inverse_L_idx(self):
        """ndarray: Indices of unique_L_idx that recover the radial modes."""
        return self._inverse_L_idx

    @property
    def inverse_M_idx(self):
        """ndarray: Indices of unique_M_idx that recover the poloidal modes."""
        return self._inverse_M_idx

    @property
    def inverse_N_idx(self):
        """ndarray: Indices of unique_N_idx that recover the toroidal modes."""
        return self._inverse_N_idx

    @property
    def inverse_LM_idx(self):
        """ndarray: Indices of unique_LM_idx that recover the LM mode pairs."""
        return self._inverse_LM_idx

    def __repr__(self):
        """Get the string form of the object."""
        return (
            type(self).__name__
            + " at "
            + str(hex(id(self)))
            + " (L={}, M={}, N={}, NFP={}, sym={}, spectral_indexing={})".format(
                self.L, self.M, self.N, self.NFP, self.sym, self.spectral_indexing
            )
        )

    def __hash__(self):
        """Get the hash of the object."""
        return hash(
            (
                self.__class__.__name__,
                self._L,
                self._M,
                self._N,
                self._NFP,
                self._sym,
                self._spectral_indexing,
            )
        )

    def __eq__(self, other):
        """Check if two basis objects are equal."""
        if not isinstance(other, _Basis):
            return False
        return (
            self.__class__ == other.__class__
            and self.L == other.L
            and self.M == other.M
            and self.N == other.N
            and self.NFP == other.NFP
            and self.sym == other.sym
            and self.spectral_indexing == other.spectral_indexing
        )


class PowerSeries(_Basis):
    """1D basis set for flux surface quantities.

    Power series in the radial coordinate.

    Parameters
    ----------
    L : int
        Maximum radial resolution.
    sym : {"even", False}
        Type of symmetry. "even" has only even powers of rho, for an analytic profile
        on the disc. False uses the full (odd + even) powers.

    """

    _fft_poloidal = True  # trivially true
    _fft_toroidal = True

    def __init__(self, L, sym="even"):
        self._L = check_nonnegint(L, "L", False)
        self._M = 0
        self._N = 0
        self._NFP = 1
        self._sym = bool(sym) if not sym else str(sym)
        self._spectral_indexing = "linear"

        self._modes = self._get_modes(L=self.L)

        super().__init__()

    def _get_modes(self, L):
        """Get mode numbers for power series.

        Parameters
        ----------
        L : int
            Maximum radial resolution.

        Returns
        -------
        modes : ndarray of int, shape(num_modes,3)
            Array of mode numbers [l,m,n].
            Each row is one basis function with modes (l,m,n).

        """
        l = np.arange(L + 1)
        z = np.zeros_like(l)
        return np.array([l, z, z]).T

    def evaluate(self, grid, derivatives=np.array([0, 0, 0]), modes=None):
        """Evaluate basis functions at specified nodes.

        Parameters
        ----------
        grid : Grid or ndarray of float, size(num_nodes,3)
            Node coordinates, in (rho,theta,zeta).
        derivatives : ndarray of int, shape(num_derivatives,3)
            Order of derivatives to compute in (rho,theta,zeta).
        modes : ndarray of in, shape(num_modes,3), optional
            Basis modes to evaluate (if None, full basis is used)

        Returns
        -------
        y : ndarray, shape(num_nodes,num_modes)
            basis functions evaluated at nodes

        """
        if not isinstance(grid, _Grid):
            grid = Grid(grid, sort=False, jitable=True)
        if modes is None:
            modes = self.modes
            lidx = self.unique_L_idx
            loutidx = self.inverse_L_idx
        else:
            lidx = loutidx = np.arange(len(modes))
        if (derivatives[1] != 0) or (derivatives[2] != 0):
            return jnp.zeros((grid.num_nodes, modes.shape[0]))
        if not len(modes):
            return np.array([]).reshape((grid.num_nodes, 0))

        try:
            ridx = grid.unique_rho_idx
            routidx = grid.inverse_rho_idx
        except AttributeError:
            ridx = routidx = np.arange(grid.num_nodes)

        r = grid.nodes[ridx, 0]
        l = modes[lidx, 0]

        radial = powers(r, l, dr=derivatives[0])
        radial = radial[routidx, :][:, loutidx]

        return radial

    def change_resolution(self, L):
        """Change resolution of the basis to the given resolution.

        Parameters
        ----------
        L : int
            Maximum radial resolution.

        """
        if L != self.L:
            self._L = check_nonnegint(L, "L", False)
            self._modes = self._get_modes(self.L)
            self._set_up()


class FourierSeries(_Basis):
    """1D basis set for use with the magnetic axis.

    Fourier series in the toroidal coordinate.

    Parameters
    ----------
    N : int
        Maximum toroidal resolution.
    NFP : int
        number of field periods
    sym : {``'cos'``, ``'sin'``, ``'no n0'``, False}
        * ``'cos'`` for cos(n*z) symmetry
        * ``'sin'`` for sin(n*z) symmetry
        * ``'no n=0'`` for no n=0 mode
        * ``False`` for no symmetry (Default)

    """

    _fft_poloidal = True
    _fft_toroidal = True

    def __init__(self, N, NFP=1, sym=False):
        self._L = 0
        self._M = 0
        self._N = check_nonnegint(N, "N", False)
        self._NFP = check_posint(NFP, "NFP", False)
        self._sym = bool(sym) if not sym else str(sym)
        self._spectral_indexing = "linear"

        self._modes = self._get_modes(N=self.N)

        super().__init__()

    def _get_modes(self, N):
        """Get mode numbers for Fourier series.

        Parameters
        ----------
        N : int
            Maximum toroidal resolution.

        Returns
        -------
        modes : ndarray of int, shape(num_modes,3)
            Array of mode numbers [l,m,n].
            Each row is one basis function with modes (l,m,n).

        """
        n = np.arange(-N, N + 1)
        z = np.zeros_like(n)
        return np.array([z, z, n]).T

    def evaluate(self, grid, derivatives=np.array([0, 0, 0]), modes=None):
        """Evaluate basis functions at specified nodes.

        Parameters
        ----------
        grid : Grid or ndarray of float, size(num_nodes,3)
            Node coordinates, in (rho,theta,zeta).
        derivatives : ndarray of int, shape(num_derivatives,3)
            Order of derivatives to compute in (rho,theta,zeta).
        modes : ndarray of in, shape(num_modes,3), optional
            Basis modes to evaluate (if None, full basis is used).

        Returns
        -------
        y : ndarray, shape(num_nodes,num_modes)
            Basis functions evaluated at nodes.
            The Vandermonde matrix when ``modes is None`` is
            given by ``y.reshape(-1,2*N+1)`` and is ordered
            [sin(N𝛇), ..., sin(𝛇), 1, cos(𝛇), ..., cos(N𝛇)].

        """
        if not isinstance(grid, _Grid):
            grid = Grid(grid, sort=False, jitable=True)
        if modes is None:
            modes = self.modes
            nidx = self.unique_N_idx
            noutidx = self.inverse_N_idx
        else:
            nidx = noutidx = np.arange(len(modes))
        if (derivatives[0] != 0) or (derivatives[1] != 0):
            return jnp.zeros((grid.num_nodes, modes.shape[0]))
        if not len(modes):
            return np.array([]).reshape((grid.num_nodes, 0))

        try:
            zidx = grid.unique_zeta_idx
            zoutidx = grid.inverse_zeta_idx
        except AttributeError:
            zidx = zoutidx = np.arange(grid.num_nodes)

        z = grid.nodes[zidx, 2]
        n = modes[nidx, 2]

        toroidal = fourier(z[:, np.newaxis], n, self.NFP, derivatives[2])
        toroidal = toroidal[zoutidx, :][:, noutidx]

        return toroidal

    def change_resolution(self, N, NFP=None, sym=None):
        """Change resolution of the basis to the given resolutions.

        Parameters
        ----------
        N : int
            Maximum toroidal resolution.
        NFP : int
            Number of field periods.
        sym : bool
            Whether to enforce stellarator symmetry.

        """
        NFP = check_posint(NFP, "NFP")
        self._NFP = NFP if NFP is not None else self.NFP
        if N != self.N or (sym is not None and sym != self.sym):
            self._N = check_nonnegint(N, "N", False)
            self._sym = sym if sym is not None else self.sym
            self._modes = self._get_modes(self.N)
            self._set_up()


class DoubleFourierSeries(_Basis):
    """2D basis set for use on a single flux surface.

    Fourier series in both the poloidal and toroidal coordinates.

    Parameters
    ----------
    M : int
        Maximum poloidal resolution.
    N : int
        Maximum toroidal resolution.
    NFP : int
        Number of field periods.
    sym : {``'cos'``, ``'sin'``, ``False``}
        * ``'cos'`` for cos(m*t-n*z) symmetry
        * ``'sin'`` for sin(m*t-n*z) symmetry
        * ``False`` for no symmetry (Default)

    """

    _fft_poloidal = True
    _fft_toroidal = True

    def __init__(self, M, N, NFP=1, sym=False):
        self._L = 0
        self._M = check_nonnegint(M, "M", False)
        self._N = check_nonnegint(N, "N", False)
        self._NFP = check_posint(NFP, "NFP", False)
        self._sym = bool(sym) if not sym else str(sym)
        self._spectral_indexing = "linear"
        self._modes = self._get_modes(M=self.M, N=self.N)
        super().__init__()

    def _get_modes(self, M, N):
        """Get mode numbers for double Fourier series.

        Parameters
        ----------
        M : int
            Maximum poloidal resolution.
        N : int
            Maximum toroidal resolution.

        Returns
        -------
        modes : ndarray of int, shape(num_modes,3)
            Array of mode numbers [l,m,n].
            Each row is one basis function with modes (l,m,n).

        """
        m = np.arange(-M, M + 1)
        n = np.arange(-N, N + 1)
        m, n = np.meshgrid(m, n, indexing="ij")
        m = m.ravel()
        n = n.ravel()
        z = np.zeros_like(m)
        return np.array([z, m, n]).T

    def evaluate(self, grid, derivatives=np.array([0, 0, 0]), modes=None):
        """Evaluate basis functions at specified nodes.

        Parameters
        ----------
        grid : Grid or ndarray of float, size(num_nodes,3)
            Node coordinates, in (rho,theta,zeta).
        derivatives : ndarray of int, shape(num_derivatives,3)
            Order of derivatives to compute in (rho,theta,zeta).
        modes : ndarray of in, shape(num_modes,3), optional
            Basis modes to evaluate (if None, full basis is used).

        Returns
        -------
        y : ndarray, shape(num_nodes,num_modes)
            Basis functions evaluated at nodes.
            The Vandermonde matrix when ``modes is None`` is
            given by ``y.reshape(-1,2*M+1,2*N+1)`` and
            is an outer product of Fourier matrices with order
            [sin(M𝛉), ..., sin(𝛉), 1, cos(𝛉), ..., cos(M𝛉)]
            ⊗ [sin(N𝛇), ..., sin(𝛇), 1, cos(𝛇), ..., cos(N𝛇)].

        """
        if not isinstance(grid, _Grid):
            grid = Grid(grid, sort=False, jitable=True)
        if modes is None:
            modes = self.modes
            midx = self.unique_M_idx
            nidx = self.unique_N_idx
            moutidx = self.inverse_M_idx
            noutidx = self.inverse_N_idx
        else:
            midx = moutidx = np.arange(len(modes))
            nidx = noutidx = np.arange(len(modes))
        if derivatives[0] != 0:
            return jnp.zeros((grid.num_nodes, modes.shape[0]))
        if not len(modes):
            return np.array([]).reshape((grid.num_nodes, 0))

        try:
            zidx = grid.unique_zeta_idx
            zoutidx = grid.inverse_zeta_idx
        except AttributeError:
            zidx = zoutidx = np.arange(grid.num_nodes)
        try:
            tidx = grid.unique_poloidal_idx
            toutidx = grid.inverse_poloidal_idx
        except AttributeError:
            tidx = toutidx = np.arange(grid.num_nodes)

        _, t, z = grid.nodes.T
        _, m, n = modes.T

        t = t[tidx]
        z = z[zidx]
        m = m[midx]
        n = n[nidx]

        poloidal = fourier(t[:, np.newaxis], m, 1, derivatives[1])
        toroidal = fourier(z[:, np.newaxis], n, self.NFP, derivatives[2])
        poloidal = poloidal[toutidx][:, moutidx]
        toroidal = toroidal[zoutidx][:, noutidx]

        return poloidal * toroidal

    def change_resolution(self, M, N, NFP=None, sym=None):
        """Change resolution of the basis to the given resolutions.

        Parameters
        ----------
        M : int
            Maximum poloidal resolution.
        N : int
            Maximum toroidal resolution.
        NFP : int
            Number of field periods.
        sym : bool
            Whether to enforce stellarator symmetry.

        Returns
        -------
        None

        """
        NFP = check_posint(NFP, "NFP")
        self._NFP = NFP if NFP is not None else self.NFP
        if M != self.M or N != self.N or (sym is not None and sym != self.sym):
            self._M = check_nonnegint(M, "M", False)
            self._N = check_nonnegint(N, "N", False)
            self._sym = sym if sym is not None else self.sym
            self._modes = self._get_modes(self.M, self.N)
            self._set_up()


class ZernikePolynomial(_Basis):
    """2D basis set for analytic functions in a unit disc.

    Parameters
    ----------
    L : int
        Maximum radial resolution. Use L=-1 for default based on M.
    M : int
        Maximum poloidal resolution.
    sym : {``'cos'``, ``'sin'``, ``False``}
        * ``'cos'`` for cos(m*t-n*z) symmetry
        * ``'sin'`` for sin(m*t-n*z) symmetry
        * ``False`` for no symmetry (Default)
    spectral_indexing : {``'ansi'``, ``'fringe'``}
        Indexing method, default value = ``'ansi'``

        For L=0, all methods are equivalent and give a "chevron" shaped
        basis (only the outer edge of the zernike pyramid of width M).
        For L>0, the indexing scheme defines order of the basis functions:

        ``'ansi'``: ANSI indexing fills in the pyramid with triangles of
        decreasing size, ending in a triangle shape. For L == M,
        the traditional ANSI pyramid indexing is recovered. For L>M, adds rows
        to the bottom of the pyramid, increasing L while keeping M constant,
        giving a "house" shape.

        ``'fringe'``: Fringe indexing fills in the pyramid with chevrons of
        decreasing size, ending in a diamond shape for L=2*M where
        the traditional fringe/U of Arizona indexing is recovered.
        For L > 2*M, adds chevrons to the bottom, making a hexagonal diamond.

    """

    _fft_poloidal = False
    _fft_toroidal = True

    def __init__(self, L, M, sym=False, spectral_indexing="ansi"):
        self._L = check_nonnegint(L, "L", False)
        self._M = check_nonnegint(M, "M", False)
        self._N = 0
        self._NFP = 1
        self._sym = bool(sym) if not sym else str(sym)
        self._spectral_indexing = str(spectral_indexing)

        self._modes = self._get_modes(
            L=self.L, M=self.M, spectral_indexing=self.spectral_indexing
        )

        super().__init__()

    def _get_modes(self, L, M, spectral_indexing="ansi"):
        """Get mode numbers for Fourier-Zernike basis functions.

        Parameters
        ----------
        L : int
            Maximum radial resolution.
        M : int
            Maximum poloidal resolution.
        spectral_indexing : {``'ansi'``, ``'fringe'``}
            Indexing method, default value = ``'ansi'``

            For L=0, all methods are equivalent and give a "chevron" shaped
            basis (only the outer edge of the zernike pyramid of width M).
            For L>0, the indexing scheme defines order of the basis functions:

            ``'ansi'``: ANSI indexing fills in the pyramid with triangles of
            decreasing size, ending in a triangle shape. For L == M,
            the traditional ANSI pyramid indexing is recovered. For L>M, adds rows
            to the bottom of the pyramid, increasing L while keeping M constant,
            giving a "house" shape.

            ``'fringe'``: Fringe indexing fills in the pyramid with chevrons of
            decreasing size, ending in a diamond shape for L=2*M where
            the traditional fringe/U of Arizona indexing is recovered.
            For L > 2*M, adds chevrons to the bottom, making a hexagonal diamond.

        Returns
        -------
        modes : ndarray of int, shape(num_modes,3)
            Array of mode numbers [l,m,n].
            Each row is one basis function with modes (l,m,n).

        """
        assert spectral_indexing in [
            "ansi",
            "fringe",
        ], "Unknown spectral_indexing: {}".format(spectral_indexing)

        if spectral_indexing == "ansi":
            pol_posm = [
                [(m + d, m) for m in range(0, M + 1) if m + d < M + 1]
                for d in range(0, L + 1, 2)
            ]
            if L > M:
                pol_posm += [
                    (l, m)
                    for l in range(M + 1, L + 1)
                    for m in range(0, M + 1)
                    if (l - m) % 2 == 0
                ]

        elif spectral_indexing == "fringe":
            pol_posm = [
                [(m + d // 2, m - d // 2) for m in range(0, M + 1) if m - d // 2 >= 0]
                for d in range(0, L + 1, 2)
            ]
            if L > 2 * M:
                pol_posm += [
                    [(l - m, m) for m in range(0, M + 1)]
                    for l in range(2 * M, L + 1, 2)
                ]

        pol = [
            [(l, m), (l, -m)] if m != 0 else [(l, m)] for l, m in flatten_list(pol_posm)
        ]
        pol = np.array(flatten_list(pol))
        num_pol = len(pol)
        tor = np.zeros((num_pol, 1))

        return np.hstack([pol, tor])

    def evaluate(self, grid, derivatives=np.array([0, 0, 0]), modes=None):
        """Evaluate basis functions at specified nodes.

        Parameters
        ----------
        grid : Grid or ndarray of float, size(num_nodes,3)
            Node coordinates, in (rho,theta,zeta).
        derivatives : ndarray of int, shape(num_derivatives,3)
            Order of derivatives to compute in (rho,theta,zeta).
        modes : ndarray of int, shape(num_modes,3), optional
            Basis modes to evaluate (if None, full basis is used).

        Returns
        -------
        y : ndarray, shape(num_nodes,num_modes)
            Basis functions evaluated at nodes.

        """
        if not isinstance(grid, _Grid):
            grid = Grid(grid, sort=False, jitable=True)
        if modes is None:
            modes = self.modes
            lmidx = self.unique_LM_idx
            lmoutidx = self.inverse_LM_idx
            midx = self.unique_M_idx
            moutidx = self.inverse_M_idx
        else:
            lmidx = lmoutidx = np.arange(len(modes))
            midx = moutidx = np.arange(len(modes))
        if derivatives[2] != 0:
            return jnp.zeros((grid.num_nodes, modes.shape[0]))
        if not len(modes):
            return np.array([]).reshape((grid.num_nodes, 0))

        r, t, _ = grid.nodes.T
        lm = modes[:, :2]
        m = modes[:, 1]

        try:
            ridx = grid.unique_rho_idx
            routidx = grid.inverse_rho_idx
        except AttributeError:
            ridx = routidx = np.arange(grid.num_nodes)
        try:
            tidx = grid.unique_theta_idx
            toutidx = grid.inverse_theta_idx
        except AttributeError:
            tidx = toutidx = np.arange(grid.num_nodes)

        r = r[ridx]
        t = t[tidx]
        lm = lm[lmidx]
        m = m[midx]

        radial = zernike_radial(r[:, np.newaxis], lm[:, 0], lm[:, 1], dr=derivatives[0])
        poloidal = fourier(t[:, np.newaxis], m, 1, derivatives[1])
        radial = radial[routidx][:, lmoutidx]
        poloidal = poloidal[toutidx][:, moutidx]

        return radial * poloidal

    def change_resolution(self, L, M, sym=None):
        """Change resolution of the basis to the given resolutions.

        Parameters
        ----------
        L : int
            Maximum radial resolution.
        M : int
            Maximum poloidal resolution.
        sym : bool
            Whether to enforce stellarator symmetry.

        Returns
        -------
        None

        """
        if L != self.L or M != self.M or (sym is not None and sym != self.sym):
            self._L = check_nonnegint(L, "L", False)
            self._M = check_nonnegint(M, "M", False)
            self._sym = sym if sym is not None else self.sym
            self._modes = self._get_modes(
                self.L, self.M, spectral_indexing=self.spectral_indexing
            )
            self._set_up()


class ChebyshevDoubleFourierBasis(_Basis):
    """3D basis: tensor product of Chebyshev polynomials and two Fourier series.

    Fourier series in both the poloidal and toroidal coordinates.

    Parameters
    ----------
    L : int
        Maximum radial resolution.
    M : int
        Maximum poloidal resolution.
    N : int
        Maximum toroidal resolution.
    NFP : int
        Number of field periods.
    sym : {``'cos'``, ``'sin'``, ``False``}
        * ``'cos'`` for cos(m*t-n*z) symmetry
        * ``'sin'`` for sin(m*t-n*z) symmetry
        * ``False`` for no symmetry (Default)

    """

    _fft_poloidal = True
    _fft_toroidal = True

    def __init__(self, L, M, N, NFP=1, sym=False):
        self._L = check_nonnegint(L, "L", False)
        self._M = check_nonnegint(M, "M", False)
        self._N = check_nonnegint(N, "N", False)
        self._NFP = check_posint(NFP, "NFP", False)
        self._sym = bool(sym) if not sym else str(sym)
        self._spectral_indexing = "linear"

        self._modes = self._get_modes(L=self.L, M=self.M, N=self.N)

        super().__init__()

    def _get_modes(self, L, M, N):
        """Get mode numbers for Chebyshev-Fourier series.

        Parameters
        ----------
        L : int
            Maximum radial resolution.
        M : int
            Maximum poloidal resolution.
        N : int
            Maximum toroidal resolution.

        Returns
        -------
        modes : ndarray of int, shape(num_modes,3)
            Array of mode numbers [l,m,n].
            Each row is one basis function with modes (l,m,n).

        """
        l = np.arange(L + 1)
        m = np.arange(-M, M + 1)
        n = np.arange(-N, N + 1)
        l, m, n = np.meshgrid(l, m, n, indexing="ij")
        l = l.ravel()
        m = m.ravel()
        n = n.ravel()
        return np.array([l, m, n]).T

    def evaluate(self, grid, derivatives=np.array([0, 0, 0]), modes=None):
        """Evaluate basis functions at specified nodes.

        Parameters
        ----------
        grid : Grid or ndarray of float, size(num_nodes,3)
            Node coordinates, in (rho,theta,zeta).
        derivatives : ndarray of int, shape(num_derivatives,3)
            Order of derivatives to compute in (rho,theta,zeta).
        modes : ndarray of in, shape(num_modes,3), optional
            Basis modes to evaluate (if None, full basis is used).

        Returns
        -------
        y : ndarray, shape(num_nodes,num_modes)
            Basis functions evaluated at nodes.
            The Vandermonde matrix when ``modes is None`` is given by
            ``y.reshape(-1,L+1,2*M+1,2*N+1,3)`` and is
            an outer product of Chebyshev and Fourier matrices with order
            [T₀(𝛒), T₁(𝛒), ..., T_L(𝛒)]
            ⊗ [sin(M𝛉), ..., sin(𝛉), 1, cos(𝛉), ..., cos(M𝛉)]
            ⊗ [sin(N𝛇), ..., sin(𝛇), 1, cos(𝛇), ..., cos(N𝛇)].

        """
        if not isinstance(grid, _Grid):
            grid = Grid(grid, sort=False, jitable=True)
        if modes is None:
            modes = self.modes
            lidx = self.unique_L_idx
            midx = self.unique_M_idx
            nidx = self.unique_N_idx
            loutidx = self.inverse_L_idx
            moutidx = self.inverse_M_idx
            noutidx = self.inverse_N_idx
        else:
            lidx = loutidx = np.arange(len(modes))
            midx = moutidx = np.arange(len(modes))
            nidx = noutidx = np.arange(len(modes))
        if not len(modes):
            return np.array([]).reshape((grid.num_nodes, 0))

        r, t, z = grid.nodes.T
        l, m, n = modes.T

        try:
            ridx = grid.unique_rho_idx
            routidx = grid.inverse_rho_idx
        except AttributeError:
            ridx = routidx = np.arange(grid.num_nodes)
        try:
            tidx = grid.unique_theta_idx
            toutidx = grid.inverse_theta_idx
        except AttributeError:
            tidx = toutidx = np.arange(grid.num_nodes)
        try:
            zidx = grid.unique_zeta_idx
            zoutidx = grid.inverse_zeta_idx
        except AttributeError:
            zidx = zoutidx = np.arange(grid.num_nodes)

        r = r[ridx]
        t = t[tidx]
        z = z[zidx]
        l = l[lidx]
        m = m[midx]
        n = n[nidx]

        radial = chebyshev(r[:, np.newaxis], l, dr=derivatives[0])
        poloidal = fourier(t[:, np.newaxis], m, 1, derivatives[1])
        toroidal = fourier(z[:, np.newaxis], n, self.NFP, derivatives[2])

        radial = radial[routidx][:, loutidx]
        poloidal = poloidal[toutidx][:, moutidx]
        toroidal = toroidal[zoutidx][:, noutidx]

        return radial * poloidal * toroidal

    def change_resolution(self, L, M, N, NFP=None, sym=None):
        """Change resolution of the basis to the given resolutions.

        Parameters
        ----------
        L : int
            Maximum radial resolution.
        M : int
            Maximum poloidal resolution.
        N : int
            Maximum toroidal resolution.
        NFP : int
            Number of field periods.
        sym : bool
            Whether to enforce stellarator symmetry.

        Returns
        -------
        None

        """
        NFP = check_posint(NFP, "NFP")
        self._NFP = NFP if NFP is not None else self.NFP
        if (
            L != self.L
            or M != self.M
            or N != self.N
            or (sym is not None and sym != self.sym)
        ):
            self._L = check_nonnegint(L, "L", False)
            self._M = check_nonnegint(M, "M", False)
            self._N = check_nonnegint(N, "N", False)
            self._sym = sym if sym is not None else self.sym
            self._modes = self._get_modes(self.L, self.M, self.N)
            self._set_up()


class FourierZernikeBasis(_Basis):
    """3D basis set for analytic functions in a toroidal volume.

    Zernike polynomials in the radial & poloidal coordinates, and a Fourier
    series in the toroidal coordinate.

    Parameters
    ----------
    L : int
        Maximum radial resolution. Use L=-1 for default based on M.
    M : int
        Maximum poloidal resolution.
    N : int
        Maximum toroidal resolution.
    NFP : int
        Number of field periods.
    sym : {``'cos'``, ``'sin'``, ``False``}
        * ``'cos'`` for cos(m*t-n*z) symmetry
        * ``'sin'`` for sin(m*t-n*z) symmetry
        * ``False`` for no symmetry (Default)
    spectral_indexing : {``'ansi'``, ``'fringe'``}
        Indexing method, default value = ``'ansi'``

        For L=0, all methods are equivalent and give a "chevron" shaped
        basis (only the outer edge of the zernike pyramid of width M).
        For L>0, the indexing scheme defines order of the basis functions:

        ``'ansi'``: ANSI indexing fills in the pyramid with triangles of
        decreasing size, ending in a triangle shape. For L == M,
        the traditional ANSI pyramid indexing is recovered. For L>M, adds rows
        to the bottom of the pyramid, increasing L while keeping M constant,
        giving a "house" shape.

        ``'fringe'``: Fringe indexing fills in the pyramid with chevrons of
        decreasing size, ending in a diamond shape for L=2*M where
        the traditional fringe/U of Arizona indexing is recovered.
        For L > 2*M, adds chevrons to the bottom, making a hexagonal diamond.

    """

    _fft_poloidal = False
    _fft_toroidal = True

    def __init__(self, L, M, N, NFP=1, sym=False, spectral_indexing="ansi"):
        self._L = check_nonnegint(L, "L", False)
        self._M = check_nonnegint(M, "M", False)
        self._N = check_nonnegint(N, "N", False)
        self._NFP = check_posint(NFP, "NFP", False)
        self._sym = bool(sym) if not sym else str(sym)
        self._spectral_indexing = str(spectral_indexing)

        self._modes = self._get_modes(
            L=self.L, M=self.M, N=self.N, spectral_indexing=self.spectral_indexing
        )

        super().__init__()

    def _get_modes(self, L, M, N, spectral_indexing="ansi"):
        """Get mode numbers for Fourier-Zernike basis functions.

        Parameters
        ----------
        L : int
            Maximum radial resolution.
        M : int
            Maximum poloidal resolution.
        N : int
            Maximum toroidal resolution.
        spectral_indexing : {``'ansi'``, ``'fringe'``}
            Indexing method, default value = ``'ansi'``

            For L=0, all methods are equivalent and give a "chevron" shaped
            basis (only the outer edge of the zernike pyramid of width M).
            For L>0, the indexing scheme defines order of the basis functions:

            ``'ansi'``: ANSI indexing fills in the pyramid with triangles of
            decreasing size, ending in a triangle shape. For L == M,
            the traditional ANSI pyramid indexing is recovered. For L>M, adds rows
            to the bottom of the pyramid, increasing L while keeping M constant,
            giving a "house" shape.

            ``'fringe'``: Fringe indexing fills in the pyramid with chevrons of
            decreasing size, ending in a diamond shape for L=2*M where
            the traditional fringe/U of Arizona indexing is recovered.
            For L > 2*M, adds chevrons to the bottom, making a hexagonal diamond.

        Returns
        -------
        modes : ndarray of int, shape(num_modes,3)
            Array of mode numbers [l,m,n].
            Each row is one basis function with modes (l,m,n).

        """
        assert spectral_indexing in [
            "ansi",
            "fringe",
        ], "Unknown spectral_indexing: {}".format(spectral_indexing)

        if spectral_indexing == "ansi":
            pol_posm = [
                [(m + d, m) for m in range(0, M + 1) if m + d < M + 1]
                for d in range(0, L + 1, 2)
            ]
            if L > M:
                pol_posm += [
                    (l, m)
                    for l in range(M + 1, L + 1)
                    for m in range(0, M + 1)
                    if (l - m) % 2 == 0
                ]

        elif spectral_indexing == "fringe":
            pol_posm = [
                [(m + d // 2, m - d // 2) for m in range(0, M + 1) if m - d // 2 >= 0]
                for d in range(0, L + 1, 2)
            ]
            if L > 2 * M:
                pol_posm += [
                    [(l - m, m) for m in range(0, M + 1)]
                    for l in range(2 * M, L + 1, 2)
                ]

        pol = [
            [(l, m), (l, -m)] if m != 0 else [(l, m)] for l, m in flatten_list(pol_posm)
        ]
        pol = np.array(flatten_list(pol))
        num_pol = len(pol)

        pol = np.tile(pol, (2 * N + 1, 1))
        tor = np.atleast_2d(
            np.tile(np.arange(-N, N + 1), (num_pol, 1)).flatten(order="f")
        ).T
        return np.unique(np.hstack([pol, tor]), axis=0)

    def evaluate(self, grid, derivatives=np.array([0, 0, 0]), modes=None):
        """Evaluate basis functions at specified nodes.

        Parameters
        ----------
        grid : Grid or ndarray of float, size(num_nodes,3)
            Node coordinates, in (rho,theta,zeta).
        derivatives : ndarray of int, shape(num_derivatives,3)
            Order of derivatives to compute in (rho,theta,zeta).
        modes : ndarray of int, shape(num_modes,3), optional
            Basis modes to evaluate (if None, full basis is used).

        Returns
        -------
        y : ndarray, shape(num_nodes,num_modes)
            Basis functions evaluated at nodes.

        """
        if not isinstance(grid, _Grid):
            grid = Grid(grid, sort=False, jitable=True)
        if modes is None:
            modes = self.modes
            lmidx = self.unique_LM_idx
            midx = self.unique_M_idx
            nidx = self.unique_N_idx
            lmoutidx = self.inverse_LM_idx
            moutidx = self.inverse_M_idx
            noutidx = self.inverse_N_idx
        else:
            lmidx = lmoutidx = np.arange(len(modes))
            midx = moutidx = np.arange(len(modes))
            nidx = noutidx = np.arange(len(modes))
        if not len(modes):
            return np.array([]).reshape((grid.num_nodes, 0))

        r, t, z = grid.nodes.T
        _, m, n = modes.T
        lm = modes[:, :2]

        try:
            ridx = grid.unique_rho_idx
            routidx = grid.inverse_rho_idx
        except AttributeError:
            ridx = routidx = np.arange(grid.num_nodes)
        try:
            tidx = grid.unique_theta_idx
            toutidx = grid.inverse_theta_idx
        except AttributeError:
            tidx = toutidx = np.arange(grid.num_nodes)
        try:
            zidx = grid.unique_zeta_idx
            zoutidx = grid.inverse_zeta_idx
        except AttributeError:
            zidx = zoutidx = np.arange(grid.num_nodes)

        r = r[ridx]
        t = t[tidx]
        z = z[zidx]
        lm = lm[lmidx]
        m = m[midx]
        n = n[nidx]

        radial = zernike_radial(r[:, np.newaxis], lm[:, 0], lm[:, 1], dr=derivatives[0])
        poloidal = fourier(t[:, np.newaxis], m, dt=derivatives[1])
        toroidal = fourier(z[:, np.newaxis], n, NFP=self.NFP, dt=derivatives[2])

        radial = radial[routidx][:, lmoutidx]
        poloidal = poloidal[toutidx][:, moutidx]
        toroidal = toroidal[zoutidx][:, noutidx]

        return radial * poloidal * toroidal

    def change_resolution(self, L, M, N, NFP=None, sym=None):
        """Change resolution of the basis to the given resolutions.

        Parameters
        ----------
        L : int
            Maximum radial resolution.
        M : int
            Maximum poloidal resolution.
        N : int
            Maximum toroidal resolution.
        NFP : int
            Number of field periods.
        sym : bool
            Whether to enforce stellarator symmetry.

        Returns
        -------
        None

        """
        NFP = check_posint(NFP, "NFP")
        self._NFP = NFP if NFP is not None else self.NFP
        if (
            L != self.L
            or M != self.M
            or N != self.N
            or (sym is not None and sym != self.sym)
        ):
            self._L = check_nonnegint(L, "L", False)
            self._M = check_nonnegint(M, "M", False)
            self._N = check_nonnegint(N, "N", False)
            self._sym = sym if sym is not None else self.sym
            self._modes = self._get_modes(
                self.L, self.M, self.N, spectral_indexing=self.spectral_indexing
            )
            self._set_up()


class BSplineDoubleFourierBasis(_Basis):
    """3D basis: radial B-splines times a double Fourier series.

    The radial functions for each poloidal mode number m are linear combinations
    of clamped B-splines of degree ``degree`` on ``L`` radial intervals. The
    combinations are chosen such that each Fourier mode is regular at the
    magnetic axis: on the first interval the radial function for mode m is
    rho^|m| (a_0 + a_1 rho^2 + ...) up to the spline degree, and is identically
    zero there if |m| > degree (the same conditions GVEC imposes, see
    Lewis & Bellan 1990). The basis therefore needs no extra axis constraints.

    Parameters
    ----------
    L : int
        Number of radial intervals (elements).
    M : int
        Maximum poloidal resolution.
    N : int
        Maximum toroidal resolution.
    NFP : int
        Number of field periods.
    sym : {``'cos'``, ``'sin'``, ``False``}
        * ``'cos'`` for cos(m*t-n*z) symmetry
        * ``'sin'`` for sin(m*t-n*z) symmetry
        * ``False`` for no symmetry (Default)
    degree : int
        Polynomial degree of the B-splines. Default 5.
    knots : array-like, optional
        Break points in rho, increasing from 0 to 1, length L+1.
        Defaults to uniform spacing in rho.
    axis_power : int or ``'full'``
        Largest power of rho that is factored out of each Fourier mode: the radial
        functions of mode m are rho^k times splines, with k = min(|m|, axis_power),
        and the splines carry the remaining axis conditions for |m| - k.
        ``0`` (default) imposes everything through the splines, so modes with
        |m| > degree vanish on the first interval. ``'full'`` uses k = |m| for
        every mode, so no mode has such a dead zone.
    radial_cut : float
        Drop, for each poloidal mode m, the radial functions whose support ends at
        or inside rho = radial_cut * |m| / M, so high-m modes (which behave like
        rho^|m| and are tiny near the axis) get fewer radial functions, as in
        Zernike. The function that sets the boundary value is always kept.
        Default 0 (keep all). Pair with a collocation grid whose poloidal resolution
        falls off toward the axis in the same way (see ``SplineConcentricGrid``).

    """

    _io_attrs_ = _Basis._io_attrs_ + [
        "_degree",
        "_knots",
        "_axis_power",
        "_radial_cut",
    ]
    # tells Transform that the (l=0, m=0) radial function is not the constant 1
    _radial_l0m0_not_one = True
    _static_attrs = _Basis._static_attrs + [
        "_degree",
        "_axis_power",
        "_radial_cut",
        "_drop",
    ]

    _fft_poloidal = True
    _fft_toroidal = True

    def __init__(
        self,
        L,
        M,
        N,
        NFP=1,
        sym=False,
        degree=5,
        knots=None,
        axis_power=0,
        radial_cut=0.0,
    ):
        self._L = check_posint(L, "L", False)
        self._M = check_nonnegint(M, "M", False)
        self._N = check_nonnegint(N, "N", False)
        self._NFP = check_posint(NFP, "NFP", False)
        self._sym = bool(sym) if not sym else str(sym)
        self._spectral_indexing = "linear"
        self._degree = check_posint(degree, "degree", False)
        if knots is None:
            knots = np.linspace(0, 1, self._L + 1)
        knots = np.asarray(knots, dtype=float)
        assert knots.size == self._L + 1, "knots must have length L+1"
        assert knots[0] == 0 and knots[-1] == 1 and np.all(np.diff(knots) > 0)
        self._knots = knots
        self._axis_power = (
            int(self._M) if axis_power == "full" else check_nonnegint(axis_power)
        )
        self._radial_cut = float(radial_cut)
        assert self._radial_cut >= 0, "radial_cut must be nonnegative"
        self._set_up_radial()
        self._modes = self._get_modes(L=self.L, M=self.M, N=self.N)
        super().__init__()

    def _set_up(self):
        if getattr(self, "_axis_power", None) is None:
            self._axis_power = 0
        self._axis_power = int(self._axis_power)
        self._degree = int(self._degree)
        self._radial_cut = float(getattr(self, "_radial_cut", 0.0))
        self._knots = np.asarray(self._knots, dtype=float)
        self._set_up_radial()
        super()._set_up()

    def _set_up_radial(self):
        """Precompute piecewise polynomial coeffs and axis-regular combinations."""
        from scipy.interpolate import BSpline
        from scipy.linalg import null_space

        p, L, brk = self._degree, self._L, self._knots
        nb = L + p  # number of raw B-splines
        t = np.concatenate([np.zeros(p), brk, np.ones(p)])
        spl = BSpline(t, np.eye(nb), p)
        # local Taylor coefficients of every B-spline on every interval,
        # shape (L, p+1, nb): B_i(rho) = sum_k P[e,k,i] (rho - brk[e])^k
        self._ppoly = np.stack(
            [
                np.stack([spl(brk[e], nu=k) / factorial(k) for k in range(p + 1)])
                for e in range(L)
            ]
        )
        # derivative j of the first p+1 B-splines at the axis, shape (p+1, p+1)
        D = self._ppoly[0, :, : p + 1] * np.array(
            [factorial(k) for k in range(p + 1)]
        )[:, None]
        # combination matrices C[m], shape (nb, num_radial(m)), m = 0...p+1
        C = np.zeros((p + 2, nb, nb))
        num_radial = np.zeros(p + 2, dtype=int)
        for m in range(p + 2):
            # zero all derivatives j<m and all j with parity different from m
            rows = [j for j in range(p + 1) if (j < m) or ((j - m) % 2 == 1)]
            # rows are scaled so the rank is found reliably for high degrees
            Dr = D[rows] / np.abs(D[rows]).max(axis=1, keepdims=True)
            ns = null_space(Dr) if len(rows) else np.eye(p + 1)
            nfree = ns.shape[1]
            assert nfree == (((p - m) // 2 + 1) if m <= p else 0)
            if nfree:
                # deterministic, well scaled combination: order by lowest B-spline
                q, _ = np.linalg.qr(ns[::-1])
                ns = q[::-1]
                ns = ns * np.sign(ns[np.argmax(np.abs(ns), axis=0), np.arange(nfree)])
            C[m, : p + 1, :nfree] = ns
            nrest = nb - (p + 1)
            C[m, p + 1 :, nfree : nfree + nrest] = np.eye(nrest)
            num_radial[m] = nfree + nrest
        self._C = C
        self._num_radial = num_radial
        # number of leading radial functions dropped for each |m| (radial_cut)
        drop = np.zeros(self._M + 1, dtype=int)
        cut = getattr(self, "_radial_cut", 0.0)
        if cut > 0 and self._M > 0:
            for m in range(1, self._M + 1):
                nr = int(self._num_radial_full(m))
                _, last = self._radial_support_full(np.arange(nr), np.full(nr, m))
                end = brk[last + 1]
                n = int(np.sum(end <= cut * m / self._M + 1e-12))
                drop[m] = min(n, nr - 1)
        self._drop = tuple(int(d) for d in drop)
    @property
    def degree(self):
        """int: Polynomial degree of the radial B-splines."""
        return self._degree

    @property
    def knots(self):
        """ndarray: Radial break points."""
        return self._knots

    @property
    def axis_power(self):
        """int: Largest power of rho factored out of the radial functions."""
        return self._axis_power

    def _split_m(self, m):
        """Power of rho factored out, and index of the spline axis condition."""
        m = np.abs(m)
        k = np.minimum(m, self._axis_power)
        return k, np.minimum(m - k, self._degree + 1)

    @property
    def radial_cut(self):
        """float: Radial cut factor for the inner functions of high-m modes."""
        return self._radial_cut

    def _num_radial_full(self, m):
        return self._num_radial[self._split_m(m)[1]]

    def _shift_l(self, l, m):
        """Index of each function among the radial functions before dropping."""
        drop = getattr(self, "_drop", None)
        if drop is None:
            return l
        return l + np.asarray(drop, dtype=int)[np.abs(np.asarray(m, dtype=int))]

    def num_radial(self, m):
        """Number of radial basis functions for poloidal mode number m."""
        n = self._num_radial_full(m)
        drop = getattr(self, "_drop", None)
        if drop is None:
            return n
        return n - np.asarray(drop, dtype=int)[np.abs(np.asarray(m, dtype=int))]

    def radial_support(self, l, m):
        """First and last (inclusive) radial interval where each function is nonzero."""
        l = np.atleast_1d(l).astype(int)
        m = np.atleast_1d(m).astype(int)
        return self._radial_support_full(self._shift_l(l, m), m)

    def _radial_support_full(self, l, m):
        p = self._degree
        l = np.atleast_1d(l).astype(int)
        mc = self._split_m(np.atleast_1d(m).astype(int))[1]
        nfree = self._num_radial[mc] - (self._L - 1)
        raw = p + 1 + (l - nfree)  # index of the raw B-spline, if not an axis combo
        first = np.where(l < nfree, 0, raw - p)
        last = np.where(l < nfree, p, raw)
        return np.clip(first, 0, self._L - 1), np.clip(last, 0, self._L - 1)

    def _get_modes(self, L, M, N):
        """Get mode numbers [l,m,n]; l indexes the radial functions for each m."""
        modes = []
        for m in range(-M, M + 1):
            for l in range(int(self.num_radial(m))):
                for n in range(-N, N + 1):
                    modes.append([l, m, n])
        return np.array(modes).reshape((-1, 3))

    def radial(self, r, l, m, dr=0):
        """Evaluate radial basis functions.

        Parameters
        ----------
        r : ndarray, shape(K,)
            Radial coordinates.
        l, m : ndarray of int, shape(J,)
            Radial index and poloidal mode number of each function.
        dr : int
            Order of radial derivative.

        Returns
        -------
        y : ndarray, shape(K,J)

        """
        p = self._degree
        r = jnp.atleast_1d(jnp.asarray(r, dtype=float))
        l = np.atleast_1d(l).astype(int)
        m = np.atleast_1d(m).astype(int)
        l = self._shift_l(l, m)
        k, mc = self._split_m(m)
        W = jnp.asarray(self._C[mc, :, l].T)  # (nb, J)
        brk = jnp.asarray(self._knots)
        e = jnp.clip(jnp.searchsorted(brk, r, side="right") - 1, 0, self._L - 1)
        x = r - brk[e]
        ppoly = jnp.asarray(self._ppoly)[e]

        def spline(d):
            """d-th derivative of the spline part, shape (K, J)."""
            if d > p:
                return jnp.zeros((r.size, l.size))
            kk = np.arange(d, p + 1)
            fac = np.array([factorial(i) / factorial(i - d) for i in kk])
            xp = x[:, None] ** (kk - d) * fac
            return jnp.einsum("ik,ikj->ij", xp, ppoly[:, d:, :]) @ W

        if not np.any(k):
            return spline(dr)
        # Leibniz rule for rho^k * spline
        out = 0
        for j in range(dr + 1):
            kj = k - j
            coef = np.where(kj >= 0, 1.0, 0.0)
            for i in range(j):
                coef = coef * (k - i)
            power = coef * r[:, None] ** np.maximum(kj, 0)  # d^j/drho^j rho^k
            out = out + _binom(dr, j) * power * spline(dr - j)
        return out

    def evaluate(self, grid, derivatives=np.array([0, 0, 0]), modes=None):
        """Evaluate basis functions at specified nodes.

        Parameters
        ----------
        grid : Grid or ndarray of float, size(num_nodes,3)
            Node coordinates, in (rho,theta,zeta).
        derivatives : ndarray of int, shape(num_derivatives,3)
            Order of derivatives to compute in (rho,theta,zeta).
        modes : ndarray of in, shape(num_modes,3), optional
            Basis modes to evaluate (if None, full basis is used).

        Returns
        -------
        y : ndarray, shape(num_nodes,num_modes)
            Basis functions evaluated at nodes.

        """
        if not isinstance(grid, _Grid):
            grid = Grid(grid, sort=False, jitable=True)
        if modes is None:
            modes = self.modes
            midx = self.unique_M_idx
            nidx = self.unique_N_idx
            moutidx = self.inverse_M_idx
            noutidx = self.inverse_N_idx
        else:
            midx = moutidx = np.arange(len(modes))
            nidx = noutidx = np.arange(len(modes))
        if not len(modes):
            return np.array([]).reshape((grid.num_nodes, 0))

        r, t, z = grid.nodes.T
        l, m, n = np.asarray(modes).T

        try:
            ridx = grid.unique_rho_idx
            routidx = grid.inverse_rho_idx
        except AttributeError:
            ridx = routidx = np.arange(grid.num_nodes)
        try:
            tidx = grid.unique_theta_idx
            toutidx = grid.inverse_theta_idx
        except AttributeError:
            tidx = toutidx = np.arange(grid.num_nodes)
        try:
            zidx = grid.unique_zeta_idx
            zoutidx = grid.inverse_zeta_idx
        except AttributeError:
            zidx = zoutidx = np.arange(grid.num_nodes)

        r = r[ridx]
        t = t[tidx]
        z = z[zidx]

        radial = self.radial(r, l, m, dr=derivatives[0])
        poloidal = fourier(t[:, np.newaxis], m[midx], 1, derivatives[1])
        toroidal = fourier(z[:, np.newaxis], n[nidx], self.NFP, derivatives[2])

        radial = radial[routidx]
        poloidal = poloidal[toutidx][:, moutidx]
        toroidal = toroidal[zoutidx][:, noutidx]

        return radial * poloidal * toroidal

    def change_resolution(self, L, M, N, NFP=None, sym=None):
        """Change resolution of the basis (uniform knots are regenerated)."""
        NFP = check_posint(NFP, "NFP")
        self._NFP = NFP if NFP is not None else self.NFP
        if (
            L != self.L
            or M != self.M
            or N != self.N
            or (sym is not None and sym != self.sym)
        ):
            if L != self.L:
                self._knots = np.linspace(0, 1, L + 1)
            self._L = check_posint(L, "L", False)
            self._M = check_nonnegint(M, "M", False)
            self._N = check_nonnegint(N, "N", False)
            self._sym = sym if sym is not None else self.sym
            self._set_up_radial()
            self._modes = self._get_modes(self.L, self.M, self.N)
            super()._set_up()

    def __hash__(self):
        """Get the hash of the object."""
        return hash(
            (
                super().__hash__(),
                self._degree,
                self._axis_power,
                self._knots.tobytes(),
                self._radial_cut,
            )
        )

    def __eq__(self, other):
        """Check if two basis objects are equal."""
        return (
            super().__eq__(other)
            and self.degree == other.degree
            and self.axis_power == other.axis_power
            and self.radial_cut == other.radial_cut
            and np.array_equal(self.knots, other.knots)
        )


class ChebyshevPolynomial(_Basis):
    """Shifted Chebyshev polynomial of the first kind.

    Parameters
    ----------
    L : int
        Maximum radial resolution.

    """

    _fft_poloidal = True  # trivially true
    _fft_toroidal = True

    def __init__(self, L):
        self._L = check_nonnegint(L, "L", False)
        self._M = 0
        self._N = 0
        self._NFP = 1
        self._sym = False
        self._spectral_indexing = "linear"

        self._modes = self._get_modes(L=self.L)

        super().__init__()

    def _get_modes(self, L):
        """Get mode numbers for shifted Chebyshev polynomials of the first kind.

        Parameters
        ----------
        L : int
            Maximum radial resolution.

        Returns
        -------
        modes : ndarray of int, shape(num_modes,3)
            Array of mode numbers [l,m,n].
            Each row is one basis function with modes (l,m,n).

        """
        l = np.arange(L + 1)
        z = np.zeros_like(l)
        return np.array([l, z, z]).T

    def evaluate(self, grid, derivatives=np.array([0, 0, 0]), modes=None):
        """Evaluate basis functions at specified nodes.

        Parameters
        ----------
        grid : Grid or ndarray of float, size(num_nodes,3)
            Node coordinates, in (rho,theta,zeta).
        derivatives : ndarray of int, shape(num_derivatives,3)
            Order of derivatives to compute in (rho,theta,zeta).
        modes : ndarray of in, shape(num_modes,3), optional
            Basis modes to evaluate (if None, full basis is used)
        unique : bool, optional
            whether to reduce workload by only calculating for unique values of nodes,
            modes can be faster, but doesn't work with jit or autodiff

        Returns
        -------
        y : ndarray, shape(num_nodes,num_modes)
            basis functions evaluated at nodes

        """
        if not isinstance(grid, _Grid):
            grid = Grid(grid, sort=False, jitable=True)
        if modes is None:
            modes = self.modes
            lidx = self.unique_L_idx
            loutidx = self.inverse_L_idx
        else:
            lidx = loutidx = np.arange(len(modes))
        if (derivatives[1] != 0) or (derivatives[2] != 0):
            return jnp.zeros((grid.num_nodes, modes.shape[0]))
        if not len(modes):
            return np.array([]).reshape((grid.num_nodes, 0))

        r = grid.nodes[:, 0]
        l = modes[:, 0]

        try:
            ridx = grid.unique_rho_idx
            routidx = grid.inverse_rho_idx
        except AttributeError:
            ridx = routidx = np.arange(grid.num_nodes)

        r = r[ridx]
        l = l[lidx]

        radial = chebyshev(r[:, np.newaxis], l, dr=derivatives[0])
        radial = radial[routidx, :][:, loutidx]

        return radial

    def change_resolution(self, L):
        """Change resolution of the basis to the given resolution.

        Parameters
        ----------
        L : int
            Maximum radial resolution.

        """
        if L != self.L:
            self._L = check_nonnegint(L, "L", False)
            self._modes = self._get_modes(self.L)
            self._set_up()


def radial_part(basis, rho):
    """Radial part of every mode of a 3D flux surface basis at a single radius.

    Parameters
    ----------
    basis : FourierZernikeBasis or BSplineDoubleFourierBasis
        Basis for R, Z or lambda.
    rho : float
        Radial coordinate to evaluate at.

    Returns
    -------
    y : ndarray, shape(basis.num_modes,)
        Radial part of each basis function at rho.

    """
    l, m = basis.modes[:, 0], basis.modes[:, 1]
    if isinstance(basis, BSplineDoubleFourierBasis):
        return np.asarray(basis.radial(rho, l, m))[0]
    return np.asarray(zernike_radial(rho, l, m))


def polyder_vec(p, m, exact=False):
    """Vectorized version of polyder.

    For differentiating multiple polynomials of the same degree

    Parameters
    ----------
    p : ndarray, shape(N,M)
        polynomial coefficients. Each row is 1 polynomial, in descending powers of x,
        each column is a power of x
    m : int >=0
        order of derivative
    exact : bool
        Whether to use exact integer arithmetic (not compatible with JAX, but may be
        needed for very high degree polynomials)

    Returns
    -------
    der : ndarray, shape(N,M)
        polynomial coefficients for derivative in descending order

    """
    if exact:
        return _polyder_exact(p, m)
    else:
        return _polyder_jax(p, m)


def _polyder_exact(p, m):
    m = np.asarray(m, dtype=int)  # order of derivative
    p = np.atleast_2d(p)
    order = p.shape[1] - 1

    D = np.arange(order, -1, -1)
    num = np.array([factorial(i) for i in D], dtype=object)
    den = np.array([factorial(max(i - m, 0)) for i in D], dtype=object)
    D = (num // den).astype(p.dtype)

    p = np.roll(D * p, m, axis=1)
    idx = np.arange(p.shape[1])
    p = np.where(idx < m, 0, p)
    return p


@jit
def _polyder_jax(p, m):
    p = jnp.atleast_2d(jnp.asarray(p))
    m = jnp.asarray(m).astype(int)
    order = p.shape[1] - 1
    D = jnp.arange(order, -1, -1)

    def body(i, Di):
        return Di * jnp.maximum(D - i, 1)

    D = fori_loop(0, m, body, jnp.ones_like(D))

    p = jnp.roll(D * p, m, axis=1)
    idx = jnp.arange(p.shape[1])
    p = jnp.where(idx < m, 0, p)

    return p


def polyval_vec(p, x, prec=None):
    """Evaluate a polynomial at specific values.

    Vectorized for evaluating multiple polynomials of the same degree.

    Parameters
    ----------
    p : ndarray, shape(N,M)
        Array of coefficient for N polynomials of order M.
        Each row is one polynomial, given in descending powers of x.
    x : ndarray, shape(K,)
        A number, or 1d array of numbers at
        which to evaluate p. If greater than 1d it is flattened.
    prec : int, optional
        precision to use, in number of decimal places. Default is
        double precision (~16 decimals) which should be enough for
        most cases with L <= 24

    Returns
    -------
    y : ndarray, shape(N,K)
        polynomials evaluated at x.
        Each row corresponds to a polynomial, each column to a value of x

    """
    if prec is not None and prec > 18:
        return _polyval_exact(p, x, prec)
    else:
        return _polyval_jax(p, x)


def _polyval_exact(p, x, prec):
    p = np.atleast_2d(p)
    x = np.atleast_1d(x).flatten()
    mpmath.mp.dps = prec
    y = np.array([np.asarray(mpmath.polyval(list(pi), x)) for pi in p])
    return y.astype(float)


@jit
def _polyval_jax(p, x):
    p = jnp.atleast_2d(jnp.asarray(p))
    x = jnp.atleast_1d(jnp.asarray(x)).flatten()
    npoly = p.shape[0]  # number of polynomials
    order = p.shape[1]  # order of polynomials
    nx = len(x)  # number of coordinates
    y = jnp.zeros((npoly, nx))

    def body(k, y):
        return y * x + jnp.atleast_2d(p[:, k]).T

    y = fori_loop(0, order, body, y)

    return y.astype(float)


def zernike_radial_coeffs(l, m, exact=True):
    """Polynomial coefficients for radial part of zernike basis.

    The for loop ranges from m to l+1 in steps of 2, as opposed to the
    formula in the zernike_eval notebook. This is to make the coeffs array in
    ascending powers of r, which is more natural for polynomial evaluation.
    So, one should substitute s=(l-k)/s in the formula in the notebook to get
    the coding implementation below.

                                 (-1)^((l-k)/2) * ((l+k)/2)!
    R_l^m(r) = sum_{k=m}^l  -------------------------------------
                             ((l-k)/2)! * ((k+m)/2)! * ((k-m)/2)!

    Parameters
    ----------
    l : ndarray of int, shape(K,)
        radial mode number(s)
    m : ndarray of int, shape(K,)
        azimuthal mode number(s)
    exact : bool
        whether to return exact coefficients with `object` dtype
        or return integer or floating point approximation

    Returns
    -------
    coeffs : ndarray
        Polynomial coefficients for Zernike polynomials, in descending powers of r.

    Notes
    -----
    Integer representation is exact up to l~54, so leaving `exact` arg as False
    can speed up evaluation with no loss in accuracy
    """
    l = np.atleast_1d(l).astype(int)
    m = np.atleast_1d(np.abs(m)).astype(int)
    lm = np.vstack([l, m]).T
    # for modest to large arrays, faster to find unique values and
    # only evaluate those
    lms, idx = np.unique(lm, return_inverse=True, axis=0)

    npoly = len(lms)
    lmax = np.max(lms[:, 0])
    coeffs = np.zeros((npoly, lmax + 1), dtype=object)
    lm_even = ((lms[:, 0] - lms[:, 1]) % 2 == 0)[:, np.newaxis]
    for ii in range(npoly):
        ll = lms[ii, 0]
        mm = lms[ii, 1]
        for s in range(mm, ll + 1, 2):
            # Zernike polynomials can also be written in the form of [1] which
            # states that the coefficients are given by the binomial coefficients
            # hence they are all integers. So, we can use exact arithmetic with integer
            # division instead of floating point division.
            # [1]https://en.wikipedia.org/wiki/Zernike_polynomials#Other_representations
            coeffs[ii, s] = (
                int((-1) ** ((ll - s) // 2)) * factorial((ll + s) // 2)
            ) // (
                factorial((ll - s) // 2)
                * factorial((s + mm) // 2)
                * factorial((s - mm) // 2)
            )
    c = np.fliplr(np.where(lm_even, coeffs, 0))
    if not exact:
        try:
            c = c.astype(int)
        except OverflowError:
            c = c.astype(float)
    c = c[idx]
    return c


def zernike_radial_poly(r, l, m, dr=0, exact="auto"):
    """Radial part of zernike polynomials.

    Evaluates basis functions using numpy to
    exactly compute the polynomial coefficients
    and Horner's method for low resolution,
    or extended precision arithmetic for high resolution.
    Faster for low resolution, but not differentiable.

    Parameters
    ----------
    r : ndarray, shape(N,)
        radial coordinates to evaluate basis
    l : ndarray of int, shape(K,)
        radial mode number(s)
    m : ndarray of int, shape(K,)
        azimuthal mode number(s)
    dr : int
        order of derivative (Default = 0)
    exact : {"auto", True, False}
        Whether to use exact/extended precision arithmetic. Slower but more accurate.
        "auto" will use higher accuracy when needed.

    Returns
    -------
    y : ndarray, shape(N,K)
        basis function(s) evaluated at specified points

    """
    if exact == "auto":
        exact = np.max(l) > 54
    if exact:
        # this should give accuracy of ~1e-10 in the eval'd polynomials
        lmax = np.max(l)
        prec = int(0.4 * lmax + 8.4)
    else:
        prec = None
    coeffs = zernike_radial_coeffs(l, m, exact=exact)
    coeffs = polyder_vec(coeffs, dr, exact=exact)
    return polyval_vec(coeffs, r, prec=prec).T


@functools.partial(jit, static_argnums=3)
def zernike_radial(r, l, m, dr=0):
    """Radial part of zernike polynomials.

    Evaluates basis functions using JAX and a stable
    evaluation scheme based on jacobi polynomials and
    binomial coefficients. Generally faster for L>24
    and differentiable, but slower for low resolution.

    Parameters
    ----------
    r : ndarray, shape(N,)
        radial coordinates to evaluate basis
    l : ndarray of int, shape(K,)
        radial mode number(s)
    m : ndarray of int, shape(K,)
        azimuthal mode number(s)
    dr : int
        order of derivative (Default = 0)

    Returns
    -------
    y : ndarray, shape(N,K)
        basis function(s) evaluated at specified points

    """
    m = jnp.abs(m).astype(float)
    alpha = m
    beta = 0
    n = (l - m) // 2
    s = (-1) ** n
    jacobi_arg = 1 - 2 * r**2
    if dr == 0:
        out = r**m * _jacobi(n, alpha, beta, jacobi_arg, 0)
    elif dr == 1:
        f = _jacobi(n, alpha, beta, jacobi_arg, 0)
        df = _jacobi(n, alpha, beta, jacobi_arg, 1)
        out = m * r ** jnp.maximum(m - 1, 0) * f - 4 * r ** (m + 1) * df
    elif dr == 2:
        f = _jacobi(n, alpha, beta, jacobi_arg, 0)
        df = _jacobi(n, alpha, beta, jacobi_arg, 1)
        d2f = _jacobi(n, alpha, beta, jacobi_arg, 2)
        out = (
            (m - 1) * m * r ** jnp.maximum(m - 2, 0) * f
            - 4 * (2 * m + 1) * r**m * df
            + 16 * r ** (m + 2) * d2f
        )
    elif dr == 3:
        f = _jacobi(n, alpha, beta, jacobi_arg, 0)
        df = _jacobi(n, alpha, beta, jacobi_arg, 1)
        d2f = _jacobi(n, alpha, beta, jacobi_arg, 2)
        d3f = _jacobi(n, alpha, beta, jacobi_arg, 3)
        out = (
            (m - 2) * (m - 1) * m * r ** jnp.maximum(m - 3, 0) * f
            - 12 * m**2 * r ** jnp.maximum(m - 1, 0) * df
            + 48 * (m + 1) * r ** (m + 1) * d2f
            - 64 * r ** (m + 3) * d3f
        )
    elif dr == 4:
        f = _jacobi(n, alpha, beta, jacobi_arg, 0)
        df = _jacobi(n, alpha, beta, jacobi_arg, 1)
        d2f = _jacobi(n, alpha, beta, jacobi_arg, 2)
        d3f = _jacobi(n, alpha, beta, jacobi_arg, 3)
        d4f = _jacobi(n, alpha, beta, jacobi_arg, 4)
        out = (
            (m - 3) * (m - 2) * (m - 1) * m * r ** jnp.maximum(m - 4, 0) * f
            - 8 * m * (2 * m**2 - 3 * m + 1) * r ** jnp.maximum(m - 2, 0) * df
            + 48 * (2 * m**2 + 2 * m + 1) * r**m * d2f
            - 128 * (2 * m + 3) * r ** (m + 2) * d3f
            + 256 * r ** (m + 4) * d4f
        )
    else:
        raise NotImplementedError(
            "Analytic radial derivatives of Zernike polynomials for order>4 "
            + "have not been implemented."
        )
    return s * jnp.where((l - m) % 2 == 0, out, 0.0)


def power_coeffs(l):
    """Power series coefficients.

    Parameters
    ----------
    l : ndarray of int, shape(K,)
        radial mode number(s)

    Returns
    -------
    coeffs : ndarray, shape(l+1,)

    """
    l = np.atleast_1d(l).astype(int)
    npoly = len(l)  # number of polynomials
    order = np.max(l)  # order of polynomials
    coeffs = np.zeros((npoly, order + 1))
    coeffs[range(npoly), l] = 1
    return coeffs


def powers(rho, l, dr=0):
    """Power series.

    Parameters
    ----------
    rho : ndarray, shape(N,)
        radial coordinates to evaluate basis
    l : ndarray of int, shape(K,)
        radial mode number(s)
    dr : int
        order of derivative (Default = 0)

    Returns
    -------
    y : ndarray, shape(N,K)
        basis function(s) evaluated at specified points

    """
    coeffs = power_coeffs(l)
    coeffs = polyder_vec(np.fliplr(coeffs), dr)
    return polyval_vec(coeffs, rho).T


@functools.partial(jit, static_argnums=2)
def chebyshev(r, l, dr=0):
    """Shifted Chebyshev polynomial.

    Parameters
    ----------
    r : ndarray, shape(N,)
        radial coordinates to evaluate basis
    l : ndarray of int, shape(K,)
        radial mode number(s)
    dr : int
        order of derivative (Default = 0)

    Returns
    -------
    y : ndarray, shape(N,K)
        basis function(s) evaluated at specified points

    """
    r, l = map(jnp.asarray, (r, l))
    x = 2 * r - 1  # shift
    if dr == 0:
        return jnp.cos(l * jnp.arccos(x))
    else:
        # dy/dr = dy/dx * dx/dr = dy/dx * 2
        raise NotImplementedError(
            "Analytic radial derivatives of Chebyshev polynomials "
            + "have not been implemented."
        )


@jit
def fourier(theta, m, NFP=1, dt=0):
    """Fourier series.

    Parameters
    ----------
    theta : ndarray, shape(N,)
        poloidal/toroidal coordinates to evaluate basis
    m : ndarray of int, shape(K,)
        poloidal/toroidal mode number(s)
    NFP : int
        number of field periods (Default = 1)
    dt : int
        order of derivative (Default = 0)

    Returns
    -------
    y : ndarray, shape(N,K)
        basis function(s) evaluated at specified points

    """
    theta, m, NFP, dt = map(jnp.asarray, (theta, m, NFP, dt))
    m_pos = (m >= 0).astype(int)
    m_abs = jnp.abs(m) * NFP
    shift = m_pos * jnp.pi / 2 + dt * jnp.pi / 2
    return m_abs**dt * jnp.sin(m_abs * theta + shift)


def zernike_norm(l, m):
    """Norm of a Zernike polynomial with l, m indexing.

    Parameters
    ----------
    l,m : int
        radial and azimuthal mode numbers.

    Returns
    -------
    norm : float
        the integral (Z^m_l)^2 r dr dt, r=[0,1], t=[0,2*pi]

    """
    return np.sqrt((2 * (l + 1)) / (np.pi * (1 + int(m == 0))))


@jit
@jnp.vectorize
def _binom(n, k):
    """Binomial coefficient.

    Implementation is only correct for positive integer n,k and n>=k

    Parameters
    ----------
    n : int, array-like
        number of things to choose from
    k : int, array-like
        number of things chosen

    Returns
    -------
    val : int, float, array-like
        number of possible combinations
    """
    # adapted from scipy:
    # https://github.com/scipy/scipy/blob/701ffcc8a6f04509d115aac5e5681c538b5265a2/
    # scipy/special/orthogonal_eval.pxd#L68

    n, k = map(jnp.asarray, (n, k))

    def _binom_body_fun(i, b_n):
        b, n = b_n
        num = n + 1 - i
        den = i
        return (b * num / den, n)

    kx = k.astype(int)
    b, n = fori_loop(1, 1 + kx, _binom_body_fun, (1.0, n))
    return b


@functools.partial(custom_jvp, nondiff_argnums=(4,))
@jit
@jnp.vectorize
def _jacobi(n, alpha, beta, x, dx=0):
    """Jacobi polynomial evaluation.

    Implementation is only correct for non-negative integer coefficients,
    returns 0 otherwise.

    Parameters
    ----------
    n : int, array_like
        Degree of the polynomial.
    alpha : int, array_like
        Parameter
    beta : int, array_like
        Parameter
    x : float, array_like
        Points at which to evaluate the polynomial

    Returns
    -------
    P : ndarray
        Values of the Jacobi polynomial
    """
    # adapted from scipy:
    # https://github.com/scipy/scipy/blob/701ffcc8a6f04509d115aac5e5681c538b5265a2/
    # scipy/special/orthogonal_eval.pxd#L144

    def _jacobi_body_fun(kk, d_p_a_b_x):
        d, p, alpha, beta, x = d_p_a_b_x
        k = kk + 1.0
        t = 2 * k + alpha + beta
        d = (
            (t * (t + 1) * (t + 2)) * (x - 1) * p + 2 * k * (k + beta) * (t + 2) * d
        ) / (2 * (k + alpha + 1) * (k + alpha + beta + 1) * t)
        p = d + p
        return (d, p, alpha, beta, x)

    n, alpha, beta, x = map(jnp.asarray, (n, alpha, beta, x))

    # coefficient for derivative
    coeffs = jnp.array(
        [
            1,
            (alpha + n + 1) / 2,
            (alpha + n + 2) * (alpha + n + 1) / 4,
            (alpha + n + 3) * (alpha + n + 2) * (alpha + n + 1) / 8,
            (alpha + n + 4) * (alpha + n + 3) * (alpha + n + 2) * (alpha + n + 1) / 16,
        ]
    )
    c = coeffs[dx]
    # taking derivative is same as coeff*jacobi but for shifted n,a,b
    n -= dx
    alpha += dx
    beta += dx

    d = (alpha + beta + 2) * (x - 1) / (2 * (alpha + 1))
    p = d + 1
    d, p, alpha, beta, x = fori_loop(
        0, jnp.maximum(n - 1, 0).astype(int), _jacobi_body_fun, (d, p, alpha, beta, x)
    )
    out = _binom(n + alpha, n) * p
    # should be complex for n<0, but it gets replaced elsewhere so just return 0 here
    out = jnp.where(n < 0, 0, out)
    # other edge cases
    out = jnp.where(n == 0, 1.0, out)
    out = jnp.where(n == 1, 0.5 * (2 * (alpha + 1) + (alpha + beta + 2) * (x - 1)), out)
    return c * out


@_jacobi.defjvp
def _jacobi_jvp(dx, x, xdot):
    n, alpha, beta, x = x
    *_, xdot = xdot
    f = _jacobi(n, alpha, beta, x, dx)
    df = _jacobi(n, alpha, beta, x, dx + 1)
    # in theory n, alpha, beta, dx aren't differentiable (they're integers)
    # but marking them as non-diff argnums seems to cause escaped tracer values.
    # probably a more elegant fix, but just setting those derivatives to zero seems
    # to work fine.
    return f, df * xdot
