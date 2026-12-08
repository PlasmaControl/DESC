"""Classes for representing 2D surface coordinates."""

import numpy as np

from desc.backend import jnp
from desc.utils import check_nonnegint, check_posint, errorif, warnif

from ._core import AbstractGrid
from ._utils import _create_linear_nodes


class AbstractGridToroidalSurface(AbstractGrid):
    """Base class for collocation grids along 2D toroidal surfaces."""

    _io_attrs_ = AbstractGrid._io_attrs_ + ["_NFP", "_sym"]

    _static_attrs = AbstractGrid._static_attrs + ["_NFP", "_sym"]

    _coordinates = "_tz"
    _L = 0

    def __repr__(self):
        """str: String form of the object."""
        return (
            type(self).__name__
            + " at "
            + str(hex(id(self)))
            + f" (coordinates={self.coordinates}, M={self.M}, N={self.N}, "
            + f"NFP={self.NFP}, sym={self.sym}, is_meshgrid={self.is_meshgrid})"
        )

    def _set_up(self):
        """Do things after loading."""
        super()._set_up()

        # ensure things that should be ints are ints
        self._NFP = int(self._NFP)

    def _enforce_symmetry(self):
        """Remove unnecessary nodes assuming poloidal symmetry.

        1. Remove nodes with θ > π.
        2. Rescale θ spacing to preserve dθ weight.
           Need to rescale on each θ coordinate curve by a different factor.
           dθ = 2π / number of nodes remaining on that θ curve.
           Nodes on the symmetry line should not be rescaled.

        """
        if not self.sym:
            return
        # indices where θ is off the symmetry line of θ=0 or π
        off_sym_line_idx = self.nodes[:, 1] % np.pi != 0
        off_sym_line_count = np.sum(off_sym_line_idx)
        # indices of nodes to be deleted
        to_delete_idx = self.nodes[:, 1] > np.pi
        to_delete_count = np.sum(to_delete_idx)
        assert 2 * np.pi not in self.nodes[:, 1]
        # The computation of this scale factor assumes
        # 1. number of nodes to delete is constant over zeta
        # 2. number of nodes off symmetry line is constant over zeta
        # 3. uniform poloidal spacing between nodes
        # The first two assumptions let _per_poloidal_curve = _per_rho_surf.
        # The third assumption lets the scale factor be constant over a
        # particular theta curve, so that each node in the open interval
        # (0, π) has its spacing scaled up by the same factor.
        # Nodes at endpoints 0, π should not be scaled.
        scale = off_sym_line_count / (off_sym_line_count - to_delete_count)

        # Scale up all nodes so that their spacing accounts for the node
        # that is their reflection across the symmetry line.
        self._spacing[off_sym_line_idx, 1] *= scale
        self._nodes = self.nodes[~to_delete_idx]
        self._spacing = self.spacing[~to_delete_idx]

    def get_label(self, label):
        """Get general label that specifies the direction of given coordinate label."""
        if label in {"x0", "x1", "x2"}:
            return label
        x1 = {"t": "theta"}[self.coordinates[1]]
        x2 = {"z": "zeta"}[self.coordinates[2]]
        return {"poloidal": "x1", "toroidal": "x2", x1: "x1", x2: "x2"}[label]

    @property
    def bounds(self):
        """Bounds (domain) of coordinates."""
        return ((0, 0), (0, 2 * np.pi), (0, 2 * np.pi))

    @property
    def period(self):
        """Periodicity of coordinates."""
        return (np.inf, 2 * np.pi, 2 * np.pi / self.NFP)

    @property
    def num_theta(self):
        """ndarray: Number of unique theta coordinates."""
        return self.num_x1

    @property
    def num_zeta(self):
        """int: Number of unique zeta coordinates."""
        return self.num_x2

    @property
    def unique_theta_idx(self):
        """ndarray: Indices of unique theta coordinates."""
        return self.unique_x1_idx

    @property
    def unique_zeta_idx(self):
        """ndarray: Indices of unique zeta coordinates."""
        return self.unique_x2_idx

    @property
    def inverse_theta_idx(self):
        """ndarray: Indices that recover the theta coordinates."""
        return self.inverse_x1_idx

    @property
    def inverse_zeta_idx(self):
        """ndarray: Indices that recover the zeta coordinates."""
        return self.inverse_x2_idx

    @property
    def NFP(self):
        """int: Number of (toroidal) field periods."""
        return self.__dict__.setdefault("_NFP", 1)

    @property
    def sym(self):
        """bool: ``True`` for poloidal up/down symmetry, ``False`` otherwise.

        Whether the poloidal domain of this grid is truncated to [0, π] ⊂ [0, 2π)
        to take advantage of poloidal up/down symmetry,
        which is a stronger condition than stellarator symmetry.
        Still, when stellarator symmetry exists, flux surface integrals and
        volume integrals are invariant to this truncation.
        """
        return self.__dict__.setdefault("_sym", False)


class LinearGridToroidalSurface(AbstractGridToroidalSurface):
    """Grid in which the nodes are linearly spaced in the surface coordinate.

    Coordinates (x0,x1,x2) represent (_,theta,zeta).
    The x0 coordinate is unused and filled with values of x0=0.

    Parameters
    ----------
    M : int, optional
        Poloidal grid resolution, for coordinate theta.
    N : int, optional
        Toroidal grid resolution, for coordinate zeta.
    NFP : int
        Number of field periods (Default = 1).
        Change this only if your nodes are placed within one field period
        or should be interpreted as spanning one field period.
    sym : bool
        ``True`` for poloidal up/down symmetry, ``False`` otherwise.
        Default is ``False``.
        Whether to truncate the poloidal domain to [0, π] ⊂ [0, 2π)
        to take advantage of poloidal up/down symmetry,
        which is a stronger condition than stellarator symmetry.
        Still, when stellarator symmetry exists, flux surface integrals and
        volume integrals are invariant to this truncation.
    endpoint : bool
        If True, theta=0 and zeta=0 are duplicated after a full period.
        Should be False for use with FFT. (Default = False).
        This boolean is ignored if an array is given for theta or zeta.
    theta : int or ndarray of float, optional
        Poloidal coordinates (Default = 0.0).
        Alternatively, the number of poloidal coordinates (if an integer).
        Note that an array of values may be reordered in the resulting grid
        due to sorting and/or modding to the periodicity of the coordinate bounds.
    zeta : int or ndarray of float, optional
        Toroidal coordinates (Default = 0.0).
        Alternatively, the number of toroidal coordinates (if an integer).
        Note that an array of values may be reordered in the resulting grid
        due to sorting and/or modding to the periodicity of the coordinate bounds.
    """

    _io_attrs_ = AbstractGridToroidalSurface._io_attrs_ + [
        "_endpoint",
        "_x1_endpoint",
        "_x2_endpoint",
    ]

    _static_attrs = AbstractGridToroidalSurface._static_attrs + ["_endpoint"]

    def __init__(
        self,
        M=None,
        N=None,
        NFP=1,
        sym=False,
        endpoint=False,
        theta=None,
        zeta=None,
    ):
        assert (M is None) or (theta is None), "cannot specify both M and theta"
        assert (N is None) or (zeta is None), "cannot specify both N and zeta"
        self._M = check_nonnegint(M, "M")
        self._N = check_nonnegint(N, "N")
        self._NFP = check_posint(NFP, "NFP", False)
        self._sym = sym
        self._endpoint = bool(endpoint)
        self._is_meshgrid = True
        # these are default values that may get overwritten in _create_nodes
        self._fft_x1 = False
        self._fft_x2 = False
        self._can_fft2 = not sym and not endpoint
        self._x1_endpoint = False
        self._x2_endpoint = False

        self._nodes, self._spacing = self._create_nodes(
            M=M,
            N=N,
            NFP=NFP,
            endpoint=endpoint,
            theta=theta,
            zeta=zeta,
        )
        # symmetry handled in create_nodes()
        self._sort_nodes()
        (
            self._unique_x0_idx,
            self._inverse_x0_idx,
            self._unique_x1_idx,
            self._inverse_x1_idx,
            self._unique_x2_idx,
            self._inverse_x2_idx,
        ) = self._find_unique_inverse_nodes()
        self._weights = self._scale_weights()

        self._M = (
            (self.num_x1 - 1 if self.sym else self.num_x1 // 2)
            if self._M is None
            else self._M
        )
        self._N = self.num_x2 // 2 if self._N is None else self._N

    def _create_nodes(
        self,
        M=None,
        N=None,
        NFP=1,
        endpoint=False,
        theta=0.0,
        zeta=0.0,
    ):
        """Create grid nodes and spacing.

        Parameters
        ----------
        M : int, optional
            Poloidal grid resolution.
        N : int, optional
            Toroidal grid resolution.
        NFP : int
            Number of field periods (Default = 1).
            Only change this if your nodes are placed within one field period
            or should be interpreted as spanning one field period.
        endpoint : bool
            If True, theta=0 and zeta=0 are duplicated after a full period.
            Should be False for use with FFT. (Default = False).
            This boolean is ignored if an array is given for theta or zeta.
        theta : int or ndarray of float, optional
            Poloidal coordinates (Default = 0.0).
            Alternatively, the number of poloidal coordinates (if an integer).
        zeta : int or ndarray of float, optional
            Toroidal coordinates (Default = 0.0).
            Alternatively, the number of toroidal coordinates (if an integer).

        Returns
        -------
        nodes : ndarray of float, shape(num_nodes,3)
            node coordinates, in (rho,theta,zeta)
        spacing : ndarray of float, shape(num_nodes,3)
            node spacing, based on local volume around the node

        """
        self._M = check_nonnegint(M, "M")
        self._N = check_nonnegint(N, "N")
        self._NFP = check_posint(NFP, "NFP", False)
        endpoint = bool(endpoint)
        theta_period = self.period[1]
        zeta_period = self.period[2]

        # theta
        t, dt, self._fft_x1 = _create_linear_nodes(
            M, theta, theta_period, endpoint, sym=self.sym
        )
        # zeta
        z, dz, self._fft_x2 = _create_linear_nodes(
            N, zeta, zeta_period, endpoint, NFP=NFP, period_err=True
        )

        _ = np.zeros(1)
        d_ = np.ones_like(_)

        self._x1_endpoint = (
            t.size > 1
            and np.isclose(t[0], 0, atol=1e-12)
            and np.isclose(t[-1], theta_period, atol=1e-12)
        )
        self._x2_endpoint = (
            z.size > 1
            and np.isclose(z[0], 0, atol=1e-12)
            and np.isclose(z[-1], zeta_period, atol=1e-12)
        )
        # if only one theta or one zeta point, can have endpoint=True if the other
        # coordinate is a full array
        self._endpoint = (self._x1_endpoint or (t.size == 1 and z.size > 1)) and (
            self._x2_endpoint or (z.size == 1 and t.size > 1)
        )
        self._can_fft2 = (
            self._can_fft2 and not self._x1_endpoint and not self._x2_endpoint
        )

        _, t, z = map(np.ravel, np.meshgrid(_, t, z, indexing="ij"))
        d_, dt, dz = map(np.ravel, np.meshgrid(d_, dt, dz, indexing="ij"))
        nodes = np.column_stack([_, t, z])
        spacing = np.column_stack([d_, dt, dz])

        return nodes, spacing

    def change_resolution(self, M, N, NFP=None):
        """Change the resolution of the grid.

        Parameters
        ----------
        M : int
            New poloidal grid resolution, for coordinate theta.
        N : int
            New toroidal grid resolution, for coordinate zeta.
        NFP : int
            New number of field periods.

        """
        if NFP is None:
            NFP = self.NFP
        if M != self.M or N != self.N or NFP != self.NFP:
            self._nodes, self._spacing = self._create_nodes(
                M=M, N=N, NFP=NFP, endpoint=self.endpoint
            )
            # symmetry handled in create_nodes()
            self._sort_nodes()
            (
                self._unique_x0_idx,
                self._inverse_x0_idx,
                self._unique_x1_idx,
                self._inverse_x1_idx,
                self._unique_x2_idx,
                self._inverse_x2_idx,
            ) = self._find_unique_inverse_nodes()
            self._weights = self._scale_weights()

    @property
    def M(self):
        """int: Poloidal coordinate resolution."""
        if self._M is None:
            self._M = self.num_theta - 1 if self.sym else self.num_theta // 2
        return self._M

    @property
    def N(self):
        """int: Toroidal coordinate resolution."""
        if self._N is None:
            self._N = self.num_zeta // 2
        return self._N

    @property
    def endpoint(self):
        """bool: Whether the grid is made of open or closed intervals."""
        return self.__dict__.setdefault("_endpoint", False)


class CustomGridToroidalSurface(AbstractGridToroidalSurface):
    """Collocation grid with custom node placement.

    Coordinates (x0,x1,x2) represent (_,theta,zeta).
    The x0 coordinate is unused and filled with values of x0=0.

    Parameters
    ----------
    nodes : ndarray of float, shape(num_nodes,2) or shape(num_nodes,3)
        Node coordinates, in (_,theta,zeta).
        If an array with three columns is given, the first column will be ignored.
    spacing : ndarray of float, shape(num_nodes,2)
        Spacing between each node.
    weights : ndarray of float, shape(num_nodes,)
        Quadrature weights for each node.
    NFP : int
        Number of field periods (Default = 1).
        Change this only if your nodes are placed within one field period.
    sort : bool
        Whether to sort the nodes.
    is_meshgrid : bool
        Whether this grid is a tensor-product grid.
        Let the tuple (x0,x1,x2) ∈ R³ denote a coordinate value. The is_meshgrid flag
        denotes whether any coordinate can be iterated over along the relevant axis of
        the reshaped grid: nodes.reshape((num_x1, num_x0, num_x2, 3), order="F").
    jitable : bool
        Whether to skip certain checks and conditionals that don't work under jit.
        Allows grid to be created on the fly with custom nodes, but weights,
        symmetry etc. may be wrong if grid contains duplicate nodes.
    """

    _fft_x1 = False
    _fft_x2 = False
    _can_fft2 = False

    def __init__(
        self,
        nodes,
        spacing=None,
        weights=None,
        NFP=1,
        sort=False,
        is_meshgrid=False,
        jitable=False,
        **kwargs,
    ):
        nodes = jnp.atleast_2d(jnp.asarray(nodes))
        errorif(not len(nodes.shape) == 2, ValueError, "nodes must be a 2D array")
        errorif(
            not nodes.shape[1] in [2, 3], ValueError, "nodes must have 2 or 3 columns"
        )
        if nodes.shape[1] == 2:  # pad nodes if only 2 columns
            nodes = jnp.pad(nodes, ((0, 0), (1, 0)))
        self._nodes = self._create_nodes(nodes)

        if spacing is not None:
            spacing = jnp.atleast_2d(jnp.asarray(spacing))
            errorif(
                not len(spacing.shape) == 2, ValueError, "spacing must be a 2D array"
            )
            errorif(
                not spacing.shape[1] in [2, 3],
                ValueError,
                "spacing must have 2 or 3 columns",
            )
            if spacing.shape[1] == 2:  # pad spacing if only 2 columns
                spacing = jnp.pad(spacing, ((0, 0), (1, 0)))
            self._spacing = spacing.reshape(self.nodes.shape).astype(float)
        else:
            self._spacing = None

        self._weights = (
            jnp.atleast_1d(jnp.asarray(weights))
            .reshape(self.nodes.shape[0])
            .astype(float)
            if weights is not None
            else None
        )

        self._NFP = check_posint(NFP, "NFP", False)
        self._is_meshgrid = bool(is_meshgrid)
        if sort:
            self._sort_nodes()

        setable_attr = [
            "_unique_x0_idx",
            "_unique_x1_idx",
            "_unique_x2_idx",
            "_inverse_x0_idx",
            "_inverse_x1_idx",
            "_inverse_x2_idx",
        ]
        if jitable:
            # allow for user supplied indices/inverse indices for special cases
            for attr in setable_attr:
                if attr in kwargs:
                    setattr(self, attr, jnp.asarray(kwargs.pop(attr)))
        else:
            for attr in setable_attr:
                kwargs.pop(attr, None)
            (
                self._unique_x0_idx,
                self._inverse_x0_idx,
                self._unique_x1_idx,
                self._inverse_x1_idx,
                self._unique_x2_idx,
                self._inverse_x2_idx,
            ) = self._find_unique_inverse_nodes()

        self._M = (
            (self.num_x1 - 1 if self.sym else self.num_x1 // 2)
            if hasattr(self, "num_x1")
            else 0
        )
        self._N = self.num_x2 // 2 if hasattr(self, "num_x2") else 0

        warnif(
            self.NFP > 1 and np.any(self.nodes[:, 2] > self.period[2]),
            msg="Toroidal nodes are not within a single field period for NFP>1.",
        )
        errorif(len(kwargs), ValueError, f"Got unexpected kwargs {kwargs.keys()}.")

    def _create_nodes(self, nodes):
        """Allow for custom node creation.

        Parameters
        ----------
        nodes : ndarray of float, shape(num_nodes,3)
            Node coordinates, in (_,theta,zeta).

        Returns
        -------
        nodes : ndarray of float, shape(num_nodes,3)
            Node coordinates, in (_,theta,zeta).

        """
        # do not alter nodes given by the user for custom grids
        return nodes.reshape((-1, 3)).astype(float)

    def _sort_nodes(self):
        """Sort nodes for use with FFT."""
        sort_idx = np.lexsort((self.nodes[:, 1], self.nodes[:, 0], self.nodes[:, 2]))
        self._nodes = self.nodes[sort_idx]
        try:
            self._spacing = self.spacing[sort_idx]
        except AttributeError:
            pass
        try:
            self._weights = self.weights[sort_idx]
        except AttributeError:
            pass
