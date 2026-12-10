"""Batched operations."""

from functools import partial

from adv_jax_math import batch_map  # noqa: F401
from jax._src.api import (
    _check_input_dtype_jacfwd,
    _check_input_dtype_jacrev,
    _check_output_dtype_jacfwd,
    _check_output_dtype_jacrev,
    _jacfwd_unravel,
    _jacrev_unravel,
    _std_basis,
)
from jax._src.api_util import _ensure_index, check_callable
from jax._src.numpy.vectorize import (
    _apply_excluded,
    _check_output_dims,
    _parse_gufunc_signature,
    _parse_input_dimensions,
)
from jax._src.util import wraps
from jax.tree_util import (
    tree_flatten,
    tree_leaves,
    tree_map,
    tree_structure,
    tree_transpose,
)

from desc.backend import jax, jnp, scan, vmap
from desc.utils import errorif, identity

try:
    from jax._src.lax.control_flow.loops import _batch_and_remainder

except ImportError:
    # The old version of JAX doesn't have the required functions and will throw
    # an ImportError. We use a simpler version of _batch_and_remainder from an older JAX
    # version.
    def _batch_and_remainder(x, batch_size: int):
        """Taken from JAX 0.5.0.

        Function is the same down to JAX 0.4.31.
        """
        leaves, treedef = tree_flatten(x)

        scan_leaves = []
        remainder_leaves = []

        for leaf in leaves:
            num_batches = leaf.shape[0] // batch_size
            total_batch_elems = num_batches * batch_size
            scan_leaves.append(
                leaf[:total_batch_elems].reshape(
                    num_batches, batch_size, *leaf.shape[1:]
                )
            )
            remainder_leaves.append(leaf[total_batch_elems:])

        scan_tree = treedef.unflatten(scan_leaves)
        remainder_tree = treedef.unflatten(remainder_leaves)
        return scan_tree, remainder_tree


_get_first_chunk = partial(tree_map, lambda x: x[0])


def _scan_reduce(
    f,
    x,
    reduction=None,
    carry_init_fun=partial(tree_map, lambda x: jnp.zeros_like(x)),
):
    """Evaluate f element-wise in x while reducing the results."""

    def body(carry, x):
        return reduction(carry, f(x)), None

    carry_init = carry_init_fun(jax.eval_shape(f, _get_first_chunk(x)))
    result, _ = scan(body, carry_init, x)
    return result


def _argnums_partial(fun, argnums, args, kwargs):
    """Bind all arguments of ``fun`` except those in ``argnums``."""
    argnums = (argnums,) if isinstance(argnums, int) else tuple(argnums)
    dyn_args = tuple(args[i] for i in argnums)

    def f_partial(*dyn):
        full_args = list(args)
        for i, a in zip(argnums, dyn):
            full_args[i] = a
        return fun(*full_args, **kwargs)

    return f_partial, dyn_args


def _scanmap(fun, argnums=0, reduction=None, chunk_reduction=identity):
    """A helper function to wrap f with a scan_fun.

    Refrences
    ---------
    Adapted from the NetKet project.
    https://github.com/netket/netket/blob/master/netket/jax/_scanmap.py.

    The original copyright notice is as follows
    Copyright 2021 The NetKet Authors - All rights reserved.
    Licensed under the Apache License, Version 2.0 (the "License");
    """

    def f_(*args, **kwargs):
        f_partial, dyn_args = _argnums_partial(fun, argnums, args, kwargs)
        return _scan_reduce(
            lambda x: chunk_reduction(f_partial(*x)),
            dyn_args,
            reduction,
        )

    return f_


def _evaluate_in_chunks(
    vmapped_fun,
    chunk_size,
    argnums,
    reduction=None,
    chunk_reduction=identity,
    *args,
    **kwargs,
):
    n_elements = tree_leaves(args[argnums[0]])[0].shape[0]
    # no chunking
    if n_elements <= chunk_size:
        return chunk_reduction(vmapped_fun(*args, **kwargs))

    if reduction is None:
        # number of chunks, this is equivalent to ceil(n_elements / chunk_size)
        n_chunks = -(-n_elements // chunk_size)
        # size of each chunk, size*n_chunks can be larger than n_elements,
        # but keeping the chunks equal halves the compile time
        size = -(-n_elements // n_chunks)
        # if balancing recomputes more than 5% of the elements, use the remainder
        # i.e. chunking flux surfaces
        balanced = (n_chunks * size - n_elements) * 20 <= n_elements
        size = size if balanced else chunk_size
        f_partial, dyn_args = _argnums_partial(vmapped_fun, argnums, args, kwargs)

        def f_chunk(i, size=size):
            # evaluate f on rows i to i + size of the mapped arguments
            x = tree_map(lambda a: jax.lax.dynamic_slice_in_dim(a, i, size), dyn_args)
            return chunk_reduction(f_partial(*x))

        def body(out, i):
            return (
                tree_map(
                    lambda o, y: jax.lax.dynamic_update_slice_in_dim(o, y, i, 0),
                    out,
                    f_chunk(i),
                ),
                None,
            )

        if balanced:
            # initialize the output buffer with zeros
            y = jax.eval_shape(f_chunk, 0)
            out = tree_map(lambda y: jnp.zeros((n_elements, *y.shape[1:]), y.dtype), y)
            # the last chunk is shifted back to end at the last element, which
            # recomputes less than one element per chunk
            starts = jnp.minimum(jnp.arange(0, n_elements, size), n_elements - size)
        else:
            # evaluate the remainder and put it at the end of the output buffer
            n_scan = n_elements - n_elements % size
            y = f_chunk(n_scan, n_elements - n_scan)
            out = tree_map(lambda y: jnp.zeros((n_elements, *y.shape[1:]), y.dtype), y)
            out = tree_map(lambda o, y: o.at[n_scan:].set(y), out, y)
            starts = jnp.arange(0, n_scan, size)
        # update the output buffer with the scan of chunks
        return scan(body, out, starts)[0]

    scan_x, remain_x = zip(
        *[
            _batch_and_remainder(a, chunk_size) if i in argnums else (a, a)
            for i, a in enumerate(args)
        ]
    )
    # Note that num_batches in _batch_and_remainder is always positive.
    scan_y = _scanmap(vmapped_fun, argnums, reduction, chunk_reduction)(
        *scan_x, **kwargs
    )
    if n_elements % chunk_size == 0:
        return scan_y

    remain_y = chunk_reduction(vmapped_fun(*remain_x, **kwargs))
    return reduction(scan_y, remain_y)


def _parse_in_axes(in_axes):
    if isinstance(in_axes, int):
        in_axes = (in_axes,)

    errorif(
        not set(in_axes).issubset((0, None)),
        NotImplementedError,
        f"Only in_axes 0/None are currently supported, but got {in_axes}.",
    )
    argnums = tuple(i for i, axis in enumerate(in_axes) if axis is not None)
    return in_axes, argnums


def vmap_chunked(
    f,
    /,
    in_axes=0,
    *,
    chunk_size=None,
    reduction=None,
    chunk_reduction=identity,
):
    """Behaves like ``vmap`` but uses scan to chunk the computations in smaller chunks.

    Warnings
    --------
    - https://github.com/PlasmaControl/DESC/issues/1599
    - https://github.com/jax-ml/jax/issues/26689
    - https://github.com/jax-ml/jax/issues/27591
    - https://github.com/jax-ml/jax/issues/31919
    - Due to an actively worked on issue in JAX,
      https://docs.jax.dev/en/latest/jep/
      2026-custom-derivatives.html#main-problem-descriptions,
      this function can simply ignore custom derivative rules
      of the function in wraps if ``chunk_size`` is not ``None``,
      and therefore can damp the effeciency gains of ``sparse_pullback``.
      Use ``batch_map`` instead to avoid this,
      or try to make a hack with jax.custom_transforms to bypass this.
    - Only out axes = 0 is supported.

    See Also
    --------
    batch_map
        If the function supports native vectorization, use ``batch_map`` instead
        for the reasons discussed the docstring.

    Parameters
    ----------
    f : callable
        The function to be vectorised.
    in_axes : int or None
        The axes that should be scanned along. Only supports ``0`` or ``None``.
    chunk_size : int or None
        Maximum number of elements in a chunk. If ``None``, no chunking is done.
        Unless ``reduction`` is given, the chunks are made the same size, which
        compiles ``f`` once instead of also for a remainder chunk. This keeps the
        number of chunks, so the size used can be smaller than ``chunk_size``, and
        the last chunk is shifted back to overlap the previous one. If that would
        recompute more than 5% of the elements, a remainder chunk is used instead.
    reduction : callable or None
        Binary reduction operation.
        Should take two arguments and return one output, e.g. ``jnp.add``.
    chunk_reduction : callable
        Chunk-wise reduction operation.
        Should apply ``reduction`` along the mapped axis, e.g. ``jnp.add.reduce``.

    Returns
    -------
    f : callable
        A vectorised and chunked function.

    """
    in_axes, argnums = _parse_in_axes(in_axes)
    f = vmap(f, in_axes=in_axes)
    if chunk_size is None:
        return lambda *args, **kwargs: chunk_reduction(f(*args, **kwargs))
    return partial(
        _evaluate_in_chunks, f, chunk_size, argnums, reduction, chunk_reduction
    )


def batched_vectorize(pyfunc, *, excluded=frozenset(), signature=None, chunk_size=None):
    """Define a vectorized function with broadcasting and batching.

    Refrences
    ---------
    The original copyright notice is as follows
    Copyright 2018 The JAX Authors.
    Licensed under the Apache License, Version 2.0 (the "License");
    https://github.com/jax-ml/jax/blob/main/jax/_src/api.py.

    Notes
    -----
    :func:`vectorize` is a convenience wrapper for defining vectorized
    functions with broadcasting, in the style of NumPy's
    `generalized universal functions
    <https://numpy.org/doc/stable/reference/c-api/generalized-ufuncs.html>`_.
    It allows for defining functions that are automatically repeated across
    any leading dimensions, without the implementation of the function needing to
    be concerned about how to handle higher dimensional inputs.

    :func:`jax.numpy.vectorize` has the same interface as
    :class:`numpy.vectorize`, but it is syntactic sugar for an auto-batching
    transformation (:func:`vmap`) rather than a Python loop. This should be
    considerably more efficient, but the implementation must be written in terms
    of functions that act on JAX arrays.

    Parameters
    ----------
    pyfunc: callable,function to vectorize.
    excluded: optional set of integers representing positional arguments for
    which the function will not be vectorized. These will be passed directly
    to ``pyfunc`` unmodified.
    signature: optional generalized universal function signature, e.g.,
    ``(m,n),(n)->(m)`` for vectorized matrix-vector multiplication. If
    provided, ``pyfunc`` will be called with (and expected to return) arrays
    with shapes given by the size of corresponding core dimensions. By
    default, pyfunc is assumed to take scalars arrays as input and output.
    chunk_size: maximum number of elements in a chunk to pass to vmap. If None, no
    chunking is done (like the default behavior of ``vectorize``)

    Returns
    -------
    Batch-vectorized version of the given function.

    """
    errorif(
        any(not isinstance(exclude, (str, int)) for exclude in excluded),
        TypeError,
        "jax.numpy.vectorize can only exclude integer or string arguments, "
        "but excluded={!r}".format(excluded),
    )
    errorif(
        any(isinstance(e, int) and e < 0 for e in excluded),
        msg=f"excluded={excluded!r} contains negative numbers",
    )

    @wraps(pyfunc)
    def wrapped(*args, **kwargs):
        error_context = (
            "on vectorized function with excluded={!r} and "
            "signature={!r}".format(excluded, signature)
        )
        excluded_func, args, kwargs = _apply_excluded(pyfunc, excluded, args, kwargs)

        if signature is not None:
            input_core_dims, output_core_dims = _parse_gufunc_signature(signature)
        else:
            input_core_dims = [()] * len(args)
            output_core_dims = None

        none_args = {i for i, arg in enumerate(args) if arg is None}
        if any(none_args):
            errorif(
                any(input_core_dims[i] != () for i in none_args),
                msg=f"Cannot pass None at locations {none_args} with {signature=}",
            )
            excluded_func, args, _ = _apply_excluded(excluded_func, none_args, args, {})
            input_core_dims = [
                dim for i, dim in enumerate(input_core_dims) if i not in none_args
            ]

        args = tuple(map(jnp.asarray, args))

        broadcast_shape, dim_sizes = _parse_input_dimensions(
            args, input_core_dims, error_context
        )

        checked_func = _check_output_dims(
            excluded_func, dim_sizes, output_core_dims, error_context
        )

        # Rather than broadcasting all arguments to full broadcast shapes, prefer
        # expanding dimensions using vmap. By pushing broadcasting
        # into vmap, we can make use of more efficient batching rules for
        # primitives where only some arguments are batched (e.g., for
        # lax_linalg.triangular_solve), and avoid instantiating large broadcasted
        # arrays.

        squeezed_args = []
        rev_filled_shapes = []

        for arg, core_dims in zip(args, input_core_dims):
            noncore_shape = arg.shape[: arg.ndim - len(core_dims)]

            pad_ndim = len(broadcast_shape) - len(noncore_shape)
            filled_shape = pad_ndim * (1,) + noncore_shape
            rev_filled_shapes.append(filled_shape[::-1])

            squeeze_indices = tuple(
                i for i, size in enumerate(noncore_shape) if size == 1
            )
            squeezed_arg = jnp.squeeze(arg, axis=squeeze_indices)
            squeezed_args.append(squeezed_arg)

        vectorized_func = checked_func
        dims_to_expand = []
        for negdim, axis_sizes in enumerate(zip(*rev_filled_shapes)):
            in_axes = tuple(None if size == 1 else 0 for size in axis_sizes)
            if all(axis is None for axis in in_axes):
                dims_to_expand.append(len(broadcast_shape) - 1 - negdim)
            else:
                vectorized_func = vmap_chunked(
                    vectorized_func, in_axes, chunk_size=chunk_size
                )
        result = vectorized_func(*squeezed_args)

        if not dims_to_expand:
            return result
        elif isinstance(result, tuple):
            return tuple(jnp.expand_dims(r, axis=dims_to_expand) for r in result)
        else:
            return jnp.expand_dims(result, axis=dims_to_expand)

    return wrapped


def jacfwd_chunked(
    fun,
    argnums=0,
    has_aux=False,
    holomorphic=False,
    *,
    chunk_size=None,
):
    """Jacobian of ``fun`` evaluated column-by-column using forward-mode AD.

    Refrences
    ---------
    The original copyright notice is as follows
    Copyright 2018 The JAX Authors.
    Licensed under the Apache License, Version 2.0 (the "License");
    https://github.com/jax-ml/jax/blob/main/jax/_src/api.py.

    Parameters
    ----------
    fun: callable
        Function whose Jacobian is to be computed.
    argnums: Optional, integer or sequence of integers.
        Specifies which positional argument(s) to differentiate with respect to
        (default ``0``).
    has_aux: Optional, bool.
        Indicates whether ``fun`` returns a pair where the first element is considered
        the output of the mathematical function to be differentiated and the second
        element is auxiliary data. Default False.
    holomorphic: Optional, bool.
        Indicates whether ``fun`` is promised to be holomorphic. Default False.
    chunk_size: int
        Maximum number of elements in a chunk to pass to vmap. If None, no chunking
        is done.

    Returns
    -------
    jac: callable
        A function with the same arguments as ``fun``, that evaluates the Jacobian of
        ``fun`` using forward-mode automatic differentiation. If ``has_aux`` is True
        then a pair of (jacobian, auxiliary_data) is returned.

    """
    check_callable(fun)
    argnums = _ensure_index(argnums)

    docstr = (
        "Jacobian of {fun} with respect to positional argument(s) "
        "{argnums}. Takes the same arguments as {fun} but returns the "
        "jacobian of the output with respect to the arguments at "
        "positions {argnums}."
    )

    @wraps(fun, docstr=docstr, argnums=argnums)
    def jacfun(*args, **kwargs):
        f_partial, dyn_args = _argnums_partial(fun, argnums, args, kwargs)
        tree_map(partial(_check_input_dtype_jacfwd, holomorphic), dyn_args)
        if not has_aux:
            pushfwd = lambda tangents: jax.jvp(f_partial, dyn_args, tangents)
            y, jac = vmap_chunked(pushfwd, chunk_size=chunk_size)(_std_basis(dyn_args))
            y = tree_map(lambda x: x[0], y)
            jac = tree_map(lambda x: jnp.moveaxis(x, 0, -1), jac)
        else:
            pushfwd = lambda tangents: jax.jvp(
                f_partial, dyn_args, tangents, has_aux=True
            )
            y, jac, aux = vmap_chunked(pushfwd, chunk_size=chunk_size)(
                _std_basis(dyn_args)
            )
            y = tree_map(lambda x: x[0], y)
            jac = tree_map(lambda x: jnp.moveaxis(x, 0, -1), jac)
            aux = tree_map(lambda x: x[0], aux)
        tree_map(partial(_check_output_dtype_jacfwd, holomorphic), y)
        example_args = dyn_args[0] if isinstance(argnums, int) else dyn_args
        jac_tree = tree_map(partial(_jacfwd_unravel, example_args), y, jac)
        if not has_aux:
            return jac_tree
        else:
            return jac_tree, aux

    return jacfun


def jacrev_chunked(
    fun,
    argnums=0,
    has_aux=False,
    holomorphic=False,
    allow_int=False,
    *,
    chunk_size=None,
):
    """Jacobian of ``fun`` evaluated row-by-row using reverse-mode AD.

    Refrences
    ---------
    The original copyright notice is as follows
    Copyright 2018 The JAX Authors.
    Licensed under the Apache License, Version 2.0 (the "License");
    https://github.com/jax-ml/jax/blob/main/jax/_src/api.py.

    Parameters
    ----------
    fun: callable
        Function whose Jacobian is to be computed.
    argnums: Optional, integer or sequence of integers.
        Specifies which positional argument(s) to differentiate with respect to
        (default ``0``).
    has_aux: Optional, bool.
        Indicates whether ``fun`` returns a pair where the first element is considered
        the output of the mathematical function to be differentiated and the second
        element is auxiliary data. Default False.
    holomorphic: Optional, bool.
        Indicates whether ``fun`` is promised to be holomorphic. Default False.
    allow_int: Optional, bool.
        Whether to allow differentiating with respect to integer valued inputs. The
        gradient of an integer input will have a trivial vector-space dtype (float0).
        Default False.
    chunk_size: int
        Maximum number of elements in a chunk to pass to vmap. If None, no chunking
        is done.

    Returns
    -------
    jac: callable
        A function with the same arguments as ``fun``, that evaluates the Jacobian of
        ``fun`` using reverse-mode automatic differentiation. If ``has_aux`` is True
        then a pair of (jacobian, auxiliary_data) is returned.

    """
    check_callable(fun)

    docstr = (
        "Jacobian of {fun} with respect to positional argument(s) "
        "{argnums}. Takes the same arguments as {fun} but returns the "
        "jacobian of the output with respect to the arguments at "
        "positions {argnums}."
    )

    @wraps(fun, docstr=docstr, argnums=argnums)
    def jacfun(*args, **kwargs):
        f_partial, dyn_args = _argnums_partial(fun, argnums, args, kwargs)
        tree_map(partial(_check_input_dtype_jacrev, holomorphic, allow_int), dyn_args)
        if not has_aux:
            y, pullback = jax.vjp(f_partial, *dyn_args)
        else:
            y, pullback, aux = jax.vjp(f_partial, *dyn_args, has_aux=True)
        tree_map(partial(_check_output_dtype_jacrev, holomorphic), y)
        jac = vmap_chunked(pullback, chunk_size=chunk_size)(_std_basis(y))
        jac = jac[0] if isinstance(argnums, int) else jac
        example_args = dyn_args[0] if isinstance(argnums, int) else dyn_args
        jac_tree = tree_map(partial(_jacrev_unravel, y), example_args, jac)
        jac_tree = tree_transpose(
            tree_structure(example_args), tree_structure(y), jac_tree
        )
        if not has_aux:
            return jac_tree
        else:
            return jac_tree, aux

    return jacfun
