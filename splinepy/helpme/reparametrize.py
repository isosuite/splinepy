from collections import Counter as _Counter

import numpy as _np

from splinepy import utils as _utils
from splinepy.utils.data import _is_int


def permute_parametric_axes(spline, permutation_list, inplace=False):
    """
    Permutes the parametric dimensions.

    This function can be used, e.g., to interchange the parametric
    dimensions xi and eta in order to have them in the right orientation
    (applications in boundary condition definition or mfem export).

    Parameters
    ----------
    spline: TensorSpline
    permutation_list : sequence of int
        New order of parametric dimensions.
    inplace: bool
        Default is False. If True, modifies spline inplace, else returns
        a modified copy.

    Returns
    -------
    modified_spline : type(spline)
        Spline with reordered parametric dimensions (self if ``inplace=True``).
    """
    from splinepy.spline import TensorSpline as _TensorSpline

    if not isinstance(spline, _TensorSpline):
        raise TypeError("permute_parametric_axes requires a tensor spline.")

    # Data collector for new spline object
    dict_spline = {}

    # Sanity checks
    if not isinstance(permutation_list, (list, tuple, _np.ndarray)):
        raise TypeError("permutation_list must be a sequence of integers.")
    perm = list(permutation_list)
    if (
        len(perm) != spline.para_dim
        or not all(_is_int(axis) for axis in perm)
        or {int(axis) for axis in perm} != set(range(spline.para_dim))
    ):
        raise ValueError("Permutation list invalid")
    perm = [int(axis) for axis in perm]

    _utils.log.debug("Permuting parametric axes...")

    # Update knot_vectors where applicable
    if spline.has_knot_vectors:
        dict_spline["knot_vectors"] = [
            spline.knot_vectors[perm[i]]
            for i in range(spline.para_dim)
        ]
    # Update degrees
    dict_spline["degrees"] = [
        spline.degrees[perm[i]] for i in range(spline.para_dim)
    ]

    # Retrieve control mesh resolutions
    ctps_dims = spline.control_mesh_resolutions
    new_ctps_dims = [
        ctps_dims[perm[i]] for i in range(spline.para_dim)
    ]
    n_ctps = spline.control_points.shape[0]

    # Map global to local index
    # i_glob = i + n_i * j  + n_i * n_j * k ...
    local_indices = _np.empty([n_ctps, spline.para_dim], dtype=int)
    global_indices = _np.arange(n_ctps, dtype=int)
    for i_p in range(spline.para_dim):
        local_indices[:, i_p] = global_indices % ctps_dims[i_p]
        global_indices -= local_indices[:, i_p]
        global_indices = _np.floor_divide(global_indices, ctps_dims[i_p])

    # Reorder indices
    local_indices[:] = local_indices[:, perm]

    # Rearange global to local
    global_indices = _np.matmul(
        local_indices, _np.cumprod([1] + new_ctps_dims)[0:-1]
    )
    # Get inverse mapping
    global_indices = _np.argsort(global_indices)
    if spline.is_rational:
        dict_spline["weights"] = spline.weights[global_indices]
    dict_spline["control_points"] = spline.control_points[global_indices, :]

    if inplace:
        _utils.log.debug("  applying permutation inplace")
        spline._set_properties(**dict_spline)
        return spline

    _utils.log.debug("  returning permuted spline")
    return type(spline)(**dict_spline)


def flip_axes(spline, axes, inplace=False):
    """
    Flip the parametric axes.

    This function flips parametric axes without changing the parametric bounds
    of the spline. This can be used, e.g., to achieve conformity on a
    multipatch interface.

    Parameters
    ----------
    spline: TensorSpline
    axes : int or sequence of int
        Axis or axes to be flipped.
    inplace: bool
        Default is False. If True, modifies spline inplace, else returns
        a modified copy.

    Returns
    -------
    modified_spline : type(spline)
        Spline with flipped parametric axes (self if ``inplace=True``).
    """
    from splinepy.spline import TensorSpline as _TensorSpline

    if not isinstance(spline, _TensorSpline):
        raise TypeError("flip_axes requires a tensor spline.")

    # Sanity checks
    if _is_int(axes):
        axes = [int(axes)]
    elif isinstance(axes, (list, tuple, _np.ndarray)):
        axes = list(axes)
        if not all(_is_int(axis) for axis in axes):
            raise TypeError("axes must contain integers.")
        axes = [int(axis) for axis in axes]
    else:
        raise TypeError("axes must be an integer or sequence of integers.")

    # Create copy if not inplace
    if not inplace:
        spline = spline.copy()

    # Create a multi index object
    mi = spline.multi_index
    indexing = [slice(None, None, None)] * spline.para_dim

    # Only axes flipped an odd number of times need reversing
    odd_axes = [axis for axis, n in _Counter(axes).items() if n % 2]
    for axis in odd_axes:
        # Reverse control point indexing
        indexing[axis] = slice(None, None, -1)

        # Reverse knot vectors (keep parametric bounds unchanged)
        if spline.has_knot_vectors:
            para_bounds = spline.parametric_bounds
            with spline.edit_knot_vectors() as knot_vectors:
                knot_vectors[axis] = (
                    para_bounds[0, axis]
                    + para_bounds[1, axis]
                    - _np.flip(knot_vectors[axis])
                )
    # Convert list to tuple for indexing
    indexing = tuple(indexing)

    # Flip control points
    spline.cps[:] = spline.cps[mi[indexing]]

    # Do same with weights if applicable
    if spline.is_rational:
        spline.weights[:] = spline.weights[mi[indexing]]

    return spline
