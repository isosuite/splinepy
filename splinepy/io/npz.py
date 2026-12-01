"""
npz io.

keys in raw files are:
  - control_points : (ncpts, dim) np.ndarray, float64
  - degrees : (para_dim,) np.ndarray, int32
  - knot_vectors : (1,) np.ndarray, str
"""

import numpy as _np

from splinepy import io as _io


def load(
    fname,
):
    """
    Read a list of splines or a Multipatch in `.npz` form.

    Parameters
    -----------
    fname: str

    Returns
    --------
    loaded: list or Multipatch
    """
    from splinepy import settings as _settings

    list_of_spline_dicts = []
    mp_n_patches = None
    mp_interfaces = None
    mp_field_counts = ()
    with _np.load(fname) as loaded:
        # Loop through keys in loaded dictionary and find 'spline_'
        for i in range(loaded["number_of_splines"]):
            dict_spline = {
                "control_points": loaded[f"spline_{i}_control_points"],
                "degrees": loaded[f"spline_{i}_degrees"],
            }
            if f"spline_{i}_weights" in loaded:
                dict_spline["weights"] = loaded[f"spline_{i}_weights"]
            if f"spline_{i}_knot_vectors_0" in loaded:
                dict_spline["knot_vectors"] = [
                    loaded[f"spline_{i}_knot_vectors_{j}"]
                    for j in range(dict_spline["degrees"].size)
                ]
            list_of_spline_dicts.append(dict_spline)
        if "multipatch_n_patches" in loaded:
            mp_n_patches = int(loaded["multipatch_n_patches"])
            if "multipatch_interfaces" in loaded:
                mp_interfaces = loaded["multipatch_interfaces"]
            if "multipatch_field_counts" in loaded:
                mp_field_counts = loaded["multipatch_field_counts"].tolist()

    splines = _io.ioutils.dict_to_spline(list_of_spline_dicts)
    if mp_n_patches is not None:
        mp = _settings.NAME_TO_TYPE["Multipatch"](
            splines[:mp_n_patches], interfaces=mp_interfaces
        )
        offset = mp_n_patches
        for count in mp_field_counts:
            field_patches = splines[offset : offset + count]
            offset += count
            if field_patches:
                mp.add_fields(
                    [field_patches],
                    field_patches[0].dim,
                    check_compliance=False,
                    check_conformity=False,
                )
        return mp
    return splines


def export(fname, list_of_splines):
    """
    Save a spline, list of splines, or Multipatch as `.npz`.

    Parameters
    -----------
    fname: str
    list_of_splines: TensorSpline, list of TensorSpline, or Multipatch

    Returns
    --------
    None
    """
    from splinepy.multipatch import Multipatch as _Multipatch
    from splinepy.spline import TensorSpline as _Spline

    property_dicts = {}
    if isinstance(list_of_splines, _Multipatch):
        mp = list_of_splines
        property_dicts["multipatch_n_patches"] = len(mp.patches)
        if mp._interfaces is not None:
            property_dicts["multipatch_interfaces"] = mp._interfaces
        if mp.fields:
            property_dicts["multipatch_field_counts"] = _np.array(
                [len(field.patches) for field in mp.fields], dtype=_np.int64
            )
        list_of_splines = list(mp.patches) + [
            patch for field in mp.fields for patch in field.patches
        ]
    elif isinstance(list_of_splines, _Spline):
        list_of_splines = [list_of_splines]
    elif isinstance(list_of_splines, (list, tuple)):
        list_of_splines = list(list_of_splines)
    else:
        raise TypeError(
            "Only a tensor spline, list of tensor splines, or Multipatch can be saved."
        )

    # Add number of splines in list to dict
    property_dicts["number_of_splines"] = len(list_of_splines)

    # Loop through the list of splines and add their properties to the dictionary
    for i, spline in enumerate(list_of_splines):
        if not isinstance(spline, _Spline):
            raise TypeError(
                "Only tensor splines can be saved in .npz format."
            )
        # Use a prefix to distinguish different splines
        prefix = f"spline_{i}_"

        # Add the common properties of all splines
        property_dicts[f"{prefix}degrees"] = spline.degrees
        property_dicts[f"{prefix}control_points"] = spline.control_points

        # Add the weights if the spline is rational
        if spline.is_rational:
            property_dicts[f"{prefix}weights"] = spline.weights

        # Add the knot vectors if the spline has them
        if spline.has_knot_vectors:
            for j in range(spline.para_dim):
                property_dicts[f"{prefix}knot_vectors_{j}"] = (
                    spline.knot_vectors[j]
                )

    # numpy appends ".npz" to names that do not end with it in lower case
    if str(fname).lower().endswith(".npz"):
        with open(fname, "wb") as file:
            _np.savez(file, **property_dicts)
    else:
        _np.savez(fname, **property_dicts)
