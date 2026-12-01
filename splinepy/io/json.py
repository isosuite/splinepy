"""
Export splines in custom json format
"""

import base64 as _base64
import json as _json

import numpy as _np

from splinepy import settings as _settings
from splinepy.utils.log import debug as _debug


def _hierarchy_record(spline):
    degrees, levels = spline.degrees, spline.levels
    points, weights = spline.control_points, spline.weights
    record = {
        "degrees": degrees.tolist(),
        "levels": [[axis.tolist() for axis in level] for level in levels],
        "leaf_cells": spline._cells(degrees, levels, spline.extraction).tolist(),
        "control_points": points.tolist(),
    }
    if weights is not None:
        record["weights"] = weights.tolist()
    return record


def load(fname):
    """
    Loads splines (or a Multipatch) from a json file.

    Parameters
    -----------
    fname: str

    Returns
    --------
    loaded: list or Multipatch
    """
    from splinepy.hierarchy import HierarchySpline as _HierarchySpline

    # Import data from file into dict format
    with open(fname) as f:
        jsonbz = _json.load(f)

    spline_list = []
    base64encoding = jsonbz["Base64Encoding"]

    for jbz in jsonbz["SplineList"]:
        spline_type = _settings.NAME_TO_TYPE[jbz["SplineType"]]
        is_hierarchy = issubclass(spline_type, _HierarchySpline)
        # Convert Base64 str into np array
        if base64encoding:
            jbz["control_points"] = _np.frombuffer(
                _base64.b64decode(jbz["control_points"].encode("ascii")),
                dtype=_np.float64,
            ).reshape((-1, jbz["dim"]))
            if jbz.get("weights") is not None:
                jbz["weights"] = _np.frombuffer(
                    _base64.b64decode(jbz["weights"].encode("ascii")),
                    dtype=_np.float64,
                ).reshape((-1, 1))

        if is_hierarchy:
            spline = spline_type.from_hierarchy(
                jbz["degrees"],
                jbz["levels"],
                jbz["leaf_cells"],
                jbz["control_points"],
                weights=jbz.get("weights"),
            )
        else:
            spline = spline_type(
                **{key: jbz[key] for key in spline_type._required_properties()}
            )

        # Add show options if any
        show_options = jbz.get("show_options", None)
        if show_options is not None:
            for key, value in show_options.items():
                spline.show_options[key] = value

        spline_list.append(spline)

    _debug("Imported " + str(len(spline_list)) + " splines from file.")

    mp_meta = jsonbz.get("Multipatch")
    if mp_meta is not None:
        n_patches = mp_meta["n_patches"]
        mp = _settings.NAME_TO_TYPE["Multipatch"](
            spline_list[:n_patches],
            interfaces=mp_meta.get("interfaces"),
        )
        offset = n_patches
        for count in mp_meta.get("fields", ()):
            field_patches = spline_list[offset : offset + count]
            offset += count
            if field_patches:
                mp.add_fields(
                    [field_patches],
                    field_patches[0].dim,
                    check_compliance=False,
                    check_conformity=False,
                )
        for key, value in mp_meta.get("show_options", {}).items():
            mp.show_options[key] = value
        return mp

    return spline_list


def export(
    fname, spline_list, list_name=None, base64encoding=False, *, extraction_basis=None
):
    """
    Exports a spline, list of splines, or Multipatch in json-format.

    Parameters
    ----------
    fname : str
      Export Filename
    spline_list: Spline, list of Spline, or Multipatch
      Spline(s) or Multipatch to export.
    list_name: str
      Default is None and "SplineGroup" will be assigned. Used to define name.
    base64encoding: bool
      Default is False. If True, encodes float type spline properties before
      saving.
    extraction_basis : {"bspline", "bernstein"} or None
      Include optional leaf extraction blocks in each hierarchical spline
      record. Loading reconstructs the hierarchy from its geometry and topology.

    Returns
    -------
    output_dict : dict
      Dictionary data written into file
    """
    from splinepy.hierarchy import HierarchySpline as _HierarchySpline
    from splinepy.multipatch import Multipatch as _Multipatch
    from splinepy.spline import TensorSpline as _Spline

    # Determine Spline Group
    if list_name is None:
        list_name = "SplineGroup"

    mp_meta = None
    if isinstance(spline_list, _Multipatch):
        mp = spline_list
        mp_meta = {"n_patches": len(mp.patches)}
        if mp._interfaces is not None:
            mp_meta["interfaces"] = mp._interfaces.tolist()
        if mp.fields:
            mp_meta["fields"] = [len(field.patches) for field in mp.fields]
        options = getattr(mp, "_show_options", None)
        if options:
            mp_meta["show_options"] = dict(options)
        spline_list = list(mp.patches) + [
            patch for field in mp.fields for patch in field.patches
        ]
    elif not isinstance(spline_list, list):
        spline_list = [spline_list]

    # Number of splines in group
    n_splines = len(spline_list)

    output_dict = {
        "Name": list_name,
        "NumberOfSplines": n_splines,
        "Base64Encoding": base64encoding,
    }
    if mp_meta is not None:
        output_dict["Multipatch"] = mp_meta

    # Append all splines to a dictionary
    spline_dictonary_list = []
    for i_spline in spline_list:
        is_hierarchy = isinstance(i_spline, _HierarchySpline)
        if is_hierarchy:
            i_spline_dict = _hierarchy_record(i_spline)
            if extraction_basis is not None:
                extraction = i_spline.extract.basis_data(extraction_basis)
                i_spline_dict["extraction"] = {
                    key: value.tolist() if isinstance(value, _np.ndarray) else value
                    for key, value in extraction.items()
                }
        elif isinstance(i_spline, _Spline):
            i_spline_dict = i_spline.todict(tolist=True)
        else:
            raise ValueError("Unsupported type in list")
        i_spline_dict["SplineType"] = i_spline.__class__.__qualname__
        # Append para_dim and dim
        i_spline_dict["dim"] = i_spline.dim
        i_spline_dict["para_dim"] = i_spline.para_dim

        if base64encoding:
            i_spline_dict["control_points"] = _base64.b64encode(
                _np.array(i_spline_dict["control_points"], dtype=_np.float64)
            ).decode("utf-8")
            if "weights" in i_spline_dict:
                i_spline_dict["weights"] = _base64.b64encode(
                    _np.array(i_spline_dict["weights"], dtype=_np.float64)
                ).decode("utf-8")

        # read what is stored: no helper is created, no zero patch allocated
        options = getattr(i_spline, "_show_options", None)
        i_spline_dict["show_options"] = dict(options or {})

        spline_dictonary_list.append(i_spline_dict)

    output_dict["SplineList"] = spline_dictonary_list

    with open(fname, "w") as file_pointer:
        file_pointer.write(_json.dumps(output_dict, indent=4))

    return output_dict
