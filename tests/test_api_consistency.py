"""Regression tests for public API consistency and validation."""

import numpy as np
import pytest

import splinepy


def test_bspline_uniform_refine_validation():
    b = splinepy.helpme.create.box(1, 1).bspline
    b.uniform_refine(np.int64(0), np.int64(1))
    assert len(b.knot_vectors[0]) == 5

    with pytest.raises(ValueError, match="non-negative integer"):
        b.uniform_refine(0, -1)
    with pytest.raises(TypeError):
        b.uniform_refine(0, True)
    with pytest.raises(ValueError, match="non-negative integer"):
        b.uniform_refine(0, [True])


def test_bezier_split_validation_and_scalar():
    bez = splinepy.helpme.create.box(1, 1)
    pieces = bez.split(0, 0.5)
    assert len(pieces) == 2

    unchanged = bez.split(0, [])
    assert len(unchanged) == 1
    assert unchanged[0] is not bez

    for bad in (0.0, 1.0, [-0.1], [1.1], [np.nan]):
        with pytest.raises(ValueError, match="Invalid split location"):
            bez.split(0, bad)


def test_multipatch_extractor_and_empty_guards():
    box3d = splinepy.helpme.create.box(1, 1, 1)
    mp = splinepy.Multipatch([box3d.bspline])

    assert box3d.extract.control_volumes.__name__ == "control_volumes"
    assert len(mp.extract.beziers()) == 1
    assert not hasattr(mp.extract, "bases")
    assert not hasattr(mp.extract, "spline")

    vols = mp.extract.volumes(np.int64(2))
    assert vols["element_type"] == "hexa"
    with pytest.raises(ValueError):
        mp.extract.volumes(True)

    with pytest.raises(ValueError):
        mp.uniform_refine(True)

    mp.add_fields([[box3d.bspline]], 3)
    with pytest.raises(TypeError):
        mp.spline_data["bad"] = True
    mp.spline_data["ok"] = np.int64(0)
    assert mp.spline_data[np.int64(0)] is mp.fields[0]

    empty = splinepy.Multipatch()
    with pytest.raises(ValueError, match="no patches"):
        empty.set_boundary([], [])
    assert empty.boundary_from_function(lambda x: np.ones(len(x), dtype=bool)) is None
    with pytest.raises(ValueError, match="empty Multipatch"):
        empty.spline_data["a"] = splinepy.SplineDataAdaptor(box3d)


def test_hierarchy_weights_shape_and_guards():
    nurbs = splinepy.helpme.create.box(1, 1).nurbs
    thb = nurbs.rationalthb
    assert thb.weights.shape == (len(thb.control_points), 1)
    assert splinepy.settings.NAME_TO_TYPE["THBSpline"] is splinepy.THBSpline

    sliced = splinepy.helpme.extract.spline(thb, 0, 0.5)
    assert sliced.para_dim == 1

    with pytest.raises(TypeError):
        splinepy.helpme.integrate.volume(thb)
    with pytest.raises(TypeError):
        splinepy.helpme.reparametrize.flip_axes(thb, [0])
    with pytest.raises(TypeError):
        splinepy.helpme.reparametrize.permute_parametric_axes(thb, [1, 0])
    with pytest.raises(TypeError):
        splinepy.helpme.fit.tensor(
            np.zeros((4, 2)), [2, 2], fitting_spline=thb
        )


def test_reparametrize_validation_and_return():
    b = splinepy.helpme.create.box(1, 1).bspline
    res = splinepy.helpme.reparametrize.permute_parametric_axes(b, (1, 0))
    assert res is not b

    with pytest.raises(ValueError, match="Permutation list invalid"):
        splinepy.helpme.reparametrize.permute_parametric_axes(b, [0, 1, 1])

    flipped = splinepy.helpme.reparametrize.flip_axes(b, np.int64(0))
    assert flipped is not b
    with pytest.raises(TypeError):
        splinepy.helpme.reparametrize.flip_axes(b, True)


def test_show_options_type_validation():
    b = splinepy.helpme.create.box(1, 1).bspline
    b.show_options["alpha"] = np.float64(0.5)
    b.show_options["cmap_n_colors"] = np.int64(8)
    with pytest.raises(TypeError):
        b.show_options["alpha"] = True
    with pytest.raises(TypeError):
        b.show_options["cmap_n_colors"] = False


def test_create_cone_surface_angle_and_iges_multipatch(tmp_path):
    half_cone = splinepy.helpme.create.cone(
        1.0, 2.0, volumetric=False, angle=180.0
    )
    assert half_cone.para_dim == 2
    pts = half_cone.sample([11, 3])
    assert pts[:, 1].min() >= -1e-12

    mp = splinepy.Multipatch([splinepy.helpme.create.box(1, 1).bspline])
    iges_path = tmp_path / "mp.iges"
    splinepy.io.export(iges_path, mp)
    loaded = splinepy.io.load(iges_path)
    assert len(loaded) == 1
