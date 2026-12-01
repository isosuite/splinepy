import numpy as np
import pytest

import splinepy


@pytest.mark.parametrize("base64encoding", [True, False])
def test_json_roundtrip(four_patches, tmp_path, are_splines_equal, base64encoding):
    fname = str(tmp_path / "patches.json")
    splinepy.io.json.export(fname, four_patches, base64encoding=base64encoding)
    loaded = splinepy.io.json.load(fname)
    for spline, read in zip(four_patches, loaded, strict=True):
        assert are_splines_equal(spline, read)


@pytest.mark.parametrize("base64encoding", [True, False])
def test_json_multipatch_roundtrip(
    four_patches, tmp_path, are_splines_equal, base64encoding
):
    mp = splinepy.Multipatch(four_patches)
    _ = mp.interfaces  # populate interfaces
    mp.add_fields([[p.copy() for p in four_patches]], four_patches[0].dim)
    mp.show_options["c"] = "blue"

    fname = tmp_path / "mp.json"
    splinepy.io.json.export(fname, mp, base64encoding=base64encoding)
    loaded = splinepy.io.load(fname)

    assert isinstance(loaded, splinepy.Multipatch)
    np.testing.assert_array_equal(loaded.interfaces, mp.interfaces)
    assert len(loaded.patches) == len(mp.patches)
    assert len(loaded.fields) == 1
    assert loaded.show_options["c"] == "blue"
    for expected, actual in zip(mp.patches, loaded.patches, strict=True):
        assert are_splines_equal(expected, actual)
    for expected, actual in zip(
        mp.fields[0].patches, loaded.fields[0].patches, strict=True
    ):
        assert are_splines_equal(expected, actual)


def test_json_hierarchy_show_options_roundtrip(tmp_path):
    h = splinepy.helpme.create.box(1, 1).bspline.thb
    h.refine(box=[[0, 0], [0.5, 0.5]])
    h.show_options["c"] = "green"
    fname = tmp_path / "thb.json"
    splinepy.io.export(fname, h)
    loaded = splinepy.io.load(fname)[0]
    assert isinstance(loaded, splinepy.THBSpline)
    assert loaded.show_options["c"] == "green"
