import numpy as np

import splinepy


def test_npz_roundtrip(four_patches, tmp_path, are_splines_equal):
    # numpy appends the extension to a name without one
    fname = str(tmp_path / "patches")
    splinepy.io.npz.export(fname, four_patches)
    loaded = splinepy.io.npz.load(fname + ".npz")
    for spline, read in zip(four_patches, loaded, strict=True):
        assert are_splines_equal(spline, read)


def test_npz_multipatch_roundtrip(four_patches, tmp_path, are_splines_equal):
    mp = splinepy.Multipatch(four_patches)
    _ = mp.interfaces
    mp.add_fields([[p.copy() for p in four_patches]], four_patches[0].dim)

    fname = tmp_path / "mp.npz"
    splinepy.io.export(fname, mp)
    loaded = splinepy.io.load(fname)

    assert isinstance(loaded, splinepy.Multipatch)
    np.testing.assert_array_equal(loaded.interfaces, mp.interfaces)
    assert len(loaded.fields) == 1
    for expected, actual in zip(mp.patches, loaded.patches, strict=True):
        assert are_splines_equal(expected, actual)
    for expected, actual in zip(
        mp.fields[0].patches, loaded.fields[0].patches, strict=True
    ):
        assert are_splines_equal(expected, actual)
