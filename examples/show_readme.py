"""Renders the images of the README, section by section.

The viewer runs offscreen (needs ``pip install playwright`` and
``playwright install chromium``); no browser window opens. The images are
written to the directory given as the first argument, by default
``readme_images``. To update the README, pass ``docs/source/_static``.
"""

import pathlib
import sys

import numpy as np

import splinepy

# for consistent viewing for both dark and light modes
bg = "grey"
out = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "readme_images")
out.mkdir(parents=True, exist_ok=True)


def save(name, viewer, width=1440, height=480):
    """Writes ``viewer`` to ``out/name.png``."""
    viewer.screenshot(out / f"{name}.png", width=width, height=height)
    print("wrote", out / f"{name}.png")


def points(x, color):
    """Point set with its own color, drawn on top of a spline."""
    return splinepy.mesh.make_mesh(
        "vertex", np.atleast_2d(x), show_options={"c": color, "r": 10}
    )


### 1. NURBS
nurbs = splinepy.NURBS(
    degrees=[2, 1],
    knot_vectors=[
        [0, 0, 0, 1, 1, 1],
        [0, 0, 1, 1],
    ],
    control_points=[
        [-1.0, 0.0],
        [-1.0, 1.0],
        [0.0, 1.0],
        [-2.0, 0.0],
        [-2.0, 2.0],
        [0.0, 2.0],
    ],
    weights=[
        [1.0],
        [2**-0.5],
        [1.0],
        [1.0],
        [2**-0.5],
        [1.0],
    ],
)
save("readme_nurbs", nurbs.show(background=bg, open=False), 720, 720)

### 2. Modifications
modified = nurbs.copy()
modified.control_points /= 2.0
modified.control_points[[3, 4, 5]] *= [1.3, 2.0]
multi_index = modified.multi_index
modified.control_points[multi_index[0, 1]] = [-1.5, -0.3]
modified.control_points[multi_index[2, :]] += [2.0, 0.1]
view1 = modified.copy()

modified.elevate_degrees([0, 1])
view2 = modified.copy()

modified.insert_knots(1, [0.5])
view3 = modified.copy()

save(
    "readme_modifications",
    splinepy.show(
        ["1", view1], ["2", view2], ["3", view3], background=bg, open=False
    ),
)

# local refinement with hierarchical splines
coarse = nurbs.copy()
coarse.uniform_refine(n_knots=[3, 3])
thb = splinepy.THBSpline.from_bspline(coarse)
levels = []
for r in [0.4, 0.2, 0.1]:
    thb.refine(box=[[0.5 - r, 0.0], [0.5 + r, r]])
    levels.append([f"{len(thb.levels)} levels", thb.copy()])
save(
    "readme_hierarchy",
    splinepy.show(*levels, control_points=False, background=bg, open=False),
)

### 3. Evaluate
queries = [
    [0.1, 0.2],
    [0.4, 0.5],
    [0.1156, 0.9091],
]
physical_coordinates = nurbs.evaluate(queries)
colors = ["red", "gold", "blue"]
save(
    "readme_evaluate",
    splinepy.show(
        [
            "Parametric",
            nurbs.create.parametric_view(),
            *(points(q, c) for q, c in zip(queries, colors, strict=True)),
        ],
        [
            "Physical",
            nurbs,
            *(
                points(p, c)
                for p, c in zip(physical_coordinates, colors, strict=True)
            ),
        ],
        background=bg,
        open=False,
    ),
    1440,
    720,
)

# data on a spline: Gaussian curvature and isophotes of a wavy surface
surface = splinepy.helpme.create.box(2, 2).bspline
surface.elevate_degrees([0, 0, 1, 1])
surface.uniform_refine(n_knots=[3, 3])
x, y = surface.control_points.T
surface.control_points = np.c_[x, y, 0.3 * np.sin(3 * x) * np.cos(2 * y)]


def dot(a, b):
    return (a * b).sum(axis=1)


def gaussian_curvature(s, on):
    du, dv = s.derivative(on, [1, 0]), s.derivative(on, [0, 1])
    n = np.cross(du, dv)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    L, M, N = (
        dot(s.derivative(on, o), n) for o in ([2, 0], [1, 1], [0, 2])
    )
    return (L * N - M**2) / (dot(du, du) * dot(dv, dv) - dot(du, dv) ** 2)


def isophotes(s, on):
    n = np.cross(s.derivative(on, [1, 0]), s.derivative(on, [0, 1]))
    return np.cos(40 * np.arccos(n[:, 2] / np.linalg.norm(n, axis=1)))


curvature, zebra = surface.copy(), surface.copy()
curvature.spline_data["K"] = splinepy.SplineDataAdaptor(
    surface, function=gaussian_curvature
)
curvature.show_options.update(data="K", cmap="coolwarm", vmin=-1.5, vmax=1.5)
zebra.spline_data["zebra"] = splinepy.SplineDataAdaptor(
    surface, function=isophotes
)
zebra.show_options.update(
    data="zebra", cmap="gray", lighting="off", knots=False, resolutions=300
)
save(
    "readme_data",
    splinepy.show(
        ["Gaussian curvature", curvature],
        ["isophotes", zebra],
        control_points=False,
        background=bg,
        open=False,
    ),
    1440,
    720,
)

### 4.1 Create
box = splinepy.helpme.create.box(1, 2, 3)
disk = splinepy.helpme.create.disk(outer_radius=3, inner_radius=2, angle=256)
torus = splinepy.helpme.create.torus(torus_radius=3, section_outer_radius=1.5)
save(
    "readme_create_basic",
    splinepy.show(
        ["box", box], ["disk", disk], ["torus", torus], background=bg, open=False
    ),
)

extruded = nurbs.create.extruded(extrusion_vector=[1, 2, 3])
revolved = nurbs.create.revolved(axis=[1, 0, 0], center=[-1, -1, 0], angle=50)
save(
    "readme_create_derived",
    splinepy.show(
        ["extruded", extruded], ["revolved", revolved], background=bg, open=False
    ),
    1440,
    720,
)

# a hook trajectory, as in show_swept.py
trajectory = splinepy.BSpline(
    degrees=[3],
    knot_vectors=[[0, 0, 0, 0, 0.2, 0.4, 0.6, 0.8, 0.9, 1, 1, 1, 1]],
    control_points=[
        [0.5, 0],
        [0.5, 2],
        [1.0, 3],
        [2.0, 4],
        [2.15, 5],
        [1.8, 5.9],
        [1.0, 6.2],
        [-0.25, 6],
        [-0.5, 5],
    ],
)
trajectory.uniform_refine(0, 1)
circle = splinepy.helpme.create.circle(0.5).nurbs
swept = splinepy.helpme.create.swept(
    trajectory=trajectory,
    cross_section=circle,
    cross_section_normal=None,
    anchor="auto",
    set_on_trajectory=False,
    rotation_adaption=None,
)
save(
    "show_swept",
    splinepy.show(
        ["Trajectory", trajectory],
        ["1D Cross Section", circle],
        ["Swept Surface", swept],
        resolution=51,
        control_mesh=False,
        control_point_ids=False,
        background=bg,
        open=False,
    ),
)

### 4.2 Extract
control_mesh = nurbs.extract.control_mesh()
control_points = nurbs.extract.control_points()
mesh = nurbs.extract.faces([201, 33])
save(
    "readme_extract_mesh",
    splinepy.show(
        ["control mesh", splinepy.mesh.unique_edges(control_mesh)],
        ["control points", control_points],
        ["spline", mesh],
        background=bg,
        open=False,
    ),
)

boundaries = nurbs.extract.boundaries()
partial = nurbs.extract.spline(0, [0.5, 0.78])
partial_partial = nurbs.extract.spline(0, [0.1, 0.3]).extract.spline(
    1, [0.65, 0.9]
)
bases = nurbs.extract.bases()
inserted = nurbs.copy()
inserted.insert_knots(0, [0.13, 0.87])
beziers_patches = inserted.extract.beziers()
save(
    "readme_extract_spline",
    splinepy.show(
        ["boundaries and part of splines", boundaries, partial, partial_partial],
        ["beziers", beziers_patches],
        ["bases", bases],
        background=bg,
        open=False,
    ),
)

### 4.3 Free-form deformation
mesh = splinepy.helpme.create.torus(2, 1).extract.faces([100, 100, 100])
ffd = splinepy.FFD(mesh=mesh)
multi_index = ffd.spline.multi_index
ffd.spline.control_points[multi_index[-1, :, -1]] += [3, 0.5, 0.1]
ffd.spline.show_options["alpha"] = 0.3
save("readme_ffd", ffd.show(background=bg, open=False))

### 4.4 Fitting
data = [
    [-0.955, 0.293],
    [-0.707, 0.707],
    [-0.293, 0.955],
    [-1.911, 0.587],
    [-1.414, 1.414],
    [-0.587, 1.911],
]
curve, residual_curve = splinepy.helpme.fit.curve(data, degree=2)
surface, residual_surface = splinepy.helpme.fit.surface(
    data, size=[3, 2], fitting_spline=nurbs
)
d = points(data, "blue")
save(
    "readme_fit",
    splinepy.show(
        ["curve fit", curve, d],
        ["surface fit", surface, d],
        background=bg,
        open=False,
    ),
    1440,
    720,
)

### 5. Microstructure
save(
    "readme_tiles",
    splinepy.microstructure.tiles.show(
        ncols=5, alpha=0.5, background=bg, open=False
    ),
    1440,
    864,
)

microstructure = splinepy.Microstructure()
microstructure.deformation_function = nurbs
microstructure.microtile = splinepy.microstructure.tiles.get("Cross2D")
microstructure.tiling = [5, 3]
save("readme_microstructure", microstructure.show(background=bg, open=False))
generated = microstructure.create()

### 6. Multipatch
left = nurbs.extract.boundaries()[3]


def is_left_bdr(x):
    return (left.proximities(x, return_verbose=True)[3] < 1e-8).ravel()


generated.boundary_from_function(is_left_bdr, boundary_id=5)
save(
    "readme_multipatch",
    splinepy.show(
        ["All", generated],
        ["Boundaries", generated.boundary_multipatch()],
        ["Boundary 5", generated.boundary_multipatch(5)],
        control_points=False,
        background=bg,
        open=False,
    ),
)

### 7. Vector graphics
splinepy.io.svg.export(str(out / "nurbs.svg"), nurbs, background=bg)
print("wrote", out / "nurbs.svg")
