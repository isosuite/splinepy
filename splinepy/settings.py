"""splinepy/splinepy/settings.py
Convenient global variables.
"""


def __splinepy_name_to_type__():
    """Workaround to provide flexible string to type conversion without
    causing circular import
    """
    from splinepy import NURBS as _NURBS
    from splinepy import Bezier as _Bezier
    from splinepy import BSpline as _BSpline
    from splinepy import HBSpline as _HBSpline
    from splinepy import Multipatch as _Multipatch
    from splinepy import RationalBezier as _RationalBezier
    from splinepy import RationalHBSpline as _RationalHBSpline
    from splinepy import RationalTHBSpline as _RationalTHBSpline
    from splinepy import THBSpline as _THBSpline

    return {
        "Bezier": _Bezier,
        "RationalBezier": _RationalBezier,
        "BSpline": _BSpline,
        "NURBS": _NURBS,
        "HBSpline": _HBSpline,
        "RationalHBSpline": _RationalHBSpline,
        "THBSpline": _THBSpline,
        "RationalTHBSpline": _RationalTHBSpline,
        "Multipatch": _Multipatch,
    }


TOLERANCE = 1e-11
"""
Default tolerance for any operation that involves floats
"""

NTHREADS = 1
"""
Default number of threads.
"""

NAME_TO_TYPE = None
"""
String to Type conversion. Any function that may return different types should
use this. If you have derived classes, replace this with your own conversion
dict. In splinepy, this is set in __init__.
"""

CHECK_BOUNDS = True
"""
Bool to check bounds of queries on tensor splines and multipatches if
requested. Can be set to false to accelerate process. Hierarchical splines
always require in-domain queries to locate leaf cells.
"""
