import numpy as _np

from splinepy import settings as _settings
from splinepy import spline as _spline
from splinepy import splinepy_core as _core
from splinepy import utils as _utils


class BezierBase(_spline.TensorSpline):
    r"""Bezier Base. Contains extra operations that are only
    available for bezier families.

    Passes all arguments to :code:`super.__init__()`, see :class:`.TensorSpline`.

    Beziers are a special type of spline where the basis functions have
    a global support. The basis functions are given by the so-called
    *Berstein polynomials*

    .. math::
            B^{i;p}(u) = \binom{p}{i} u^i (1-u)^{p-i}

    The parametric domain of a Bezier spline is always a multi-dimensional
    hypercube, that is :math:`\Omega_{param}=[0,1]^{N_{param}}`.
    We refer to the documentation of the classes :class:`.Bezier` and
    :class:`.RationalBezier` for explanations how to construct splines using
    Berstein polynomials as basis.

    Moreover, we like to make the point that Bezier splines can also be seen
    as a special type of B-Splines with open knot vectors (i.e., the first and
    last entry are repeated :math:`p+1`-times) that do not feature additional
    internal knots.

    For usage examples, we once again refer to the derived classes
    :class:`.Bezier` and :class:`.RationalBezier`.
    """

    __slots__ = ()

    def __mul__(self, factor):
        """
        Overloads multiplication between splines with different types of
        degrees

        The resulting spline fulfills the equation
          factora(t) * factorb(t) = result(t)

        Parameters
        ----------
        factor :  float or BezierBase
          Spline with compatible dimensionality

        Returns
        -------
        multiplied : Bezier or RationalBezier
          New spline with updated types
        """
        # scalar
        if isinstance(factor, (int, float, _np.number)) and not isinstance(
            factor, bool
        ):
            result = self.copy(saved_data=False)
            result.control_points *= float(factor)
            return result

        # Only Bezier families, by real type: others (a proxy of a patch
        # answers isinstance too) get to handle the reflected operation
        if not issubclass(type(factor), BezierBase):
            return NotImplemented

        # Dimension compatibility is checked in C++.
        return _core.multiply(self, factor)

    def __add__(self, summand):
        """
        Calculates the spline that forms the sum of the summand and the
        current spline (function argument)

        The resulting spline fulfils the equation
          self(t) + summand(t) = result(t)

        Parameters
        ----------
        summand: type(self)
          spline with same parametric and physical dimension

        Returns
        -------
        added: type(self)
          New spline that describes sum
        """
        if not issubclass(type(summand), BezierBase):
            return NotImplemented  # see __mul__
        # same type check, same para dim check, same dim check done in cpp
        return _core.add(self, summand)

    def derivative_spline(self, orders):
        r"""
        Calculates the spline that describes the requested derivative in a
        close-form representation of the the same spline-type.

        Parameters
        ----------
        orders: (para_dim,) array-like
          requested orders

        Returns
        -------
        derivative_spline : BezierBase
        """
        # Ensure array-type
        orders = _utils.data.enforce_contiguous(orders, dtype="int32")
        # dimension compatibility checked in cpp
        return _core.derivative_spline(self, orders)

    def compose(self, inner_function, compute_sensitivities=False):
        r"""
        Calculates the spline that forms the composition of the inner function
        spline (function argument), using the caller spline as the outer (or
        deformation function).

        Given an outer function :math:`\mathcal{T}` and an inner function
        (spline) :math:`\mathcal{K}`, this function returns a new spline
        function :math:`\mathcal{M}` that represents the composition:

        .. math:: \mathcal{M}(\mathbf{u}) =
                  \mathcal{T}\big(\mathcal{K}(\mathbf{u})\big)
                  \quad \forall \mathbf{u}

        If the flag `compute_sensitivities` is set, compose also returns the
        derivative of the composed spline with respect to the outer function's
        control point positions. This corresponds to the basis function
        representation (which is given by a scalar valued spline).
        This functionality differs from :func:`.composition_derivative`, which
        computes the derivatives concerning the inner functions geometric
        parametrization.

        Given an outer function :math:`\mathcal{T}` with control points
        :math:`C_i` and an inner function :math:`\mathcal{K}`. This function
        computes:

        .. math:: \frac{\partial\mathcal{T}(\mathcal{K})}{\partial C_i}
                  (\mathbf{u}) =
                  B_i\big(\mathcal{K}\big)(\mathbf{u}) \quad \forall \mathbf{u}

        where :math:`B_i` represents the basis function associated to control
        point :math:`C_i`.


        Parameters
        ----------
        inner_function : BezierBase
          Bezier-Type Spline that represents inner function
        compute_sensitivities : bool
          Flag for return values. If set to true returns also sensitivities,
          default False

        Returns
        -------
        composed : BezierBase
          Composed function
        sensitivities : list (optional)
          List all splines that represents the derivatives with respect to
          internal control points
        """
        # dimension compatibility checked in cpp
        composed = _core.compose(self, inner_function)

        if compute_sensitivities:
            sensitivities = _core.compose_sensitivities(
                self, inner_function
            )
            return composed, sensitivities
        return composed

    @staticmethod
    def compose_batch(
        outers, inners, compute_sensitivities=False, nthreads=None
    ):
        r"""
        Composes every outer spline with every inner spline, see
        :meth:`compose` for a single pair.

        The composed Bernstein basis depends on the outer degrees and the inner
        spline, but not on the outer control points. It is built once per
        inner spline and shared by all outers, which makes this much cheaper
        than calling :meth:`compose` for each pair. A typical use is a refined
        spline that is split into Bezier elements (``outers``), each filled
        with the same microstructure patches (``inners``).

        Parameters
        ----------
        outers : list
          Bezier-Type splines with identical degrees, dim and rationality.
        inners : list
          Bezier-Type splines. ``inner.dim`` has to match ``outer.para_dim``.
        compute_sensitivities : bool
          If set, the sensitivities are returned as well, default False
        nthreads : int, optional
          Number of threads, defaults to ``settings.NTHREADS``.

        Returns
        -------
        composed : list
          ``composed[o][i]`` is the composition of ``outers[o]`` with
          ``inners[i]``.
        sensitivities : list (optional)
          ``sensitivities[o][i]`` is the list of sensitivities of
          ``composed[o][i]``, see :meth:`compose`.
        """
        outers, inners = list(outers), list(inners)
        nthreads = int(_settings.NTHREADS if nthreads is None else nthreads)

        composed = _core.compose_batch(outers, inners, nthreads)
        if not compute_sensitivities:
            return composed

        sensitivities = _core.compose_sensitivities_batch(
            outers, inners, nthreads
        )
        return composed, sensitivities

    @staticmethod
    def composition_derivative_batch(
        outers, inners, inner_derivatives, nthreads=None
    ):
        r"""
        Batched :meth:`composition_derivative`: pairs every outer with every
        inner, with the derivative ``inner_derivatives[i]`` of ``inners[i]``.
        Shares the composed basis like :meth:`compose_batch`.

        Parameters
        ----------
        outers : list
          Bezier-Type splines with identical degrees, dim and rationality.
        inners : list
          Bezier-Type splines.
        inner_derivatives : list
          One derivative spline per inner.
        nthreads : int, optional
          Number of threads, defaults to ``settings.NTHREADS``.

        Returns
        -------
        composition_ders : list
          ``composition_ders[o][i]`` belongs to ``outers[o]`` and
          ``inners[i]``.
        """
        nthreads = int(_settings.NTHREADS if nthreads is None else nthreads)
        return _core.composition_derivative_batch(
            list(outers), list(inners), list(inner_derivatives), nthreads
        )

    def composition_derivative(self, inner, inner_derivative):
        r"""
        Derivative of composition when given the differentiated inner function
        with constant outer function. This function differs from
        :func:`.compose_sensitivities`, which computes the derivatives
        concerning the outer function's control point positions.

        Given an outer function :math:`\mathcal{T}` and an inner function
        :math:`\mathcal{K}` with its derivative with respect to some design
        variable :math:`\alpha`, i.e.,
        :math:`\frac{\partial \mathcal{K}}{\partial \alpha}`, this function
        returns the derivative of the composed geometry in the form
        :math:`\frac{\partial \mathcal{T}(\mathcal{K})}{\partial\alpha}` by
        computing.

        .. math:: \frac{\partial\mathcal{T}(\mathcal{K})}{\partial\alpha} =
                  \frac{\partial \mathcal{T}}{\partial u}(\mathcal{K})\cdot
                  \frac{\partial \mathcal{K}}{\partial \alpha}

        Here :math:`u` refers to the parametric coordinates of the deformation
        function.

        Parameters
        ----------
        inner: BezierBase
        inner_derivative: BezierBase

        Returns
        -------
        composition_der: BezierBase
        """
        # compatibility check is done in cpp
        return _core.composition_derivative(
            self, inner, inner_derivative
        )

    def split(self, para_dim, locations):
        """
        Splits spline at given locations along the given para_dim.

        Parameters
        ----------
        para_dim: int
        locations: float or 1D array-like
          Split coordinate(s) strictly inside (0, 1).

        Returns
        -------
        split: list
          list of split splines. Self stays intact.
        """
        locations = _np.atleast_1d(_np.asarray(locations, dtype="float64"))
        if locations.ndim != 1:
            raise ValueError("Split locations must be a scalar or 1D array-like.")
        if locations.size == 0:
            return [self.copy(saved_data=False)]
        if (
            not _np.isfinite(locations).all()
            or (locations <= 0).any()
            or (locations >= 1).any()
        ):
            raise ValueError("Invalid split location. Should be in (0, 1).")
        return _core.split(self, para_dim, locations)

    def extract_dim(self, dim):
        """
        Extracts a single physical dimension of a spline.

        Parameters
        ----------
        dim: int

        Returns
        -------
        extracted: type(self)
        """
        if dim >= self.dim:
            raise ValueError(f"Can't extract ({dim}) dim from {self.name}.")

        return _core.extract_dim(self, dim)


class Bezier(BezierBase):
    r"""
    Bezier (Spline).

    Passes all arguments to :code:`super.__init__()`, see :class:`.BezierBase`.

    We can distinguish between different types of splines depending on the
    dimension of the parametric space.

    .. note::
        For simplicity, we restrict ourselves to the three most common types
        of splines in the following, namely curves, surfaces and volumes,
        although :code:`splinepy` also supports higher dimensions, see
        the documentation of :class:`.Spline` for more information.

    1. A spline of degree :math:`p` with :math:`(p+1)` control points
    :math:`P^i\in\mathbb{R}^{N_{phys}}` and a one-dimensional parameter space
    (i.e., :math:`N_{param}=1`) corresponds to a line embedded into the
    physical space:

    .. math::
            C(u) = \sum_{i=0}^{l} B^{i;p}(u) P^i

    2. A spline of degrees :math:`p,q` with :math:`(p+1)\cdot(q+1)` control
    points :math:`P^{i,j}\in\mathbb{R}^{N_{phys}}` and a two-dimensional
    parameter space (i.e., :math:`N_{param}=2`) corresponds to a surface,
    embedded into the physical space:

    .. math::
            S(u,v) = \sum_{i=0}^{l} \sum_{j=0}^{m} B^{i;p}(u) B^{j;q}(v)
                P^{i,j}

    Due to the tensor-product nature of the Bezier basis functions, this is
    often rewritten as in terms of multi-variate basis functions

    .. math::
            \tilde{B}^{i,j;p,q}(u,v) := B^{i;p}(u) B^{j;q}(v)

    3. A spline of degrees :math:`p,q,r` with :math:`(p+1)\cdot(q+1)\cdot(r+1)`
    control points :math:`P^{i,j,k}\in\mathbb{R}^{N_{phys}}` and a
    three-dimensional parameter space (i.e., :math:`N_{param}=3`) corresponds
    to a volume, embedded into the physical space:

    .. math::
            V^B(u,v,w) = \sum_{i=0}^{l} \sum_{j=0}^{m} \sum_{k=0}^{n}
                B^{i;p}(u) B^{j;q}(v) B^{k;r}(w) P^{i,j,k}

    Here, we can introduce the multi-variate basis functions

    .. math::
            \tilde{B}^{i,j,k;p,q,r}(u,v,w) := B^{i;p}(u) B^{j;q}(v)
                B^{k;r}(w)

    Higher-dimensional instances are constructed accordingly.

    **Usage**:

    .. code-block:: python

        # Polynomial Bezier surface
        polynomial_bezier = splinepy.Bezier(
            degrees=[2, 1],
            control_points=[
                [0.0, 0.0],
                [1.0, 0.0],
                [2.0, 1.0],
                [0.0, 2.0],
                [1.0, 1.0],
                [2.0, 2.0],
            ],
        )

    Parameters
    -----------
    degrees: (para_dim,) list-like
    control_points: (m, dim) list-like

    Returns
    --------
    None
    """

    __slots__ = ()

    def __init__(self, degrees=None, control_points=None):
        super().__init__(
            degrees=degrees,
            control_points=control_points,
        )

    @property
    def thb(self):
        """Return a single-level THB spline with the same geometry.

        Parameters
        ----------
        None

        Returns
        -------
        spline : THBSpline
        """
        from splinepy.hierarchy import THBSpline

        return THBSpline.from_bspline(self.bspline)

    @property
    def rationalthb(self):
        """Return a single-level rational THB spline with the same geometry.

        Parameters
        ----------
        None

        Returns
        -------
        spline : RationalTHBSpline
        """
        from splinepy.hierarchy import RationalTHBSpline

        return RationalTHBSpline.from_bspline(self.nurbs)

    @property
    def bezier(self):
        """Return a Bezier with the same geometry.

        Parameters
        ----------
        None

        Returns
        -------
        spline : Bezier
        """
        return self.copy(saved_data=False)

    @property
    def rationalbezier(self):
        """Return a RationalBezier with the same geometry.

        Parameters
        ----------
        None

        Returns
        -------
        spline : RationalBezier
        """
        return _settings.NAME_TO_TYPE["RationalBezier"](
            **self.todict(), weights=_np.ones((self.cps.shape[0], 1))
        )

    @property
    def bspline(self):
        """Return a BSpline with the same geometry.

        Parameters
        ----------
        None

        Returns
        -------
        spline : BSpline
        """
        return _settings.NAME_TO_TYPE["BSpline"]._retyped(
            _core.same_spline_with_knot_vectors(self)
        )

    @property
    def nurbs(self):
        """Return a NURBS with the same geometry.

        Parameters
        ----------
        None

        Returns
        -------
        spline : NURBS
        """
        return _settings.NAME_TO_TYPE["NURBS"]._retyped(
            _core.same_spline_with_knot_vectors(self.rationalbezier)
        )
