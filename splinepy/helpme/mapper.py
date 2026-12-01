"""
Helps you map derivatives of fields and basis function into the physical
(image) domain
"""

import numpy as _np

from splinepy._base import SplinepyBase as _SplinepyBase


class Mapper(_SplinepyBase):
    r"""Map expressions and derivatives into the physical domain using a
    geometric mapper

    The mapper has access to two fields: the solution field and the underlying
    geometry representation, both are assumed to be spline-functions. Hence, we
    assume a geometry representation in the form:

    .. math:: x_i (\mathbf{u}) = \sum_b N^b (\mathbf{u}) x^b_i

    as well as a field representation in the form :

    .. math:: f_i (\mathbf{u}) = \sum_a N^a (\mathbf{u}) f^a_i

    With :math:`x_i`, :math:`f_i` being (vector valued) geometry and solution
    field functions, with their respective shape/basis functions :math:`N^b`,
    :math:`N^a` and their associated coefficients/control points, :math:`x^b_i`
    and :math:`f^a_i`. Further, using the definition of the Jacobian and it's
    inverse we can write

    .. math:: \mathbf{J}^{-1} = \bar{\mathbf{J}}
    .. math:: J_{ij} = \frac{\partial x_i}{\partial u_j}
    .. math:: \bar{J}_{ij} = \frac{\partial u_i}{\partial x_j}

    Basis function derivatives of the first order can be mapped into the
    physical domain, using the following equation:

    .. math:: \frac{\partial N^a}{\partial x_i} =
      \frac{ \partial N^a}{\partial u_j} \frac{ \partial u_j}{\partial x_i} =
      \frac{\partial N^a}{ \partial u_j} \bar{J}_{ji}

    Using the definition of the solution field, field gradients (and
    divergences) can be computed in a similar fashion

    .. math:: \frac{\partial f_i}{\partial x_j} =
        \sum_a \frac{\partial N^a}{\partial x_j} f^a_i

    Divergences are computed by summing up the respective components.

    Second order derivatives of the basis function values with respect to the
    reference coordinates are written as (similar for :math:`H^b`):

    .. math:: H^a_{ij} = \frac{\partial^2 N^a}{\partial u_i\partial u_j}

    The hessians can be mapped into physical space using the following
    equation:

    .. math:: \frac{\partial^2 N^a}{\partial x_i\partial x_j} =
      \bar{J}_{li} \left(
        H^a_{kl} - \frac{\partial N^a}{\partial u_n}\bar{J}_{nm} x^b_m H^b_{lk}
      \right) \bar{J}_{kj}

    Here, the expression :math:`x^b_mH^b_{lk}` represents the Hessian of the
    geometric reference spline :math:`\tilde{H}_{mlk}`, which can sometimes be
    calculated more efficiently using spline methods implemented in SplineLib
    and Bezman.

    Here we used the following identity:

    .. math:: \frac{\partial \bar{J}_{li} }{\partial u_k} =
      - \bar{J}_{lm} \frac{\partial J_{mn}}{\partial u_k} \bar{J}_{ni}\\


    Parameters
    ----------
    field : spline
      Field that is to be mapped
    reference : spline
      Reference for mapping (geometry)
    """

    def __init__(self, field, reference):
        self._field_reference = field
        self._geometry_reference = reference

        # Check the parametric dimensions
        if not reference.para_dim == field.para_dim:
            raise ValueError("Parametric dimension mismatch")
        if not reference.para_dim == reference.dim:
            raise ValueError(
                "Mismatch between physical and parametric dimension for "
                "geometry representation"
            )
        # Easy access
        self._para_dim = reference.para_dim

    def basis_function_derivatives(
        self,
        queries,
        gradient=False,
        hessian=False,
        laplacian=False,
        nthreads=None,
    ):
        """Function to retrieve more than one basis function derivative

        More efficient implementation if more than one derivative is required,
        as many values can be precalculated. See class documentation for more
        details.

        Parameters
        ----------
        queries: (n, para_dim) array-like
          Evaluation points in the parametric domain
        gradient : bool
          Evaluate Basis Function Gradient mapped into the physical domain
        hessian : bool
          Evaluate Basis Function Hessian mapped into the physical domain
        laplacian : bool
          Evaluate Basis Function Laplacian mapped into the physical domain
        nthreads: int
          Number of threads available for the computation

        Returns
        -------
        results : dict
          Dictionary with required values stored with same name as function
          arguments
        """
        # Naming convention for indices (more indices follow from
        # implementation details in class documentation):
        # q : query-point
        # s : support-index
        # a : solution field shape_function
        # b : geometry field shape_function
        self._logd("Evaluating basis function gradients in physical space")
        queries = _np.ascontiguousarray(queries, dtype="float64")

        # Precompute required values
        invjacs = _np.linalg.inv(
            self._geometry_reference.jacobian(queries, nthreads)
        )
        results = {}

        derivatives, support = self._field_reference.basis_derivative_and_support(
            queries, _np.eye(self._para_dim, dtype=int), nthreads=nthreads
        )
        # A single order omits the order axis. The support width of a
        # hierarchical field depends on the leaves touched by this batch.
        bf_gradients = derivatives.reshape(
            len(queries), self._para_dim, support.shape[1]
        ).swapaxes(1, 2)
        results["support"] = support
        if gradient:
            results["gradient"] = _np.einsum(
                "qsi,qij->qsj", bf_gradients, invjacs, optimize=True
            )

        if hessian or laplacian:
            # Retrieve basis function hessians from both the geometry as from
            # the field
            bf_hessians = _np.empty(
                (
                    *support.shape,
                    self._para_dim,
                    self._para_dim,
                )
            )
            for i in range(self._para_dim):
                for j in range(i, self._para_dim):
                    bf_hessians[:, :, i, j] = (
                        self._field_reference.basis_derivative(
                            queries=queries,
                            orders=_np.eye(1, M=self._para_dim, k=i, dtype=int)
                            + _np.eye(1, M=self._para_dim, k=j, dtype=int),
                            nthreads=nthreads,
                        )
                    )
                    if i != j:
                        bf_hessians[:, :, j, i] = bf_hessians[:, :, i, j]
            # This is unnecessary if isoparametric (but if only field is high
            # order, this is more efficient)
            geo_hessians = _np.empty(
                (
                    queries.shape[0],
                    self._para_dim,  # dim==para_dim
                    self._para_dim,
                    self._para_dim,
                )
            )
            for i in range(self._para_dim):
                for j in range(i, self._geometry_reference.para_dim):
                    geo_hessians[:, :, i, j] = (
                        self._geometry_reference.derivative(
                            queries=queries,
                            orders=_np.eye(1, M=self._para_dim, k=i, dtype=int)
                            + _np.eye(1, M=self._para_dim, k=j, dtype=int),
                            nthreads=nthreads,
                        )
                    )
                    if i != j:
                        geo_hessians[:, :, j, i] = geo_hessians[:, :, i, j]

            # Overwrite bf_hessians (see documentation for indices)
            bf_hessians -= _np.einsum(
                "qan,qnm,qmlk->qalk",
                bf_gradients,
                invjacs,
                geo_hessians,
                optimize=True,
            )
        if hessian:
            results["hessian"] = _np.einsum(
                "eli,ealk,ekj->eaij",
                invjacs,
                bf_hessians,
                invjacs,
                optimize=True,
            )
        if laplacian:
            if hessian:
                results["laplacian"] = _np.einsum(
                    "eaii->ea", results["hessian"], optimize=True
                )
            else:
                results["laplacian"] = _np.einsum(
                    "eli,ealk,eki->ea",
                    invjacs,
                    bf_hessians,
                    invjacs,
                    optimize=True,
                )

        return results

    def field_derivatives(
        self,
        queries,
        gradient=False,
        divergence=False,
        hessian=False,
        laplacian=False,
        basis_function_values=False,
        nthreads=None,
    ):
        """Function to retrieve more than one field derivative

        More efficient implementation if more than one derivative is required.
        Can also return basis function values if both are required, e.g., for
        some assembly. See class documentation for more details.

        Parameters
        ----------
        queries: (n, para_dim) array-like
          Evaluation points in the parametric domain
        gradient : bool
          Evaluate Gradient mapped into the physical domain
        divergence : bool
          Evaluate Divergenec of a vector field
        hessian : bool
          Evaluate Hessian mapped into the physical domain
        laplacian : bool
          Evaluate Laplacian mapped into the physical domain
        basis_function_values : bool
          Return basis function derivatives in dictionary
        nthreads: int
          Number of threads available for the computation

        Returns
        -------
        results : dict
          Dictionary with required values stored with same name as function
          arguments (basis function derivatives as dictionary in dictionary)
        """
        return self._field_derivatives(
            queries, gradient, divergence, hessian, laplacian, basis_function_values,
            nthreads=nthreads,
        )

    def _field_derivatives(
        self,
        queries,
        gradient=False,
        divergence=False,
        hessian=False,
        laplacian=False,
        basis_function_values=False,
        nthreads=None,
        out=None,
    ):
        if out is not None:
            if not (
                isinstance(out, _np.ndarray)
                and out.dtype == _np.float64
                and out.flags.writeable
                and out.flags.c_contiguous
            ):
                raise ValueError("out must be a writable, C-contiguous float64 array.")
            n = len(queries)
            dim = self._field_reference.dim
            if gradient:
                shape = (n, dim, self._para_dim)
            elif hessian:
                shape = (n, dim, self._para_dim, self._para_dim)
            elif laplacian:
                shape = (n, dim)
            else:
                shape = (n,)
            if out.shape != shape:
                raise ValueError(f"out has the wrong shape, expected {shape}.")
            for spline in (self._field_reference, self._geometry_reference):
                if _np.shares_memory(out, spline.control_points) or (
                    spline.is_rational and _np.shares_memory(out, spline.weights)
                ):
                    raise ValueError("out must not overlap spline property arrays.")

        # Compute required basis function values
        as_dictionary = self.basis_function_derivatives(
            queries=queries,
            gradient=(gradient or divergence),
            hessian=hessian,
            laplacian=laplacian,
            nthreads=nthreads,
        )

        results = {}
        supports = as_dictionary["support"]
        if basis_function_values:
            results["basis_function_values"] = as_dictionary
        if gradient or divergence or hessian or laplacian:
            coefficients = self._field_reference.control_points[supports, :]
        if gradient:
            results["gradient"] = _np.einsum(
                "qsd,qsv->qvd",
                as_dictionary["gradient"],
                coefficients,
                optimize=True,
                out=out,
            )
        if divergence:
            # Can only be performed on vector fields with para_dim=dim
            if self._field_reference.para_dim == self._field_reference.dim:
                if gradient:
                    results["divergence"] = _np.einsum(
                        "qii->q", results["gradient"], optimize=True
                    )
                else:
                    results["divergence"] = _np.einsum(
                        "qsd,qsd->q",
                        as_dictionary["gradient"],
                        coefficients,
                        optimize=True,
                        out=out,
                    )
            else:
                raise ValueError(
                    "Divergence can only be performed on vector fields with "
                    "para_dim = dim"
                )

        if hessian:
            results["hessian"] = _np.einsum(
                "qsij,qsv->qvij",
                as_dictionary["hessian"],
                coefficients,
                optimize=True,
                out=out,
            )
        if laplacian:
            if hessian:
                results["laplacian"] = _np.einsum(
                    "qdii->qd", results["hessian"], optimize=True
                )
            else:
                results["laplacian"] = _np.einsum(
                    "qs,qsd->qd",
                    as_dictionary["laplacian"],
                    coefficients,
                    optimize=True,
                    out=out,
                )

        return results

    def basis_gradient_and_support(self, queries, nthreads=None):
        """Map gradient of basis functions into the physical domain

        Calls self.basis_function_derivatives internally, see class
        documentation for more details.

        Parameters
        ----------
        queries: (n, para_dim) array-like
        nthreads: int

        Returns
        --------
        gradient: (n, n_support, para_dim) np.ndarray
        support: (n, n_support) np.ndarray
        """
        as_dict = self.basis_function_derivatives(
            queries,
            gradient=True,
            hessian=False,
            laplacian=False,
            nthreads=nthreads,
        )
        return (as_dict["gradient"], as_dict["support"])

    def gradient(self, queries, nthreads=None, *, out=None):
        r"""Map gradient field into the physical domain

        Gradient is in form

        .. math:: J^k_i = \frac{\partial f^k}{\partial x_i}

        See class documentation for more details.

        Parameters
        ----------
        queries: (n, para_dim) array-like
          Points for evaluation
        nthreads: int
          Threads used for calculation
        out : ndarray, optional
          Writable contiguous float64 result buffer, returned when supplied.

        Returns
        --------
        gradient: (n, dim, para_dim) np.ndarray
        """
        return self._field_derivatives(
            queries, gradient=True, nthreads=nthreads, out=out
        )["gradient"]

    def divergence(self, queries, nthreads=None, *, out=None):
        """Map field divergence (where applicable) into the physical domain

        Returns scalar values for each query. See class documentation for more
        details.

        Parameters
        ----------
        queries: (n, para_dim) array-like
          Points for evaluation
        nthreads: int
          Threads used for calculation
        out : ndarray, optional
          Writable contiguous float64 result buffer, returned when supplied.

        Returns
        --------
        gradient: (n) np.ndarray
        """
        if self._field_reference.para_dim != self._field_reference.dim:
            raise ValueError(
                "Divergence can only be performed on vector fields with "
                "para_dim = dim"
            )
        return self._field_derivatives(
            queries, divergence=True, nthreads=nthreads, out=out
        )["divergence"]

    def basis_hessian_and_support(self, queries, nthreads=None):
        """Map hessian of basis functions into the physical domain

        Calls self.basis_function_derivatives internally, see class
        documentation for more details.

        Parameters
        ----------
        queries: (n, para_dim) array-like
        nthreads: int

        Returns
        --------
        hessians: (n, n_support, para_dim, para_dim) np.ndarray
        support: (n, n_support) np.ndarray
        """
        as_dict = self.basis_function_derivatives(
            queries,
            gradient=False,
            hessian=True,
            laplacian=False,
            nthreads=nthreads,
        )
        return (as_dict["hessian"], as_dict["support"])

    def hessian(self, queries, nthreads=None, *, out=None):
        r"""Map hessian field into the physical domain

        Hessian is in form

        .. math:: H^k_{ij} = \frac{\partial^2 f_k}{\partial x_i \partial x_j}

        Parameters
        ----------
        queries: (n, para_dim) array-like
          Points for evaluation
        nthreads: int
          Threads used for calculation
        out : ndarray, optional
          Writable contiguous float64 result buffer, returned when supplied.

        Returns
        --------
        hessian: (n, dim, para_dim, para_dim) np.ndarray
        """
        return self._field_derivatives(
            queries, hessian=True, nthreads=nthreads, out=out
        )["hessian"]

    def basis_laplacian_and_support(self, queries, nthreads=None):
        """Map laplacian of basis functions into the physical domain

        Calls self.basis_function_derivatives internally, see class
        documentation for more details.

        Parameters
        ----------
        queries: (n, para_dim) array-like
        nthreads: int

        Returns
        --------
        laplacian: (n, n_support) np.ndarray
        support: (n, n_support) np.ndarray
        """
        as_dict = self.basis_function_derivatives(
            queries,
            gradient=False,
            hessian=False,
            laplacian=True,
            nthreads=nthreads,
        )
        return (as_dict["laplacian"], as_dict["support"])

    def laplacian(self, queries, nthreads=None, *, out=None):
        """Map laplacian field into the physical domain

        Parameters
        ----------
        queries: (n, para_dim) array-like
          Points for evaluation
        nthreads: int
          Threads used for calculation
        out : ndarray, optional
          Writable contiguous float64 result buffer, returned when supplied.

        Returns
        --------
        laplacian: (n, dim) np.ndarray
        """
        return self._field_derivatives(
            queries, laplacian=True, nthreads=nthreads, out=out
        )["laplacian"]
