"""
Kernel Methods Utils

Functions in this module:

linear_kernel(X, Y)
quadratic_kernel(X, Y)
rbf_kernel(X, Y, gamma=1.0)
histogram_intersection_kernel(X, Y)
chi_2_kernel(X, Y)

svm_solver(K, y, lam=1.0)
train_multiclass_svm(c, K, y, lam=1.0)
"""

import cvxopt
import numpy as np


### ----- KERNELS -----


def linear_kernel(X, Y):
    """
    Compute the matrix [K(x_i,y_j)]_{i,j} where K is the linear kernel defined by K(x,y) = <x,y>.

    Parameters
    ----------
    X : np.ndarray, shape (n, d)
    Y : np.ndarray, shape (m, d)

    Returns
    -------
    np.ndarray, shape (n, m)
        Kernel matrix where entry (i, j) equals K(X[i], Y[j]).
    """

    return X @ Y.T


def quadratic_kernel(X, Y):
    """
    Compute the matrix [K(x_i,y_j)]_{i,j} where K is the quadratic kernel defined by K(x,y) = <x,y>^2.

    Parameters
    ----------
    X : np.ndarray, shape (n, d)
    Y : np.ndarray, shape (m, d)

    Returns
    -------
    np.ndarray, shape (n, m)
        Kernel matrix where entry (i, j) equals K(X[i], Y[j]).
    """

    return (X @ Y.T)**2


def rbf_kernel(X, Y, gamma=1.0):
    """
    Compute the matrix [K(x_i,y_j)]_{i,j} where K is the gaussian kernel defined by
    K(x,y) = exp(-gamma ||x-y||^2).

    Parameters
    ----------
    X : np.ndarray, shape (n, d)
    Y : np.ndarray, shape (m, d)
    gamma: float

    Returns
    -------
    np.ndarray, shape (n, m)
        Kernel matrix where entry (i, j) equals K(X[i], Y[j]).
    """

    distance_matrix = np.sum(X**2, axis=1)[:,None] + np.sum(Y**2, axis=1)[None,:] - 2 * X @ Y.T
    return np.exp(-gamma * distance_matrix)


def histogram_intersection_kernel(X, Y):
    """
    Compute the matrix [K(x_i,y_j)]_{i,j} where K is the histogram intersection kernel defined by
    K(x,y) = Sum_{1 <= k <= d} min(x_k, y_k).

    Parameters
    ----------
    X : np.ndarray, shape (n, d)
    Y : np.ndarray, shape (m, d)

    Returns
    -------
    np.ndarray, shape (n, m)
        Kernel matrix where entry (i, j) equals K(X[i], Y[j]).
    """
    n, d = X.shape
    m = Y.shape[0]
    D = np.zeros((n, m), dtype=X.dtype)

    # We use a for loop to avoid O(nmd) space complexity
    for k in range(d):
        D += np.minimum(X[:, k, None], Y[None, :, k])

    return D


def chi_2_kernel(X, Y, gamma=1.0):
    """
    Compute the matrix [K(x_i,y_j)]_{i,j} where K is the chi squared kernel defined by
    K(x,y) = exp(-gamma Sum_{1 <= k <= d} [(x_k - y_k)^2 / (x_k + y_k)]).

    Parameters
    ----------
    X : np.ndarray, shape (n, d)
    Y : np.ndarray, shape (m, d)
    gamma: float

    Returns
    -------
    np.ndarray, shape (n, m)
        Kernel matrix where entry (i, j) equals K(X[i], Y[j]).
    """
    n, d = X.shape
    m = Y.shape[0]
    D = np.zeros((n,m), dtype=X.dtype)

    # We use a for loop to avoid O(nmd) space complexity
    chunk_size = 8
    for k in range(d//chunk_size):
        x = X[:, None, k*chunk_size:(k+1)*chunk_size]
        y = Y[None, :, k*chunk_size:(k+1)*chunk_size]
        D += np.sum(1/2 * (x - y)**2 / (x + y + 1e-6), axis=-1)
    
    return np.exp(-gamma * D)



### ----- SVM SOLVER -----

def svm_solver(K, y, lam=1.0):
    """
    Train a kernel SVM for binary classification using dual formulation and CVXOPT.

    Parameters
    ----------
    K : np.ndarray, shape (n, n)
        Gram matrix of the training dataset.
    y : np.ndarray, shape (n)
        Labels of training dataset, must take values in {-1, 1}.
    lam : float
        Regularization parameter.
    
    Returns
    -------
    np.ndarray, shape (n)
        Vector alpha, such that the decision function is f(x) = Sum_i { alpha_i * K(x_i,x) }
    np.ndarray, shape (n)
        Binary vector, indicating whether training point x_i is a support vector
    """
    n = K.shape[0]
    C = 1 / (2 * lam * n)

    # We now express the dual formulation in standard QP form:
    # min_x { 1/2 x^T P x + q^T y } subject to { G x <= h }
    P = cvxopt.matrix(2*K.astype(np.float64) + 1e-8 * np.eye(n))
    q = cvxopt.matrix(-2*y.astype(np.float64))
    G = cvxopt.matrix(np.concatenate([-np.diag(y), np.diag(y)], axis=0).astype(np.float64))
    h = cvxopt.matrix(np.concatenate([np.zeros(n), C * np.ones(n)], axis=0).astype(np.float64))

    # Solve QP
    cvxopt.solvers.options['show_progress'] = False
    solution = cvxopt.solvers.qp(P, q, G, h)
    alpha = np.array(solution['x']).flatten()

    # Determine support vectors
    supp_vectors = (np.abs(alpha) > 1e-8).astype(int)

    return alpha, supp_vectors


def train_multiclass_svm(K, y, lam=1.0):
    """
    Train a multiclass kernel SVM using One-vs-All.

    Parameters
    ----------
    K : np.ndarray, shape (n, n)
        Gram matrix of the training dataset.
    y : np.ndarray, shape (n)
        Labels of training dataset, must take values in {0, ..., c-1}, where c is the number of classes
    lam : float
        Regularization parameter.
    
    Returns
    -------
    np.ndarray, shape (c, n)
        Array containing the alpha vector of each binary classifier.
    """

    n = K.shape[0]
    c = int(np.max(y) + 1)
    alphas = np.zeros((c, n), dtype=float)

    for k in range(c):
        binary_y = (y == k).astype(int)
        binary_y = 2 * binary_y - 1
        alpha, _ = svm_solver(K, binary_y, lam=lam)
        alphas[k] = alpha
    
    return alphas