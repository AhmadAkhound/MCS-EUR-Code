"""
CODE-03
Numerical sanity check of the computational-basis measurement for
one-sided discord of maximally correlated states.

For randomly generated two- and three-dimensional maximally correlated
states, the code evaluates the average postmeasurement entropy for
general projective measurement bases on subsystem B and compares the
numerically optimized value with the exact computational-basis value
zero.

This numerical optimization is restricted to rank-one projective
measurements. It is not used to prove optimality over arbitrary POVMs;
the latter follows analytically from nonnegativity of von Neumann
entropy and the existence of a computational-basis measurement yielding
pure conditional states.
"""

import numpy as np
from scipy.optimize import minimize

rng = np.random.default_rng(31415)


def random_density_matrix(d, rng, diagonal=None):
    if diagonal is None:
        diagonal = rng.dirichlet(np.ones(d))
    diagonal = np.asarray(diagonal, dtype=float)
    diagonal = diagonal / diagonal.sum()

    C = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    norms = np.linalg.norm(C, axis=0, keepdims=True)
    C = C / norms
    R = C.conj().T @ C
    sqrt_p = np.sqrt(diagonal)
    X = np.diag(sqrt_p)
    M = X @ R @ X
    M = 0.5 * (M + M.conj().T)
    M = M / np.trace(M).real
    return M


def von_neumann_entropy(rho, tol=1e-12):
    evals = np.linalg.eigvalsh(rho)
    evals = evals[evals > tol]
    return float(-np.sum(evals * np.log(evals)))


def shannon_entropy(p, tol=1e-12):
    p = np.asarray(p, dtype=float)
    p = p[p > tol]
    return float(-np.sum(p * np.log(p)))


def embed_maximally_correlated(M):
    d = M.shape[0]
    dim = d * d
    rho = np.zeros((dim, dim), dtype=complex)
    for n in range(d):
        for m in range(d):
            rho[n * d + n, m * d + m] = M[n, m]
    return rho


def conditional_entropy_A_given_B_measurement(rho_AB, d, U_B):
    """
    S(A|{Pi_B}) for a projective measurement on B defined by the
    columns of unitary U_B (d x d). Measurement is performed on B,
    conditional entropy of A is computed.
    """
    dim = d * d
    total_S = 0.0
    for k in range(d):
        vk = U_B[:, k]  # B-space measurement vector
        # Build (1_A tensor |vk><vk|) rho_AB (1_A tensor |vk><vk|), trace over B
        block = np.zeros((d, d), dtype=complex)  # resulting A operator
        for a in range(d):
            for ap in range(d):
                s = 0.0 + 0.0j
                for b in range(d):
                    for bp in range(d):
                        s += (np.conj(vk[b]) * vk[bp]
                              * rho_AB[a * d + b, ap * d + bp])
                block[a, ap] = s
        p = np.trace(block).real
        if p > 1e-12:
            sigma = block / p
            total_S += p * von_neumann_entropy(sigma)
    return total_S


def z_basis_conditional_entropy_A_given_B(M):
    """Closed-form S(A|{Pi_B}) when Pi_B is the Z (computational) basis:
    perfect correlation collapses A to |n><n| with prob q_n -> S=0."""
    return 0.0  # computational-basis conditioning produces pure states


def optimize_measurement(rho_AB, d, n_restarts=8, seed=0):
    """
    Numerically minimize S(A|{Pi_B}) over unitary bases U_B, using
    random restarts + Nelder-Mead over a real parametrization of U(d)
    via the matrix exponential of a random Hermitian generator scaled
    by a real vector of parameters (simple, general-purpose approach).
    """
    rng_local = np.random.default_rng(seed)
    dim_params = d * d  # real parameters for a Hermitian generator (d^2 real dof)

    def unitary_from_params(theta):
        # Build a Hermitian matrix from theta (d^2 real numbers), exponentiate.
        H = np.zeros((d, d), dtype=complex)
        idx = 0
        for i in range(d):
            H[i, i] = theta[idx]
            idx += 1
        for i in range(d):
            for j in range(i + 1, d):
                re = theta[idx]; idx += 1
                im = theta[idx]; idx += 1
                H[i, j] = re + 1j * im
                H[j, i] = re - 1j * im
        # matrix exponential of i*H is unitary
        evals, evecs = np.linalg.eigh(H)
        U = evecs @ np.diag(np.exp(1j * evals)) @ evecs.conj().T
        return U

    def objective(theta):
        U = unitary_from_params(theta)
        return conditional_entropy_A_given_B_measurement(rho_AB, d, U)

    best_val = np.inf
    for _ in range(n_restarts):
        theta0 = rng_local.normal(size=dim_params)
        res = minimize(objective, theta0, method="Nelder-Mead",
                        options=dict(maxiter=2000, xatol=1e-7, fatol=1e-9))
        if res.fun < best_val:
            best_val = res.fun

    # Also explicitly test the Fourier (X) basis and the Z (identity) basis
    # as sanity-check candidates alongside the optimizer.
    I_d = np.eye(d, dtype=complex)
    z_val = conditional_entropy_A_given_B_measurement(rho_AB, d, I_d)

    return best_val, z_val


def run_tests():
    results = []
    dims = [2, 3]  # keep small: optimization over U(d) is expensive
    diagonal_types = ["uniform", "random"]

    for d in dims:
        for dtype in diagonal_types:
            for trial in range(4):
                diag = (np.ones(d) / d if dtype == "uniform"
                        else rng.dirichlet(np.ones(d)))
                M = random_density_matrix(d, rng, diagonal=diag)
                rho_AB = embed_maximally_correlated(M)

                best_numeric, z_analytic = optimize_measurement(
                    rho_AB, d, n_restarts=10, seed=1000 * d + trial)

                results.append(dict(
                    d=d, diag_type=dtype, trial=trial,
                    z_analytic=z_analytic,
                    best_numeric=best_numeric,
                    diff=abs(z_analytic - best_numeric),
                ))
    return results


if __name__ == "__main__":
    res = run_tests()
    print(f"Total test cases: {len(res)}")
    for r in res:
        tag = "Z-OPTIMAL" if r["diff"] < 1e-4 else "Z NOT OPTIMAL"
        print(f"d={r['d']}  diag={r['diag_type']:8s}  trial={r['trial']}  "
              f"S(A|Z)={r['z_analytic']:.6f}  min_numeric={r['best_numeric']:.6f}  "
              f"diff={r['diff']:.3e}  [{tag}]")
    max_diff = max(r["diff"] for r in res)
    print(f"\nmax diff (Z-basis vs numerically optimal measurement) = {max_diff:.3e}")