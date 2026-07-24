"""
CODE-01
Independent numerical verification of exact saturation of the
quantum-memory-assisted entropic uncertainty relation for general
maximally correlated states.

The code compares:

Method A:
    Full d^2-dimensional density-matrix construction, explicit
    projective measurements, partial traces, and direct eigenvalue-based
    entropy calculations.

Method B:
    Independent reduced-matrix formulas
        S(M1|B) = 0,
        S(M2|B) = ln(d) + S(M) - H(diag(M)),
        S(A|B) = S(M) - H(diag(M)).

Random positive semidefinite matrices with uniform, nonuniform, and
strongly skewed diagonals are tested. Natural logarithms are used.
Status: VERIFIED against the recorded numerical output.
"""

import numpy as np

rng = np.random.default_rng(2026)


def random_density_matrix(d, rng, diagonal=None):
    if diagonal is None:
        diagonal = rng.dirichlet(np.ones(d))
    diagonal = np.asarray(diagonal, dtype=float)
    diagonal = diagonal / diagonal.sum()

    C = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    norms = np.linalg.norm(C, axis=0, keepdims=True)
    C = C / norms
    R = C.conj().T @ C  # Hermitian PSD, unit diagonal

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


def fourier_basis(d):
    n = np.arange(d).reshape(-1, 1)
    k = np.arange(d).reshape(1, -1)
    omega = np.exp(2j * np.pi / d)
    return omega ** (n * k) / np.sqrt(d)


def method_A_conditional_entropies(M):
    d = M.shape[0]
    rho_AB = embed_maximally_correlated(M)

    rho_B = np.zeros((d, d), dtype=complex)
    for b in range(d):
        for bp in range(d):
            s = sum(rho_AB[a * d + b, a * d + bp] for a in range(d))
            rho_B[b, bp] = s
    S_B = von_neumann_entropy(rho_B)

    probs_1, cond_states_1 = [], []
    for n in range(d):
        block = np.array([[rho_AB[n * d + b, n * d + bp] for bp in range(d)]
                           for b in range(d)])
        p = np.trace(block).real
        probs_1.append(p)
        cond_states_1.append(block / p if p > 1e-14 else np.zeros((d, d), complex))
    probs_1 = np.array(probs_1)
    S_M1B = shannon_entropy(probs_1) + sum(
        p * von_neumann_entropy(s) for p, s in zip(probs_1, cond_states_1)) - S_B

    F = fourier_basis(d)
    probs_2, cond_states_2 = [], []
    for k in range(d):
        vk = F[:, k]
        block = np.zeros((d, d), dtype=complex)
        for b in range(d):
            for bp in range(d):
                s = sum(np.conj(vk[a]) * vk[ap] * rho_AB[a * d + b, ap * d + bp]
                        for a in range(d) for ap in range(d))
                block[b, bp] = s
        p = np.trace(block).real
        probs_2.append(p)
        cond_states_2.append(block / p if p > 1e-14 else np.zeros((d, d), complex))
    probs_2 = np.array(probs_2)
    S_M2B = shannon_entropy(probs_2) + sum(
        p * von_neumann_entropy(s) for p, s in zip(probs_2, cond_states_2)) - S_B

    S_AB = von_neumann_entropy(rho_AB)
    S_AB_cond = S_AB - S_B

    return S_M1B, S_M2B, S_AB_cond, S_B


def method_B_conditional_entropies_CORRECTED(M):
    d = M.shape[0]
    diag = np.real(np.diag(M))
    diag = diag / diag.sum()

    S_M = von_neumann_entropy(M)
    H_diag = shannon_entropy(diag)
    log_d = np.log(d)

    S_M1B = 0.0
    S_M2B = log_d + S_M - H_diag       # CORRECTED formula (R2')
    S_AB_cond = S_M - H_diag           # (R3), unchanged

    return S_M1B, S_M2B, S_AB_cond, H_diag


def run_tests():
    results = []
    dims = [2, 3, 4, 5, 6, 7]
    diagonal_types = ["uniform", "random", "extreme_skew"]

    for d in dims:
        for dtype in diagonal_types:
            for trial in range(5):
                if dtype == "uniform":
                    diag = np.ones(d) / d
                elif dtype == "random":
                    diag = rng.dirichlet(np.ones(d))
                else:  # extreme_skew: near-pure diagonal
                    diag = rng.dirichlet(0.1 * np.ones(d))

                M = random_density_matrix(d, rng, diagonal=diag)

                A = method_A_conditional_entropies(M)
                B = method_B_conditional_entropies_CORRECTED(M)

                log_d = np.log(d)
                gap_A = (A[0] + A[1]) - (log_d + A[2])
                gap_B = (B[0] + B[1]) - (log_d + B[2])

                results.append(dict(
                    d=d, diag_type=dtype, trial=trial,
                    diff_S_M1B=abs(A[0] - B[0]),
                    diff_S_M2B=abs(A[1] - B[1]),
                    diff_S_AB=abs(A[2] - B[2]),
                    gap_A=gap_A, gap_B=gap_B,
                    diff_gap=abs(gap_A - gap_B),
                ))
    return results


if __name__ == "__main__":
    res = run_tests()
    print(f"Total test cases: {len(res)}")
    print(f"max |S(M1|B)_A - S(M1|B)_B| = {max(r['diff_S_M1B'] for r in res):.3e}")
    print(f"max |S(M2|B)_A - S(M2|B)_B| = {max(r['diff_S_M2B'] for r in res):.3e}")
    print(f"max |S(A|B)_A  - S(A|B)_B|  = {max(r['diff_S_AB'] for r in res):.3e}")
    print(f"max |gap_A| over ALL cases (incl. non-uniform diag) = "
          f"{max(abs(r['gap_A']) for r in res):.3e}")
    print(f"max |gap_A - gap_B| = {max(r['diff_gap'] for r in res):.3e}")

    print("\nPer-case summary:")
    for r in res:
        print(f"d={r['d']:2d}  diag={r['diag_type']:13s}  trial={r['trial']}  "
              f"gap_A={r['gap_A']: .3e}  gap_B={r['gap_B']: .3e}")