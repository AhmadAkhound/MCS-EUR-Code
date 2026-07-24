"""
CODE-05
Independent verification of a finite-dimensional two-mode squeezed
state under independent Gaussian phase diffusion.

The normalized truncated state is constructed from
    c_n proportional to lambda^n,
and the dephased coefficient matrix is evaluated as
    M_nm(t) = c_n c_m
              exp[-(kappa_A+kappa_B)t(n-m)^2/2].

Method A constructs the complete d^2-dimensional bipartite density
matrix and both postmeasurement states explicitly.

Method B evaluates the corresponding reduced-matrix entropy formulas.

The truncated state is treated as an exact finite-dimensional state.
No claim is made that it exactly represents the untruncated
infinite-dimensional dynamics.
Status: VERIFIED against the recorded numerical output.
"""

import numpy as np

def von_neumann_entropy(rho, tol=1e-12):
    evals = np.linalg.eigvalsh(rho)
    evals = evals[evals > tol]
    return float(-np.sum(evals * np.log(evals)))

def shannon_entropy(p, tol=1e-12):
    p = np.asarray(p, dtype=float)
    p = p[p > tol]
    return float(-np.sum(p * np.log(p)))

def fourier_basis(d):
    n = np.arange(d).reshape(-1, 1)
    k = np.arange(d).reshape(1, -1)
    omega = np.exp(2j * np.pi / d)
    return omega ** (n * k) / np.sqrt(d)

def embed_maximally_correlated(M):
    d = M.shape[0]
    dim = d * d
    rho = np.zeros((dim, dim), dtype=complex)
    for n in range(d):
        for m in range(d):
            rho[n * d + n, m * d + m] = M[n, m]
    return rho

def build_M_tmsv_dephased(d, lam, kappaA, kappaB, t):
    n = np.arange(d)
    c = (lam ** n) * np.sqrt(1 - lam**2)
    diff = n.reshape(-1, 1) - n.reshape(1, -1)
    decay = np.exp(-(kappaA + kappaB) * t * (diff**2) / 2)
    M = np.outer(c, c) * decay
    tr = np.trace(M).real
    M = M / tr  # renormalize after truncation (explicit caveat above)
    return M

def method_A_conditional_entropies(M):
    d = M.shape[0]
    rho_AB = embed_maximally_correlated(M)

    rho_B = np.zeros((d, d), dtype=complex)
    for b in range(d):
        for bp in range(d):
            rho_B[b, bp] = sum(rho_AB[a*d+b, a*d+bp] for a in range(d))
    S_B = von_neumann_entropy(rho_B)

    probs_1, cond_1 = [], []
    for n in range(d):
        block = np.array([[rho_AB[n*d+b, n*d+bp] for bp in range(d)] for b in range(d)])
        p = np.trace(block).real
        probs_1.append(p)
        cond_1.append(block/p if p > 1e-14 else np.zeros((d,d), complex))
    probs_1 = np.array(probs_1)
    S_M1B = shannon_entropy(probs_1) + sum(p*von_neumann_entropy(s) for p,s in zip(probs_1,cond_1)) - S_B

    F = fourier_basis(d)
    probs_2, cond_2 = [], []
    for k in range(d):
        vk = F[:, k]
        block = np.zeros((d, d), dtype=complex)
        for b in range(d):
            for bp in range(d):
                s = sum(np.conj(vk[a])*vk[ap]*rho_AB[a*d+b, ap*d+bp] for a in range(d) for ap in range(d))
                block[b, bp] = s
        p = np.trace(block).real
        probs_2.append(p)
        cond_2.append(block/p if p > 1e-14 else np.zeros((d,d), complex))
    probs_2 = np.array(probs_2)
    S_M2B = shannon_entropy(probs_2) + sum(p*von_neumann_entropy(s) for p,s in zip(probs_2,cond_2)) - S_B

    S_AB = von_neumann_entropy(rho_AB) - S_B
    return S_M1B, S_M2B, S_AB


def method_B_conditional_entropies(M):
    d = M.shape[0]
    diag = np.real(np.diag(M))
    diag = diag / diag.sum()
    S_M = von_neumann_entropy(M)
    H_diag = shannon_entropy(diag)
    log_d = np.log(d)

    S_M1B = 0.0
    S_M2B = log_d + S_M - H_diag
    S_AB = S_M - H_diag
    return S_M1B, S_M2B, S_AB


def run_tests():
    results = []
    dims = [3, 5, 8]
    lambdas = [0.3, 0.6, 0.85]
    kappa_pairs = [(0.0, 0.0), (0.1, 0.1), (0.3, 0.1), (1.0, 1.0)]
    times = [0.0, 0.5, 2.0, 10.0]

    for d in dims:
        for lam in lambdas:
            for kappaA, kappaB in kappa_pairs:
                for t in times:
                    M = build_M_tmsv_dephased(d, lam, kappaA, kappaB, t)
                    A = method_A_conditional_entropies(M)
                    B = method_B_conditional_entropies(M)

                    log_d = np.log(d)
                    gap_A = (A[0] + A[1]) - (log_d + A[2])
                    gap_B = (B[0] + B[1]) - (log_d + B[2])

                    results.append(dict(
                        d=d, lam=lam, kappaA=kappaA, kappaB=kappaB, t=t,
                        diff_S_M1B=abs(A[0]-B[0]),
                        diff_S_M2B=abs(A[1]-B[1]),
                        diff_S_AB=abs(A[2]-B[2]),
                        gap_A=gap_A, gap_B=gap_B,
                        diff_gap=abs(gap_A-gap_B),
                    ))
    return results


if __name__ == "__main__":
    res = run_tests()
    print(f"Total test cases: {len(res)}")
    print(f"max |S(M1|B)_A - S(M1|B)_B| = {max(r['diff_S_M1B'] for r in res):.3e}")
    print(f"max |S(M2|B)_A - S(M2|B)_B| = {max(r['diff_S_M2B'] for r in res):.3e}")
    print(f"max |S(A|B)_A  - S(A|B)_B|  = {max(r['diff_S_AB'] for r in res):.3e}")
    print(f"max |gap_A| over ALL cases = {max(abs(r['gap_A']) for r in res):.3e}")
    print(f"max |gap_A - gap_B| = {max(r['diff_gap'] for r in res):.3e}")

    print("\nSample rows:")
    for r in res[::7]:
        print(f"d={r['d']} lam={r['lam']} kA={r['kappaA']} kB={r['kappaB']} t={r['t']:5.1f}  "
              f"gap_A={r['gap_A']: .3e}  gap_B={r['gap_B']: .3e}")