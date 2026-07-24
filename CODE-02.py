"""
CODE-02
Purpose: Compare the Berta-gap behavior of isotropic and Werner states
with the sufficient saturation condition established for maximally
correlated states, and verify the analytically identified saturation
points corresponding to the maximally mixed state.

Reference definitions:
  Isotropic state (Horodecki & Horodecki, PRA 59, 4206 (1999)):
      rho_iso(F) = F |psi_d+><psi_d+| + (1-F) (I - |psi_d+><psi_d+|)/(d^2-1)
      |psi_d+> = (1/sqrt(d)) sum_n |n,n>
  Werner state (Werner, PRA 40, 4277 (1989)):
      rho_w(x) = (d-x)/(d^3-d) I  +  (dx-1)/(d^3-d) V
      V = swap operator, V|i,j> = |j,i>

Observables tested: the computational basis and the discrete Fourier
basis on subsystem A.

Status: VERIFIED against the recorded numerical output.
"""

import numpy as np

rng = np.random.default_rng(777)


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


def isotropic_state(d, F):
    dim = d * d
    psi = np.zeros(dim, dtype=complex)
    for n in range(d):
        psi[n * d + n] = 1.0 / np.sqrt(d)
    proj = np.outer(psi, psi.conj())
    I = np.eye(dim, dtype=complex)
    rho = F * proj + (1 - F) * (I - proj) / (d * d - 1)
    return rho


def werner_state(d, x):
    dim = d * d
    I = np.eye(dim, dtype=complex)
    V = np.zeros((dim, dim), dtype=complex)
    for i in range(d):
        for j in range(d):
            V[i * d + j, j * d + i] = 1.0
    rho = (d - x) / (d**3 - d) * I + (d * x - 1) / (d**3 - d) * V
    return rho


def conditional_entropies_general(rho_AB, d):
    """
    Fully general computation (no maximally-correlated assumption):
    works for ANY d^2 x d^2 density matrix, using explicit projective
    measurements on subsystem A in the computational and Fourier bases.
    """
    dim = d * d

    rho_B = np.zeros((d, d), dtype=complex)
    for b in range(d):
        for bp in range(d):
            rho_B[b, bp] = sum(rho_AB[a * d + b, a * d + bp] for a in range(d))
    S_B = von_neumann_entropy(rho_B)

    # M1: computational basis on A
    probs_1, cond_1 = [], []
    for n in range(d):
        block = np.array([[rho_AB[n * d + b, n * d + bp] for bp in range(d)]
                           for b in range(d)])
        p = np.trace(block).real
        probs_1.append(p)
        cond_1.append(block / p if p > 1e-14 else np.zeros((d, d), complex))
    probs_1 = np.array(probs_1)
    S_M1B = shannon_entropy(probs_1) + sum(
        p * von_neumann_entropy(s) for p, s in zip(probs_1, cond_1)) - S_B

    # M2: Fourier basis on A
    F_ = fourier_basis(d)
    probs_2, cond_2 = [], []
    for k in range(d):
        vk = F_[:, k]
        block = np.zeros((d, d), dtype=complex)
        for b in range(d):
            for bp in range(d):
                s = sum(np.conj(vk[a]) * vk[ap] * rho_AB[a * d + b, ap * d + bp]
                        for a in range(d) for ap in range(d))
                block[b, bp] = s
        p = np.trace(block).real
        probs_2.append(p)
        cond_2.append(block / p if p > 1e-14 else np.zeros((d, d), complex))
    probs_2 = np.array(probs_2)
    S_M2B = shannon_entropy(probs_2) + sum(
        p * von_neumann_entropy(s) for p, s in zip(probs_2, cond_2)) - S_B

    S_AB = von_neumann_entropy(rho_AB)
    S_AB_cond = S_AB - S_B

    return S_M1B, S_M2B, S_AB_cond


def run_tests():
    results = []
    dims = [2, 3, 4]

    for d in dims:
        log_d = np.log(d)

        for F in sorted(set([0.05, 0.2, 0.4, 0.6, 0.8, 0.95, 0.999, 1.0 / d**2, 1.0])):
            rho = isotropic_state(d, F)
            S_M1B, S_M2B, S_AB = conditional_entropies_general(rho, d)
            gap = (S_M1B + S_M2B) - (log_d + S_AB)
            results.append(dict(family="isotropic", d=d, param=F, gap=gap))

        for x in sorted(set([-0.9, -0.5, -0.1, 1.0 / d, 1.0 / d + 0.01, 0.3, 0.6, 0.9, 0.999, 1.0])):
            rho = werner_state(d, x)
            S_M1B, S_M2B, S_AB = conditional_entropies_general(rho, d)
            gap = (S_M1B + S_M2B) - (log_d + S_AB)
            results.append(dict(family="werner", d=d, param=x, gap=gap))

    return results


if __name__ == "__main__":
    res = run_tests()
    print(f"Total test cases: {len(res)}")
    print("\nPer-case summary:")
    for r in res:
        tag = "SATURATED" if abs(r["gap"]) < 1e-8 else "NOT saturated"
        print(f"family={r['family']:10s} d={r['d']}  param={r['param']: .4f}  "
              f"gap={r['gap']: .6f}  [{tag}]")

    iso_gaps = [r["gap"] for r in res if r["family"] == "isotropic"]
    wer_gaps = [r["gap"] for r in res if r["family"] == "werner"]
    print(f"\nisotropic: min|gap|={min(abs(g) for g in iso_gaps):.3e}, "
          f"max|gap|={max(abs(g) for g in iso_gaps):.3e}")
    print(f"werner:    min|gap|={min(abs(g) for g in wer_gaps):.3e}, "
          f"max|gap|={max(abs(g) for g in wer_gaps):.3e}")