"""
CODE-04
Purpose: Verify that the invariant-subspace argument holds and that
Delta = 0 unconditionally for GENERAL (not just maximally entangled)
initial states supported on span{|00>,|11>}, under both squeezing
Hamiltonians from Panahyazdan & Akhound (Int J Theor Phys 63, 155
(2024)), Eqs. (11a)-(11b).

Reference Hamiltonians:
Explicit two-qubit matrices of the one-axis-twisting and
two-axis-countertwisting models in the ordered basis
{|00>,|01>,|10>,|11>}.

"""

import numpy as np
from scipy.linalg import expm

rng = np.random.default_rng(2024)


def von_neumann_entropy(rho, tol=1e-12):
    evals = np.linalg.eigvalsh(rho)
    evals = evals[evals > tol]
    return float(-np.sum(evals * np.log(evals)))


def shannon_entropy(p, tol=1e-12):
    p = np.asarray(p, dtype=float)
    p = p[p > tol]
    return float(-np.sum(p * np.log(p)))


def H1_matrix(chi, Omega):
    # Eq. (11a), basis order {|00>,|01>,|10>,|11>}
    return np.array([
        [chi/2 + Omega, 0, 0, chi/2],
        [0, chi/2, chi/2, 0],
        [0, chi/2, chi/2, 0],
        [chi/2, 0, 0, chi/2 - Omega]
    ], dtype=complex)


def H2_matrix(chi, Omega):
    # Eq. (11b)
    return np.array([
        [Omega, 0, 0, 1j*chi],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [-1j*chi, 0, 0, -Omega]
    ], dtype=complex)


def conditional_entropies_2x2(rho_AB):
    """S(Sx|B), S(Sz|B), S(A|B) for a general two-qubit state, using
    exact eigenbases of Pauli Sx and Sz (c=1/2, -log2(c)=1, in ln: ln2)."""
    # Sz eigenbasis = computational basis {|0>,|1>}
    # Sx eigenbasis = {|+>,|->} = (|0>+-|1>)/sqrt2

    def reduced_B(rho):
        rb = np.zeros((2, 2), dtype=complex)
        for b in range(2):
            for bp in range(2):
                rb[b, bp] = rho[0*2+b, 0*2+bp] + rho[1*2+b, 1*2+bp]
        return rb

    rho_B = reduced_B(rho_AB)
    S_B = von_neumann_entropy(rho_B)

    # S(Sz|B): measure computational basis on A
    probs, conds = [], []
    for n in range(2):
        block = rho_AB[n*2:(n+1)*2, n*2:(n+1)*2]
        p = np.trace(block).real
        probs.append(p)
        conds.append(block/p if p > 1e-14 else np.zeros((2,2), complex))
    S_SzB = shannon_entropy(probs) + sum(p*von_neumann_entropy(s) for p,s in zip(probs,conds)) - S_B

    # S(Sx|B): measure {|+>,|->} basis on A
    plus = np.array([1,1])/np.sqrt(2)
    minus = np.array([1,-1])/np.sqrt(2)
    probs2, conds2 = [], []
    for vk in [plus, minus]:
        block = np.zeros((2,2), dtype=complex)
        for b in range(2):
            for bp in range(2):
                s = 0j
                for a in range(2):
                    for ap in range(2):
                        s += np.conj(vk[a])*vk[ap]*rho_AB[a*2+b, ap*2+bp]
                block[b,bp] = s
        p = np.trace(block).real
        probs2.append(p)
        conds2.append(block/p if p > 1e-14 else np.zeros((2,2), complex))
    S_SxB = shannon_entropy(probs2) + sum(p*von_neumann_entropy(s) for p,s in zip(probs2,conds2)) - S_B

    S_AB = von_neumann_entropy(rho_AB) - S_B
    return S_SxB, S_SzB, S_AB


def run_tests():
    results = []
    log2_of_c_inv = np.log(2)  # -log_e(1/2) = ln2, matching natural-log convention

    # General (not necessarily maximally entangled) initial states in
    # span{|00>,|11>}: |psi> = d0|00> + d3|11>, d0,d3 arbitrary complex,
    # normalized. This INCLUDES but is not limited to Bell states.
    test_states = []
    for _ in range(6):
        d0 = rng.normal() + 1j*rng.normal()
        d3 = rng.normal() + 1j*rng.normal()
        norm = np.sqrt(abs(d0)**2 + abs(d3)**2)
        d0, d3 = d0/norm, d3/norm
        test_states.append((d0, d3))
    # also include exactly balanced (Bell-like) case for cross-check
    test_states.append((1/np.sqrt(2), 1/np.sqrt(2)))
    test_states.append((1/np.sqrt(2), -1/np.sqrt(2)))

    chis = [0.3, 0.7, 1.5]
    Omegas = [0.0, 1.0, 5.0]
    times = [0.1, 0.5, 1.3, 2.7]

    for (d0, d3) in test_states:
        psi0 = np.zeros(4, dtype=complex)
        psi0[0] = d0   # |00>
        psi0[3] = d3   # |11>

        for chi in chis:
            for Omega in Omegas:
                for Hfun, label in [(H1_matrix, "H1"), (H2_matrix, "H2")]:
                    H = Hfun(chi, Omega)
                    for t in times:
                        U = expm(-1j*H*t)
                        psi_t = U @ psi0
                        rho_t = np.outer(psi_t, psi_t.conj())

                        S_SxB, S_SzB, S_AB = conditional_entropies_2x2(rho_t)
                        Ul = S_SxB + S_SzB
                        Ur = S_AB + log2_of_c_inv
                        Delta = Ul - Ur

                        results.append(dict(
                            d0=d0, d3=d3, chi=chi, Omega=Omega,
                            H=label, t=t, Delta=Delta
                        ))
    return results


if __name__ == "__main__":
    res = run_tests()
    max_abs_delta = max(abs(r["Delta"]) for r in res)
    print(f"Total test cases: {len(res)}")
    print(f"max |Delta| over ALL cases (general, non-maximally-entangled included) = {max_abs_delta:.3e}")

    # Separate balanced (Bell-like) vs unbalanced
    balanced = [r for r in res if abs(abs(r["d0"]) - abs(r["d3"]) ) < 1e-9]
    unbalanced = [r for r in res if abs(abs(r["d0"]) - abs(r["d3"])) >= 1e-9]
    print(f"\nBalanced (Bell-like) cases: {len(balanced)}, max|Delta| = "
          f"{max(abs(r['Delta']) for r in balanced):.3e}")
    print(f"Unbalanced cases: {len(unbalanced)}, max|Delta| = "
          f"{max(abs(r['Delta']) for r in unbalanced):.3e}")

    print("\nSample of unbalanced-case results:")
    for r in unbalanced[:10]:
        print(f"|d0|={abs(r['d0']):.3f} |d3|={abs(r['d3']):.3f} H={r['H']} "
              f"chi={r['chi']} Omega={r['Omega']} t={r['t']}  Delta={r['Delta']: .3e}")