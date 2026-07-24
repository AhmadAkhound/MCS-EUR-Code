"""
CODE-06
Independent verification of an exact two-setting entropic-steering
witness for maximally correlated bipartite states.

For
    rho_AB = sum_nm M_nm |n,n><m,m|,
with M positive semidefinite and Tr(M)=1, the code evaluates:

1. Computational-basis measurements on both subsystems:
       H(B_Z|A_Z) = 0.

2. Fourier-basis measurements on subsystem A and conjugate-Fourier
   measurements on subsystem B:
       p(a,b) = (1/d^2) sum_nm M_nm omega^[(b-a)(n-m)].

3. The cyclic difference distribution:
       P_s = (1/d) sum_nm M_nm omega^[s(n-m)],
       p(a,b) = P_[(b-a) mod d]/d.

4. The resulting classical conditional entropy and steering witness:
       H(B_X|A_X) = H({P_s}),
       V_st = ln(d) - H({P_s}).

A positive value V_st certifies violation of the corresponding
two-setting local-hidden-state entropic bound. Failure to obtain a
positive value does not prove that the state is unsteerable.

Method A constructs the full d^2-dimensional state and evaluates all
joint probabilities directly.

Method B independently evaluates the cyclic distribution P_s from the
d-dimensional coefficient matrix M.

The test suite includes exact boundary states, uniform and nonuniform
dephasing families, coherence-interpolation families, and random
positive semidefinite matrices. Natural logarithms are used throughout.

Status: VERIFIED against the recorded numerical output.
"""

import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Global numerical settings
# ---------------------------------------------------------------------------

RNG_SEED = 20260722
TOL = 1.0e-12
PROB_TOL = 5.0e-11
IDENTITY_TOL = 5.0e-10
OUTPUT_DIR = Path("CODE-06-results")

rng = np.random.default_rng(RNG_SEED)


# ---------------------------------------------------------------------------
# Basic numerical utilities
# ---------------------------------------------------------------------------

def shannon_entropy(probabilities, tol=TOL):
    """Shannon entropy with natural logarithms."""
    p = np.asarray(probabilities, dtype=float)
    p = np.where(np.abs(p) < tol, 0.0, p)

    if np.min(p) < -100 * tol:
        raise ValueError(f"Negative probability encountered: min={np.min(p):.3e}")

    p = np.clip(p, 0.0, None)
    total = float(np.sum(p))
    if total <= tol:
        raise ValueError("Probability distribution has zero total weight.")
    p = p / total
    positive = p[p > tol]
    return float(-np.sum(positive * np.log(positive)))


def von_neumann_entropy(rho, tol=TOL):
    """Von Neumann entropy with natural logarithms."""
    rho_h = (rho + rho.conj().T) / 2
    evals = np.linalg.eigvalsh(rho_h)
    if np.min(evals) < -100 * tol:
        raise ValueError(f"Matrix is not positive semidefinite: min eig={np.min(evals):.3e}")
    evals = np.clip(evals, 0.0, None)
    total = float(np.sum(evals))
    if total <= tol:
        raise ValueError("Density matrix has zero trace.")
    evals = evals / total
    positive = evals[evals > tol]
    return float(-np.sum(positive * np.log(positive)))


def normalize_density_matrix(M):
    """Hermitize and normalize a positive semidefinite matrix."""
    M = np.asarray(M, dtype=complex)
    M = (M + M.conj().T) / 2
    tr = np.trace(M).real
    if tr <= TOL:
        raise ValueError("Cannot normalize a matrix with nonpositive trace.")
    M = M / tr

    evals = np.linalg.eigvalsh(M)
    if np.min(evals) < -100 * TOL:
        raise ValueError(f"Input M is not positive semidefinite: min eig={np.min(evals):.3e}")
    return M


def fourier_basis(d):
    """
    Columns are |tilde a> = d^(-1/2) sum_n omega^(a n) |n>.
    """
    n = np.arange(d).reshape(-1, 1)
    a = np.arange(d).reshape(1, -1)
    omega = np.exp(2j * np.pi / d)
    return omega ** (n * a) / np.sqrt(d)


def conjugate_fourier_basis(d):
    """
    Columns are |tilde b^*> = d^(-1/2) sum_n omega^(-b n) |n>.
    """
    return np.conj(fourier_basis(d))


def embed_maximally_correlated(M):
    """Embed M into rho_AB = sum_nm M_nm |n,n><m,m|."""
    M = normalize_density_matrix(M)
    d = M.shape[0]
    rho = np.zeros((d * d, d * d), dtype=complex)
    for n in range(d):
        for m in range(d):
            rho[n * d + n, m * d + m] = M[n, m]
    return rho


def validate_density_matrix(M, label="M"):
    """Return basic physicality diagnostics."""
    M = np.asarray(M, dtype=complex)
    hermiticity = float(np.max(np.abs(M - M.conj().T)))
    trace_error = float(abs(np.trace(M) - 1.0))
    min_eig = float(np.min(np.linalg.eigvalsh((M + M.conj().T) / 2)))
    return {
        f"{label}_hermiticity": hermiticity,
        f"{label}_trace_error": trace_error,
        f"{label}_min_eig": min_eig,
    }


# ---------------------------------------------------------------------------
# Explicit measurement method (Method A)
# ---------------------------------------------------------------------------

def joint_probabilities_explicit(rho_AB, basis_A, basis_B):
    """
    Compute p(a,b) = <a,b|rho_AB|a,b> directly in d^2 dimensions.
    """
    d = basis_A.shape[0]
    probs = np.zeros((d, d), dtype=float)

    for a in range(d):
        va = basis_A[:, a]
        for b in range(d):
            vb = basis_B[:, b]
            vab = np.kron(va, vb)
            value = np.vdot(vab, rho_AB @ vab)
            if abs(value.imag) > 100 * TOL:
                raise ValueError(f"Joint probability has non-negligible imaginary part: {value}")
            probs[a, b] = value.real

    probs[np.abs(probs) < TOL] = 0.0
    if np.min(probs) < -100 * TOL:
        raise ValueError(f"Explicit joint probabilities contain negative values: {np.min(probs):.3e}")
    probs = np.clip(probs, 0.0, None)
    probs /= np.sum(probs)
    return probs


def conditional_entropy_from_joint(joint, condition_on_axis=0):
    """
    H(second variable | first variable) when condition_on_axis=0.
    For a joint array joint[a,b], this returns H(B|A).
    """
    joint = np.asarray(joint, dtype=float)
    joint = np.clip(joint, 0.0, None)
    joint /= np.sum(joint)

    H_joint = shannon_entropy(joint.ravel())
    if condition_on_axis == 0:
        marginal = np.sum(joint, axis=1)
    elif condition_on_axis == 1:
        marginal = np.sum(joint, axis=0)
    else:
        raise ValueError("condition_on_axis must be 0 or 1.")
    return H_joint - shannon_entropy(marginal)


def method_A_explicit(M):
    """
    Full d^2-dimensional verification of Z/Z and Fourier/conjugate-Fourier
    measurement statistics.
    """
    M = normalize_density_matrix(M)
    d = M.shape[0]
    rho_AB = embed_maximally_correlated(M)

    Z = np.eye(d, dtype=complex)
    F = fourier_basis(d)
    Fc = conjugate_fourier_basis(d)

    p_ZZ = joint_probabilities_explicit(rho_AB, Z, Z)
    p_FFc = joint_probabilities_explicit(rho_AB, F, Fc)

    H_BZ_given_AZ = conditional_entropy_from_joint(p_ZZ, condition_on_axis=0)
    H_BX_given_AX = conditional_entropy_from_joint(p_FFc, condition_on_axis=0)

    return {
        "p_ZZ": p_ZZ,
        "p_FFc": p_FFc,
        "H_BZ_given_AZ": H_BZ_given_AZ,
        "H_BX_given_AX": H_BX_given_AX,
    }


# ---------------------------------------------------------------------------
# Compact formula method (Method B)
# ---------------------------------------------------------------------------

def difference_distribution_compact(M):
    """
    P_s = (1/d) sum_nm M_nm omega^(s(n-m)).
    """
    M = normalize_density_matrix(M)
    d = M.shape[0]
    omega = np.exp(2j * np.pi / d)
    n = np.arange(d)
    diff = n.reshape(-1, 1) - n.reshape(1, -1)

    P = np.zeros(d, dtype=float)
    max_imag = 0.0

    for s in range(d):
        value = np.sum(M * (omega ** (s * diff))) / d
        max_imag = max(max_imag, abs(value.imag))
        P[s] = value.real

    P[np.abs(P) < TOL] = 0.0
    if np.min(P) < -100 * TOL:
        raise ValueError(f"Compact P_s contains negative values: min={np.min(P):.3e}")

    P = np.clip(P, 0.0, None)
    normalization_error = abs(np.sum(P) - 1.0)
    P /= np.sum(P)

    return P, float(max_imag), float(normalization_error)


def joint_from_difference_distribution(P):
    """
    p(a,b) = P_(b-a mod d)/d.
    """
    P = np.asarray(P, dtype=float)
    d = len(P)
    joint = np.zeros((d, d), dtype=float)
    for a in range(d):
        for b in range(d):
            joint[a, b] = P[(b - a) % d] / d
    return joint


def method_B_compact(M):
    M = normalize_density_matrix(M)
    d = M.shape[0]
    P, max_imag, normalization_error = difference_distribution_compact(M)
    p_FFc = joint_from_difference_distribution(P)
    H_P = shannon_entropy(P)
    V_st = np.log(d) - H_P

    return {
        "P": P,
        "p_FFc": p_FFc,
        "H_P": H_P,
        "V_st": V_st,
        "max_imag_P": max_imag,
        "P_normalization_error_before_rescale": normalization_error,
    }


# ---------------------------------------------------------------------------
# State families
# ---------------------------------------------------------------------------

def random_density_matrix(d):
    """Hilbert-Schmidt random density matrix."""
    G = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    M = G @ G.conj().T
    return normalize_density_matrix(M)


def random_probability_vector(d):
    q = rng.random(d)
    return q / np.sum(q)


def diagonal_state(q):
    q = np.asarray(q, dtype=float)
    q = q / np.sum(q)
    return np.diag(q).astype(complex)


def pure_maximally_correlated_M(q, phases=None):
    """
    M = |c><c| with |c_n|^2 = q_n.
    """
    q = np.asarray(q, dtype=float)
    q = q / np.sum(q)
    d = len(q)
    if phases is None:
        phases = np.zeros(d)
    c = np.sqrt(q) * np.exp(1j * np.asarray(phases))
    return np.outer(c, c.conj())


def uniform_dephasing_M(d, r):
    """
    M_nm = r^((n-m)^2)/d.
    """
    n = np.arange(d)
    diff = n.reshape(-1, 1) - n.reshape(1, -1)
    M = (r ** (diff ** 2)) / d
    return normalize_density_matrix(M)


def nonuniform_dephasing_M(q, r, phases=None):
    """
    M_nm = sqrt(q_n q_m) exp[i(phi_n-phi_m)] r^((n-m)^2).
    """
    q = np.asarray(q, dtype=float)
    q = q / np.sum(q)
    d = len(q)
    if phases is None:
        phases = np.zeros(d)
    phases = np.asarray(phases, dtype=float)

    n = np.arange(d)
    diff = n.reshape(-1, 1) - n.reshape(1, -1)
    phase_matrix = np.exp(1j * (phases.reshape(-1, 1) - phases.reshape(1, -1)))
    M = np.sqrt(np.outer(q, q)) * phase_matrix * (r ** (diff ** 2))
    return normalize_density_matrix(M)


def coherence_interpolation_M(q, eta, phases=None):
    """
    M(eta) = (1-eta) diag(q) + eta |c><c|,
    where |c_n|^2=q_n.
    """
    q = np.asarray(q, dtype=float)
    q = q / np.sum(q)
    pure = pure_maximally_correlated_M(q, phases=phases)
    M = (1.0 - eta) * diagonal_state(q) + eta * pure
    return normalize_density_matrix(M)


# ---------------------------------------------------------------------------
# One-case verification
# ---------------------------------------------------------------------------

def verify_case(M, case_name, family, d=None, parameter=np.nan, verbose=False):
    M = normalize_density_matrix(M)
    if d is None:
        d = M.shape[0]

    A = method_A_explicit(M)
    B = method_B_compact(M)

    p_difference = float(np.max(np.abs(A["p_FFc"] - B["p_FFc"])))
    entropy_difference = float(abs(A["H_BX_given_AX"] - B["H_P"]))
    zz_error = float(abs(A["H_BZ_given_AZ"]))
    witness_from_explicit = float(np.log(d) - A["H_BZ_given_AZ"] - A["H_BX_given_AX"])
    witness_difference = float(abs(witness_from_explicit - B["V_st"]))

    q = np.real(np.diag(M))
    discord_closed_form = shannon_entropy(q) - von_neumann_entropy(M)

    row = {
        "case_name": case_name,
        "family": family,
        "d": d,
        "parameter": float(parameter),
        "H_BZ_given_AZ_explicit": A["H_BZ_given_AZ"],
        "H_BX_given_AX_explicit": A["H_BX_given_AX"],
        "H_P_compact": B["H_P"],
        "V_st_explicit": witness_from_explicit,
        "V_st_compact": B["V_st"],
        "discord": discord_closed_form,
        "max_joint_probability_difference": p_difference,
        "conditional_entropy_difference": entropy_difference,
        "witness_difference": witness_difference,
        "ZZ_conditional_entropy_error": zz_error,
        "P_min": float(np.min(B["P"])),
        "P_max": float(np.max(B["P"])),
        "P_normalization_error": B["P_normalization_error_before_rescale"],
        "P_max_imaginary_part": B["max_imag_P"],
        **validate_density_matrix(M),
    }

    if verbose:
        print(f"\n[{case_name}]")
        print(f"d={d}, parameter={parameter}")
        print("diag(M) =", np.array2string(q, precision=8, suppress_small=False))
        print("P_s     =", np.array2string(B["P"], precision=12, suppress_small=False))
        print(f"H(B_Z|A_Z) explicit     = {A['H_BZ_given_AZ']:.15e}")
        print(f"H(B_X|A_X) explicit     = {A['H_BX_given_AX']:.15e}")
        print(f"H(P) compact            = {B['H_P']:.15e}")
        print(f"V_st explicit           = {witness_from_explicit:.15e}")
        print(f"V_st compact            = {B['V_st']:.15e}")
        print(f"discord H(q)-S(M)       = {discord_closed_form:.15e}")
        print(f"max |p_exp-p_compact|   = {p_difference:.3e}")
        print(f"|H_exp-H_compact|       = {entropy_difference:.3e}")

    return row


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

def write_csv(path, rows):
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def print_extreme_rows(rows, key, count=8, reverse=False, heading=None):
    ordered = sorted(rows, key=lambda row: row[key], reverse=reverse)
    if heading:
        print(f"\n{heading}")
    for row in ordered[:count]:
        print(
            f"family={row['family']:24s} d={row['d']:2d} "
            f"param={row['parameter']:.12g} "
            f"H_X={row['H_BX_given_AX_explicit']:.12e} "
            f"V_st={row['V_st_explicit']:.12e} "
            f"D={row['discord']:.12e}"
        )


# ---------------------------------------------------------------------------
# Main test suite
# ---------------------------------------------------------------------------

def run_boundary_tests():
    print("=" * 88)
    print("A. EXACT BOUNDARY AND SANITY TESTS")
    print("=" * 88)

    rows = []
    for d in [2, 3, 4, 5, 7]:
        q_uniform = np.ones(d) / d
        q_nonuniform = np.arange(1, d + 1, dtype=float)
        q_nonuniform /= np.sum(q_nonuniform)

        rows.append(verify_case(
            diagonal_state(q_uniform),
            case_name=f"diagonal_uniform_d{d}",
            family="boundary_diagonal_uniform",
            d=d,
            parameter=0.0,
            verbose=True,
        ))

        rows.append(verify_case(
            diagonal_state(q_nonuniform),
            case_name=f"diagonal_nonuniform_d{d}",
            family="boundary_diagonal_nonuniform",
            d=d,
            parameter=0.0,
            verbose=True,
        ))

        rows.append(verify_case(
            pure_maximally_correlated_M(q_uniform),
            case_name=f"maximally_entangled_d{d}",
            family="boundary_maximally_entangled",
            d=d,
            parameter=1.0,
            verbose=True,
        ))

        phases = np.linspace(0.0, 1.1, d)
        rows.append(verify_case(
            pure_maximally_correlated_M(q_nonuniform, phases=phases),
            case_name=f"pure_nonuniform_phased_d{d}",
            family="boundary_pure_nonuniform",
            d=d,
            parameter=1.0,
            verbose=True,
        ))

    return rows


def sensitive_r_grid():
    """
    Dense coverage of:
      - exact r=0 and r=1;
      - tiny coherence near r=0;
      - middle region;
      - extremely close approach to r=1.
    """
    values = [
        0.0,
        1e-12, 1e-10, 1e-8, 1e-6, 1e-5, 1e-4, 1e-3,
        0.005, 0.01, 0.02, 0.05,
        0.10, 0.15, 0.20, 0.30, 0.40, 0.50,
        0.60, 0.70, 0.80, 0.90, 0.95, 0.98, 0.99,
        0.995, 0.999, 0.9999, 0.99999, 0.999999,
        1.0,
    ]
    return np.array(sorted(set(values)), dtype=float)


def run_sensitive_grid_tests():
    print("\n" + "=" * 88)
    print("B. SENSITIVE DEPHASING GRID")
    print("=" * 88)

    rows = []
    r_values = sensitive_r_grid()

    for d in [2, 3, 4, 5, 7]:
        q_uniform = np.ones(d) / d
        q_skewed = np.exp(-0.7 * np.arange(d))
        q_skewed /= np.sum(q_skewed)
        phases = 0.37 * np.arange(d) ** 2

        for r in r_values:
            rows.append(verify_case(
                uniform_dephasing_M(d, r),
                case_name=f"uniform_dephasing_d{d}_r{r:.12g}",
                family="uniform_dephasing",
                d=d,
                parameter=r,
                verbose=(r in [0.0, 1e-6, 0.01, 0.5, 0.99, 0.999999, 1.0]),
            ))

            rows.append(verify_case(
                nonuniform_dephasing_M(q_skewed, r, phases=phases),
                case_name=f"nonuniform_dephasing_d{d}_r{r:.12g}",
                family="nonuniform_dephasing",
                d=d,
                parameter=r,
                verbose=(r in [0.0, 1e-6, 0.01, 0.5, 0.99, 0.999999, 1.0]),
            ))

    return rows


def run_coherence_interpolation_tests():
    print("\n" + "=" * 88)
    print("C. COHERENCE-INTERPOLATION GRID")
    print("=" * 88)

    rows = []
    eta_values = np.array([
        0.0,
        1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-3,
        0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8,
        0.9, 0.95, 0.99, 0.999, 0.999999, 1.0,
    ])

    for d in [2, 3, 5, 7]:
        q = np.exp(-0.55 * np.arange(d))
        q /= np.sum(q)
        phases = np.linspace(0.0, 0.8, d)

        for eta in eta_values:
            rows.append(verify_case(
                coherence_interpolation_M(q, eta, phases=phases),
                case_name=f"coherence_interpolation_d{d}_eta{eta:.12g}",
                family="coherence_interpolation",
                d=d,
                parameter=eta,
                verbose=(eta in [0.0, 1e-8, 0.01, 0.5, 0.99, 1.0]),
            ))

    return rows


def run_random_tests(samples_per_dimension=40):
    print("\n" + "=" * 88)
    print("D. RANDOM DENSITY-MATRIX TESTS")
    print("=" * 88)

    rows = []
    for d in [2, 3, 4, 5, 7]:
        for sample in range(samples_per_dimension):
            M = random_density_matrix(d)
            rows.append(verify_case(
                M,
                case_name=f"random_d{d}_sample{sample:03d}",
                family="random_density_matrix",
                d=d,
                parameter=float(sample),
                verbose=False,
            ))

    print(f"Random cases completed: {len(rows)}")
    return rows


def make_plots(sensitive_rows):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Figure 1: uniform-diagonal dephasing witness
    plt.figure(figsize=(7.2, 4.8))
    for d in [2, 3, 4, 5, 7]:
        subset = [
            row for row in sensitive_rows
            if row["family"] == "uniform_dephasing" and row["d"] == d
        ]
        subset = sorted(subset, key=lambda row: row["parameter"])
        plt.plot(
            [row["parameter"] for row in subset],
            [row["V_st_explicit"] for row in subset],
            marker="o",
            markersize=3,
            linewidth=1.2,
            label=f"d={d}",
        )
    plt.xlabel(r"$r$")
    plt.ylabel(r"$\mathcal{V}_{\mathrm{st}}$")
    plt.title("Entropic-steering violation: uniform-diagonal dephasing family")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "steering_uniform_dephasing.png", dpi=300)
    plt.close()

    # Figure 2: nonuniform-diagonal dephasing witness
    plt.figure(figsize=(7.2, 4.8))
    for d in [2, 3, 4, 5, 7]:
        subset = [
            row for row in sensitive_rows
            if row["family"] == "nonuniform_dephasing" and row["d"] == d
        ]
        subset = sorted(subset, key=lambda row: row["parameter"])
        plt.plot(
            [row["parameter"] for row in subset],
            [row["V_st_explicit"] for row in subset],
            marker="o",
            markersize=3,
            linewidth=1.2,
            label=f"d={d}",
        )
    plt.xlabel(r"$r$")
    plt.ylabel(r"$\mathcal{V}_{\mathrm{st}}$")
    plt.title("Entropic-steering violation: nonuniform-diagonal dephasing family")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "steering_nonuniform_dephasing.png", dpi=300)
    plt.close()


def summarize(all_rows):
    print("\n" + "=" * 88)
    print("E. GLOBAL NUMERICAL DIAGNOSTICS")
    print("=" * 88)

    diagnostics = {
        "total_cases": len(all_rows),
        "max_joint_probability_difference": max(
            row["max_joint_probability_difference"] for row in all_rows
        ),
        "max_conditional_entropy_difference": max(
            row["conditional_entropy_difference"] for row in all_rows
        ),
        "max_witness_difference": max(
            row["witness_difference"] for row in all_rows
        ),
        "max_ZZ_conditional_entropy_error": max(
            row["ZZ_conditional_entropy_error"] for row in all_rows
        ),
        "max_P_normalization_error": max(
            row["P_normalization_error"] for row in all_rows
        ),
        "max_P_imaginary_part": max(
            row["P_max_imaginary_part"] for row in all_rows
        ),
        "minimum_V_st": min(row["V_st_explicit"] for row in all_rows),
        "maximum_V_st": max(row["V_st_explicit"] for row in all_rows),
    }

    for key, value in diagnostics.items():
        if key == "total_cases":
            print(f"{key:42s} = {value}")
        else:
            print(f"{key:42s} = {value:.15e}")

    print_extreme_rows(
        all_rows,
        key="V_st_explicit",
        count=12,
        reverse=False,
        heading="Smallest steering-witness values:",
    )
    print_extreme_rows(
        all_rows,
        key="V_st_explicit",
        count=12,
        reverse=True,
        heading="Largest steering-witness values:",
    )

    # Cases closest to but above zero, excluding exact numerical zero
    positive_rows = [row for row in all_rows if row["V_st_explicit"] > 1e-14]
    print_extreme_rows(
        positive_rows,
        key="V_st_explicit",
        count=15,
        reverse=False,
        heading="Smallest strictly positive violations (sensitive points):",
    )

    status = "PASS"
    if diagnostics["max_joint_probability_difference"] > IDENTITY_TOL:
        status = "FAIL"
    if diagnostics["max_conditional_entropy_difference"] > IDENTITY_TOL:
        status = "FAIL"
    if diagnostics["max_witness_difference"] > IDENTITY_TOL:
        status = "FAIL"
    if diagnostics["max_ZZ_conditional_entropy_error"] > IDENTITY_TOL:
        status = "FAIL"
    if diagnostics["minimum_V_st"] < -IDENTITY_TOL:
        status = "FAIL"

    print("\n" + "-" * 88)
    print(f"FINAL NUMERICAL STATUS: {status}")
    print("-" * 88)

    summary_row = {"status": status, **diagnostics}
    return summary_row


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    boundary_rows = run_boundary_tests()
    sensitive_rows = run_sensitive_grid_tests()
    interpolation_rows = run_coherence_interpolation_tests()
    random_rows = run_random_tests(samples_per_dimension=40)

    all_rows = boundary_rows + sensitive_rows + interpolation_rows + random_rows
    summary_row = summarize(all_rows)

    write_csv(OUTPUT_DIR / "steering_boundary_tests.csv", boundary_rows)
    write_csv(OUTPUT_DIR / "steering_sensitive_grid.csv", sensitive_rows)
    write_csv(OUTPUT_DIR / "steering_interpolation_grid.csv", interpolation_rows)
    write_csv(OUTPUT_DIR / "steering_random_tests.csv", random_rows)
    write_csv(OUTPUT_DIR / "steering_all_tests.csv", all_rows)
    write_csv(OUTPUT_DIR / "steering_summary.csv", [summary_row])

    make_plots(sensitive_rows)

    print("\nFiles written to:", OUTPUT_DIR.resolve())
    for path in sorted(OUTPUT_DIR.iterdir()):
        print("  ", path.name)


if __name__ == "__main__":
    main()
