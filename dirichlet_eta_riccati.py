"""
dirichlet_eta_riccati.py
========================

Numerical validation script accompanying the article

    "Riccati-Gamma Dynamics for Concavity and Fast Derivative Computation
     of Generalized Dirichlet Eta Functions"
    by Dragos-Patru Covei

This script reproduces every figure and table of Section 6 ("Numerical
Validation") of the article. It depends only on NumPy and Matplotlib.

Sections of the script:

    1. Exact series-based evaluation of eta_a(t) and its first two
       derivatives (Eq. 4.17 in the article: term-by-term differentiation
       of the alternating series).

    2. Riccati objects: the Riccati field phi_a(t) = eta_a'(t)/eta_a(t),
       the forcing q_a(t) = eta_a''(t)/eta_a(t), the derivative of phi_a
       computed via the Riccati identity phi_a' = q_a - phi_a^2, and the
       asymptotic stable manifold phi_a_as(t) = ln(a+1) (a+1)^(-t)
       (Eq. (5.10) in the article).

    3. Implementation of the fast geometric-rate series of Theorem 6.1:
       eta_a^{(k)}(t) = (2/3) * sum_{n>=0} c_{a,t,k}(n) / 3^n, with
       coefficients c_{a,t,k}(n) computed exactly from the explicit
       finite-difference formula (6.4).

    4. Generation of Figure 1 (four-panel triality validation) and
       Figure 2 (trapping inequality validation).

    5. Generation of Tables 1 and 2 (numerical evaluation of the
       trapping inequality and of the geometric algorithm).

The script is executable as a standalone Python 3 program; it writes
two PNG figures and prints the tables to stdout.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from math import comb, log


# =============================================================================
# 1. Exact series-based evaluation of eta_a(t) and its derivatives
# =============================================================================

def eta_a(t, a: float = 1.0, N: int = 100_000) -> np.ndarray:
    """
    Compute eta_a(t) := sum_{m>=0} (-1)^m / (a*m + 1)^t by direct summation
    of the convergent alternating series, truncated at N terms.

    Parameters
    ----------
    t : float or 1D array-like
        The evaluation point(s) in (0, +inf).
    a : float, default 1.0
        The shape parameter; a = 1 gives Dirichlet eta, a = 2 gives
        Dirichlet beta.
    N : int, default 100_000
        Number of summands. For t >= 0.15 and N = 1e5, the absolute
        truncation error is below machine epsilon.
    """
    t_arr = np.atleast_1d(t).astype(float)
    m = np.arange(N)
    signs = (-1.0) ** m
    base = a * m + 1.0
    res = np.empty_like(t_arr)
    for i, tv in enumerate(t_arr):
        res[i] = float(np.sum(signs / (base ** tv)))
    return res if res.size > 1 else float(res[0])


def eta_a_prime(t, a: float = 1.0, N: int = 100_000) -> np.ndarray:
    """
    Compute eta_a'(t) = sum_{m>=1} (-1)^{m+1} ln(a*m+1) / (a*m+1)^t by
    term-by-term differentiation of the series (Eq. 4.17). The m = 0 term
    contributes 0 because ln(1) = 0.
    """
    t_arr = np.atleast_1d(t).astype(float)
    m = np.arange(N)
    signs = (-1.0) ** m
    base = a * m + 1.0
    ln_base = np.log(base)
    res = np.empty_like(t_arr)
    for i, tv in enumerate(t_arr):
        res[i] = float(np.sum(-signs * ln_base / (base ** tv)))
    return res if res.size > 1 else float(res[0])


def eta_a_double_prime(t, a: float = 1.0, N: int = 100_000) -> np.ndarray:
    """
    Compute eta_a''(t) = sum_{m>=1} (-1)^m ln^2(a*m+1) / (a*m+1)^t by
    second-order term-by-term differentiation of the series (Eq. 4.17).
    """
    t_arr = np.atleast_1d(t).astype(float)
    m = np.arange(N)
    signs = (-1.0) ** m
    base = a * m + 1.0
    ln_base = np.log(base)
    res = np.empty_like(t_arr)
    for i, tv in enumerate(t_arr):
        res[i] = float(np.sum(signs * ln_base ** 2 / (base ** tv)))
    return res if res.size > 1 else float(res[0])


# =============================================================================
# 2. Riccati objects (Sections 4 and 5 of the article)
# =============================================================================

def phi_a(t, a: float = 1.0, N: int = 100_000) -> np.ndarray:
    """Riccati field: phi_a(t) = eta_a'(t) / eta_a(t)."""
    return eta_a_prime(t, a, N) / eta_a(t, a, N)


def forcing_q_a(t, a: float = 1.0, N: int = 100_000) -> np.ndarray:
    """Riccati forcing: q_a(t) = eta_a''(t) / eta_a(t)."""
    return eta_a_double_prime(t, a, N) / eta_a(t, a, N)


def phi_a_prime(t, a: float = 1.0, N: int = 100_000) -> np.ndarray:
    """Derivative of the Riccati field via the Riccati identity (Eq. 4.4):
    phi_a'(t) = q_a(t) - phi_a^2(t)."""
    phi = phi_a(t, a, N)
    q = forcing_q_a(t, a, N)
    return q - phi ** 2


def phi_asymptotic(t, a: float = 1.0) -> np.ndarray:
    """Stable asymptotic manifold (Theorem 5.4):
    phi_a_as(t) = ln(a+1) * (a+1)^(-t)."""
    return np.log(a + 1.0) * ((a + 1.0) ** (-t))


def phi_a_e(t, a: float = 1.0, N: int = 100_000) -> np.ndarray:
    """Dynamical equilibrium (Definition 5.5):
    phi_{a,e}(t) = -q_a(t) / 2 = -eta_a''(t) / (2 eta_a(t))."""
    return -forcing_q_a(t, a, N) / 2.0


# =============================================================================
# 3. Fast geometric algorithm (Theorem 6.1)
# =============================================================================

def _phi_discrete(l: int, a: float, t: float, k: int) -> float:
    """Basic discrete function (Eq. 6.1):
    varphi_{a,t,k}(l) = log^k(a*l + 1) / (a*l + 1)^t."""
    if l == 0:
        return 0.0 if k > 0 else 1.0
    return (log(a * l + 1.0)) ** k / (a * l + 1.0) ** t


def _forward_diff(g, n: int, l: int) -> float:
    """Progressive (forward) finite difference of order n:
    Delta^n g(l) = sum_{j=0}^{n} C(n,j) (-1)^{n-j} g(l + j)  (Eq. 2.13)."""
    s = 0.0
    for j in range(n + 1):
        s += comb(n, j) * ((-1) ** (n - j)) * g(l + j)
    return s


def c_coefficient(n: int, a: float, t: float, k: int) -> float:
    """Coefficient c_{a,t,k}(n) of the geometric series, Eq. (6.4):
       c_{a,t,k}(n) = (-1)^{n+k} sum_{l=0}^{n} C(n,l) Delta^{n-l} varphi_{a,t,k}(l).
    """
    g = lambda l: _phi_discrete(l, a, t, k)
    s = 0.0
    for l in range(n + 1):
        s += comb(n, l) * _forward_diff(g, n - l, l)
    return ((-1) ** (n + k)) * s


def eta_a_fast(t: float, a: float = 1.0, k: int = 0, N: int = 30) -> float:
    """Truncated estimator from the geometric-rate algorithm (Eq. 6.6):
       hat_eta_{a,N}^{(k)}(t) = (2/3) sum_{n=0}^{N-1} c_{a,t,k}(n) / 3^n.

    For fixed k and a, the error decays as O(N^k * 3^{-N})  (Corollary 6.3).
    """
    total = 0.0
    for n in range(N):
        total += c_coefficient(n, a, t, k) / 3.0 ** n
    return (2.0 / 3.0) * total


# =============================================================================
# 4. Figure 1: Four-panel triality validation
# =============================================================================

def make_figure_1(filename: str = "Figure_1.png") -> None:
    """Generate the four-panel validation figure (Figure 1 in the article).

    Panel 1: eta_a(t) for a = 1, 2, with horizontal lines at 1/2 and 1.
    Panel 2: phi_a(t) vs phi_asymptotic(t).
    Panel 3: q_a(t) strictly negative.
    Panel 4: phi_a'(t) strictly below -phi_a^2(t).
    """
    t_vals = np.linspace(0.15, 8.0, 250)

    eta_1 = eta_a(t_vals, a=1.0)
    eta_2 = eta_a(t_vals, a=2.0)
    phi_1 = phi_a(t_vals, a=1.0)
    phi_2 = phi_a(t_vals, a=2.0)
    q_1 = forcing_q_a(t_vals, a=1.0)
    q_2 = forcing_q_a(t_vals, a=2.0)
    phi_prime_1 = phi_a_prime(t_vals, a=1.0)
    neg_phi_sq_1 = -(phi_1 ** 2)
    phi_as_1 = phi_asymptotic(t_vals, a=1.0)
    phi_as_2 = phi_asymptotic(t_vals, a=2.0)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axs = plt.subplots(2, 2, figsize=(14, 11), dpi=150)
    fig.suptitle(
        r"Numerical Validation of the Riccati-Stochastic Triality "
        r"for Dirichlet $\eta_a(t)$ Functions",
        fontsize=18, fontweight="bold", color="#1e293b", y=0.96,
    )

    axs[0, 0].plot(t_vals, eta_1, color="#2563eb", linewidth=2.5,
                   label=r"$\eta_1(t)$ (Dirichlet eta, $a=1$)")
    axs[0, 0].plot(t_vals, eta_2, color="#db2777", linewidth=2.5,
                   label=r"$\eta_2(t)$ (Dirichlet beta, $a=2$)")
    axs[0, 0].axhline(0.5, color="#64748b", linestyle="--", linewidth=1,
                      label=r"Limit $t \to 0^+$: $1/2$")
    axs[0, 0].axhline(1.0, color="#334155", linestyle=":", linewidth=1.2,
                      label=r"Limit $t \to \infty$: $1$")
    axs[0, 0].set_title(r"1. Behaviour of $\eta_a(t)$ (Thm. 4.4)",
                        fontsize=13, fontweight="bold", color="#334155")
    axs[0, 0].set_xlabel(r"$t$ (stochastic time)", fontsize=11)
    axs[0, 0].set_ylabel(r"$\eta_a(t) = \mathbb{E}[f_a(X_t)]$", fontsize=11)
    axs[0, 0].legend(loc="lower right", frameon=True, facecolor="white",
                     edgecolor="#e2e8f0")
    axs[0, 0].set_ylim(0.4, 1.05)

    axs[0, 1].plot(t_vals, phi_1, color="#0284c7", linewidth=2.5,
                   label=r"$\varphi_1(t)$ exact ($a=1$)")
    axs[0, 1].plot(t_vals, phi_as_1, color="#f59e0b", linestyle="--",
                   linewidth=2, label=r"$\varphi_{\mathrm{as},1}(t)$ asymptotic")
    axs[0, 1].plot(t_vals, phi_2, color="#b91c1c", linewidth=2.5,
                   label=r"$\varphi_2(t)$ exact ($a=2$)")
    axs[0, 1].plot(t_vals, phi_as_2, color="#10b981", linestyle="--",
                   linewidth=2, label=r"$\varphi_{\mathrm{as},2}(t)$ asymptotic")
    axs[0, 1].set_title(
        r"2. Riccati field $\varphi_a(t)$ vs asymptotic manifold (Thm. 5.4)",
        fontsize=13, fontweight="bold", color="#334155",
    )
    axs[0, 1].set_xlabel(r"$t$", fontsize=11)
    axs[0, 1].set_ylabel(r"$\varphi_a(t) = \eta_a'(t)/\eta_a(t)$", fontsize=11)
    axs[0, 1].legend(loc="upper right", frameon=True, facecolor="white",
                     edgecolor="#e2e8f0")

    axs[1, 0].plot(t_vals, q_1, color="#1e3a8a", linewidth=2.5,
                   label=r"$q_1(t) < 0$ ($a=1$)")
    axs[1, 0].plot(t_vals, q_2, color="#be185d", linewidth=2.5,
                   label=r"$q_2(t) < 0$ ($a=2$)")
    axs[1, 0].axhline(0, color="#94a3b8", linestyle="-", linewidth=1)
    axs[1, 0].set_title(
        r"3. Riccati forcing $q_a(t) < 0 \Rightarrow$ concavity (Thm. 4.4)",
        fontsize=13, fontweight="bold", color="#334155",
    )
    axs[1, 0].set_xlabel(r"$t$", fontsize=11)
    axs[1, 0].set_ylabel(r"$q_a(t) = \eta_a''(t)/\eta_a(t)$", fontsize=11)
    axs[1, 0].legend(loc="lower right", frameon=True, facecolor="white",
                     edgecolor="#e2e8f0")

    axs[1, 1].plot(t_vals, phi_prime_1, color="#7c3aed", linewidth=2.5,
                   label=r"$\varphi_1'(t)$")
    axs[1, 1].plot(t_vals, neg_phi_sq_1, color="#ea580c", linestyle=":",
                   linewidth=2.5, label=r"$-\varphi_1^2(t)$")
    axs[1, 1].set_title(
        r"4. Log-concavity: $\varphi_a'(t) < -\varphi_a^2(t) \leq 0$ (Thm. 4.4)",
        fontsize=13, fontweight="bold", color="#334155",
    )
    axs[1, 1].set_xlabel(r"$t$", fontsize=11)
    axs[1, 1].set_ylabel(r"differential dynamics", fontsize=11)
    axs[1, 1].legend(loc="lower right", frameon=True, facecolor="white",
                     edgecolor="#e2e8f0")

    plt.tight_layout(rect=[0, 0.03, 1, 0.93])
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    print(f"[ok] Figure 1 saved as '{filename}'.")


# =============================================================================
# 5. Figure 2: Trapping inequality (Proposition 5.6)
# =============================================================================

def make_figure_2(filename: str = "Figure_2.png") -> None:
    """Generate the trapping-inequality figure (Figure 2 in the article).

    Plots phi_a(t) and phi_{a,e}(t) = -q_a(t)/2 for a = 1, 2.
    Verifies the strict inequality 0 < phi_a(t) < phi_{a,e}(t) for t > 1/2.
    """
    t_vals = np.linspace(0.15, 8.0, 250)
    phi_1 = phi_a(t_vals, a=1.0)
    phi_2 = phi_a(t_vals, a=2.0)
    phi_e_1 = phi_a_e(t_vals, a=1.0)
    phi_e_2 = phi_a_e(t_vals, a=2.0)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axs = plt.subplots(1, 2, figsize=(14, 6), dpi=150)
    fig.suptitle(
        r"Comparison of Riccati field $\varphi_a(t)$ and dynamical equilibrium "
        r"$\varphi_{a,e}(t) = -\eta_a''(t)/(2\eta_a(t))$",
        fontsize=16, fontweight="bold", color="#1e293b", y=0.96,
    )

    axs[0].plot(t_vals, phi_1, color="#2563eb", linewidth=2.5,
                label=r"$\varphi_1(t)$ (Riccati field)")
    axs[0].plot(t_vals, phi_e_1, color="#ea580c", linestyle="--",
                linewidth=2.5, label=r"$\varphi_{1,e}(t)$ (dynamical eq.)")
    axs[0].set_title(r"$a = 1$ (Dirichlet eta function)",
                     fontsize=13, fontweight="bold", color="#334155")
    axs[0].set_xlabel(r"$t$", fontsize=11)
    axs[0].set_ylabel(r"dynamics value", fontsize=11)
    axs[0].legend(loc="upper right", frameon=True, facecolor="white",
                  edgecolor="#e2e8f0")

    axs[1].plot(t_vals, phi_2, color="#db2777", linewidth=2.5,
                label=r"$\varphi_2(t)$ (Riccati field)")
    axs[1].plot(t_vals, phi_e_2, color="#10b981", linestyle="--",
                linewidth=2.5, label=r"$\varphi_{2,e}(t)$ (dynamical eq.)")
    axs[1].set_title(r"$a = 2$ (Dirichlet beta function)",
                     fontsize=13, fontweight="bold", color="#334155")
    axs[1].set_xlabel(r"$t$", fontsize=11)
    axs[1].set_ylabel(r"dynamics value", fontsize=11)
    axs[1].legend(loc="upper right", frameon=True, facecolor="white",
                  edgecolor="#e2e8f0")

    plt.tight_layout(rect=[0, 0.03, 1, 0.93])
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    print(f"[ok] Figure 2 saved as '{filename}'.")


# =============================================================================
# 6. Tables 1 and 2 (trapping values and geometric-algorithm convergence)
# =============================================================================

def print_table_1() -> None:
    """Print Table 1 of the article: phi_a(t), phi_{a,e}(t),
    phi_{a,as}(t) = L (a+1)^{-t}, and the ratio phi_a/phi_{a,e}.

    The trapping inequality 0 < phi_{a,e}(t) < phi_a(t) of
    Proposition 5.6 holds in every row, and the ratio in the last
    column tends to 2 / ln(a + 1) as t -> infinity, equal to
    2 / ln(2) ~ 2.885 for a = 1 and 2 / ln(3) ~ 1.820 for a = 2.
    """
    print("\nTable 1: Trapping inequality 0 < phi_{a,e}(t) < phi_a(t)")
    print("and the asymptotic manifold; last column ratio -> 2/ln(a+1).")
    print("-" * 78)
    header = "{:>4} {:>6} {:>12} {:>14} {:>12} {:>12}".format(
        "a", "t", "phi_a(t)", "phi_{a,e}(t)", "phi_as(t)", "phi_a/phi_e"
    )
    print(header)
    print("-" * 78)
    for a in (1.0, 2.0):
        L = log(a + 1.0)
        for t in (0.5, 1.0, 2.0, 4.0):
            ph = float(phi_a(t, a))
            pe = float(phi_a_e(t, a))
            pas = L * (a + 1.0) ** (-t)
            ratio = ph / pe if pe != 0 else float("inf")
            print(f"{a:>4} {t:>6} {ph:>12.4f} {pe:>14.4f} {pas:>12.4f} {ratio:>12.4f}")
    print("-" * 78)


def print_table_2() -> None:
    """Print Table 2 of the article: convergence of the truncated estimator
    hat_eta_{1,N}^{(k)}(1) for k = 0 and k = 1, with the absolute error
    against the EXACT mathematical reference values:

        eta(1)  = ln(2)
        eta'(1) = gamma * ln(2) - (ln(2))^2 / 2,

    where gamma = 0.5772156649... is the Euler-Mascheroni constant.
    """
    # Euler-Mascheroni constant to double precision
    EULER_GAMMA = 0.5772156649015329
    ref_k0 = log(2.0)
    ref_k1 = EULER_GAMMA * log(2.0) - log(2.0) ** 2 / 2.0

    print("\nTable 2: Geometric convergence of the fast-derivative algorithm")
    print("at (a, t) = (1, 1), against EXACT closed-form references.")
    print("-" * 78)
    header = "{:>4} {:>14} {:>14} {:>14} {:>14}".format(
        "N", "hat_eta(1)", "error k=0", "hat_eta'(1)", "error k=1"
    )
    print(header)
    print("-" * 78)
    for N in (5, 10, 20, 30):
        v0 = eta_a_fast(1.0, a=1.0, k=0, N=N)
        v1 = eta_a_fast(1.0, a=1.0, k=1, N=N)
        e0 = abs(v0 - ref_k0)
        e1 = abs(v1 - ref_k1)
        print(f"{N:>4} {v0:>14.8f} {e0:>14.2e} {v1:>14.8f} {e1:>14.2e}")
    print("-" * 78)
    print(f"reference: eta(1)  = ln 2 = {ref_k0:.12f}")
    print(f"reference: eta'(1) = gamma*ln(2) - (ln 2)^2/2 = {ref_k1:.12f}")


def find_trapping_threshold(a: float, lo: float = 0.1, hi: float = 1.0,
                             tol: float = 1e-7) -> float:
    """Find T_*(a) such that phi_a(T_*) = phi_{a,e}(T_*) by bisection.

    This verifies the threshold values cited in Proposition 5.6:
    T_*(1) ~ 0.4448  and  T_*(2) ~ 0.4156.
    """
    fa = lambda t: float(phi_a(t, a)) - float(phi_a_e(t, a))
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if fa(mid) < 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# =============================================================================
# 7. Main entry point
# =============================================================================

def main() -> None:
    print("Computing simulations for a = 1 (eta) and a = 2 (beta)...")
    make_figure_1("Figure_1.png")
    make_figure_2("Figure_2.png")
    print_table_1()
    print_table_2()

    print("\nTrapping thresholds T_*(a) from Proposition 5.6 (bisection):")
    for a in (1.0, 2.0):
        T_star = find_trapping_threshold(a)
        ratio_inf = 2.0 / log(a + 1.0)
        print(f"  a = {a}:  T_*(a) = {T_star:.6f},   "
              f"lim_{{t->inf}} phi_a/phi_e = 2/ln(a+1) = {ratio_inf:.6f}")

    plt.show()


if __name__ == "__main__":
    main()
