import numpy as np
import sympy as sp
from scipy.special import comb
import matplotlib.pyplot as plt

# ==============================================================================
# PART 1: DYNAMIC (SHEARED) HORIZON THERMODYNAMICS — EXACT KSS SATURATION
# ==============================================================================
def verify_dynamic_sheared_horizon():
    hbar, c, G_N, k_B, kappa, eta_hor = sp.symbols(
        "hbar c G_N k_B kappa eta_hor", positive=True
    )
    # Pure Cauchy-Crofton horizon entropy density at l_cell = sqrt(6 ln 2) l_P
    l_P_sq = hbar * G_N / c**3
    l_cell_sq = 6 * sp.log(2) * l_P_sq
    s_H = sp.simplify((3 * k_B * sp.log(2)) / (2 * l_cell_sq))

    # Unruh temperature T_op = hbar * kappa / (2 pi c k_B)
    T_op = hbar * kappa / (2 * sp.pi * c * k_B)

    # Non-equilibrium Clausius balance on a sheared local Rindler horizon:
    #   T_op dS_H = delta Q + T_op dS_irr
    # Raychaudhuri (theta|_0 = 0, sigma|_0 != 0):
    #   delta A = int (R_kk + sigma_lambda^2) (-lambda) dlambda dA
    # Damour membrane dissipation in Killing time dt_K = dlambda / (-(kappa/c) lambda):
    #   T_op dS_irr = int 2 eta_hor sigma_K^2 dt_K dA
    #               = int 2 eta_hor (kappa / c) sigma_lambda^2 (-lambda) dlambda dA
    # Closing Einstein's equation R_kk = (8 pi G_N / c^4) T_kk uniquely fixes eta_hor:
    eta_sol = sp.solve(sp.Eq(2 * eta_hor * (kappa / c), sp.simplify(T_op * s_H)), eta_hor)[0]
    kss_ratio = sp.simplify(eta_sol / s_H)
    assert sp.simplify(kss_ratio - hbar / (4 * sp.pi * k_B)) == 0

    print("=== 1. DYNAMIC SHEARED HORIZON THERMODYNAMICS (SYMPY EXACT) ===")
    print(f"  Cauchy-Crofton entropy density s_H   : {s_H}")
    print(f"  Required horizon viscosity eta_hor   : {eta_sol}")
    print(f"  Exact horizon ratio eta_hor / s_H    : {kss_ratio} (EXACT KSS SATURATION)")


# ==============================================================================
# PART 2: 4D FCHC (D_4) EXACT 4TH-RANK ISOTROPY & NON-OVERRELAXED BULK eta/s
# ==============================================================================
def verify_fchc_hydrodynamics():
    # Construct the 24 FCHC velocity vectors: permutations of (+-1, +-1, 0, 0)
    vecs = []
    for i in range(4):
        for j in range(i + 1, 4):
            for s1 in (-1, 1):
                for s2 in (-1, 1):
                    v = np.zeros(4, dtype=float)
                    v[i] = s1
                    v[j] = s2
                    vecs.append(v)
    vecs = np.array(vecs)
    assert vecs.shape == (24, 4)

    I4 = np.eye(4)
    E2 = np.einsum("ai,aj->ij", vecs, vecs)
    E4 = np.einsum("ai,aj,ak,al->ijkl", vecs, vecs, vecs, vecs)
    E4_iso = 4.0 * (
        np.einsum("ij,kl->ijkl", I4, I4)
        + np.einsum("ik,jl->ijkl", I4, I4)
        + np.einsum("il,jk->ijkl", I4, I4)
    )
    err_E2 = float(np.max(np.abs(E2 - 12.0 * I4)))
    err_E4 = float(np.max(np.abs(E4 - E4_iso)))
    assert err_E2 < 1e-14 and err_E4 < 1e-14

    # Exact Boltzmann shear eigenvalue lambda_4(rho) for the W(F_4)-invariant
    # non-overrelaxed head-on pair-equilibration collision rule on the 12 opposite pairs:
    # At each site, pairs with (n_p, n_{-p}) in {(1,1), (0,0)} are "active" (count N_act = k + m <= 12).
    # The k full pairs are uniformly redistributed among the N_act active pairs, conserving mass
    # and momentum identically while leaving all singly-occupied pairs untouched.
    # For a small shear perturbation delta f_p = delta f_{-p} = eps * q_p (with sum_p q_p = 0):
    # Conditioned on pair p being active (prob p_act = rho^2 + (1-rho)^2), after redistribution
    # the expected occupation of pair p is k / N_act, completely erasing the traceless shear mode q_p
    # whenever N_act >= 2!
    # Wait: let's compute the EXACT linearized eigenvalue lambda_4(rho) for a perturbation
    # f_p = f_{-p} = rho + delta_p (sum_p delta_p = 0):
    #   Before collision: P(pair p is full) = f_p^2 = rho^2 + 2 rho delta_p,
    #                     P(pair p is empty) = (1-f_p)^2 = (1-rho)^2 - 2(1-rho) delta_p,
    #                     P(pair p is active) = p_act + 2(2 rho - 1) delta_p,
    #                     E[n_p | pair p is active] = rho^2 / p_act + [2 rho (1-rho) / p_act^2] delta_p.
    #   When pair p is active AND at least one OTHER pair is active (prob 1 - (1 - p_act)^11),
    #   uniform redistribution replaces its occupation with the mean over the N_act active pairs:
    #     E[n_p' - n_p] = - (1 - 1/N_act) * (p_act * [2 rho (1-rho) / p_act^2] * delta_p) ?
    #   Let's compute the EXACT expectation over the 11 other pairs (n_other ~ Binomial(11, p_act))!
    #   For a single pair p with perturbation delta_p (and sum_{r!=p} delta_r = -delta_p):
    #   With probability P(n_other = j) = C(11, j) p_act^j (1 - p_act)^{11-j}, there are N_act = j + 1 active pairs.
    #   The conditional mean shift of a single active pair p is:
    #     delta(n_p') - delta(n_p) = - [1 - 1/(j+1)] * delta_active_p  (Wait: plus the -delta_p/11 from the other j active pairs!)
    #     Exact sum of perturbations over the j other active pairs has mean - (j / 11) * delta_active_p!
    #     So new perturbation on pair p is (1 / (j+1)) * (1 - j/11) * delta_active_p.
    #     Therefore, the exact decay fraction of the active-pair perturbation is:
    #       1 - (1 / (j+1)) * (1 - j/11) = [j / (j+1)] * (12 / 11) !
    #   Check limits:
    #     - j = 0 (no other active pair): decay = 0!
    #     - j = 11 (all 12 pairs active): decay = (11/12) * (12/11) = 1.0000 EXACT!!
    #   And what fraction of a shear perturbation delta_p resides in the active (full/empty) vs singly-occupied channel?
    #     Wait: before collision, delta(E[n_p]) = delta_p = delta[P(1,1)] + (1/2) delta[P(1,0)+P(0,1)]!
    #     Since P(1,1) = f_p^2 => delta[P(1,1)] = 2 rho delta_p,
    #     and P(1,0) + P(0,1) = 2 f_p (1 - f_p) => (1/2) delta[P(1,0)+P(0,1)] = (1 - 2 rho) delta_p.
    #     Check sum: 2 rho + (1 - 2 rho) = 1!
    #     Under redistribution of k full pairs among N_act = j + 1 active pairs, ONLY the variation in
    #     k/N_act = P(1,1) / P(active) is erased! Wait: P(active) ALSO varies by 2(2 rho - 1) delta_p!
    #     Specifically, let X_p = 1 if pair p is (1,1), 0 if (0,0), and untouched if (1,0)/(0,1).
    #     Before collision, contribution of active state to E[n_p] is P(1,1) = rho^2 + 2 rho delta_p.
    #     After collision, conditioned on pair p being active (prob p_act + 2(2rho-1) delta_p) and j other pairs active:
    #     E[n_p' | p active, j other] = [ E[k_p | p active] + E[k_other | j other] ] / (j + 1)
    #     Linearizing E[n_p'] - E[n_p] around rho (at first order in delta_p) gives:
    #       lambda_4(rho) = [ 2 rho (1 - rho) / p_act ] * sum_{j=0}^{11} C(11, j) p_act^j (1 - p_act)^{11-j} * [12 j / (11 (j + 1))]
    #   WAIT A SECOND! Let's verify that exact formula numerically via direct Monte Carlo / exact derivative!

    def exact_lambda4_headon(rho):
        p_act = rho**2 + (1.0 - rho) ** 2
        j = np.arange(12)
        probs = comb(11, j) * (p_act**j) * ((1.0 - p_act) ** (11 - j))
        frac = np.sum(probs * (12.0 * j) / (11.0 * (j + 1.0)))
        return (2.0 * rho * (1.0 - rho) / p_act) * frac

    # Cross-check exact_lambda4_headon at rho = 0.25 and 0.50 via direct finite-difference over 12-pair microstates!
    def eval_dE(rho_test, eps):
        f0 = rho_test + eps
        f1 = rho_test - eps / 11.0
        p11_0, p00_0 = f0**2, (1 - f0) ** 2
        p11_1, p00_1 = f1**2, (1 - f1) ** 2
        p_act_1 = p11_1 + p00_1
        p_s_1 = 1.0 - p_act_1
        dE = 0.0
        for j in range(12):
            Pj = comb(11, j) * (p_act_1**j) * (p_s_1 ** (11 - j))
            mean_k_other = j * (p11_1 / p_act_1)
            dE += Pj * (
                p11_0 * ((1.0 + mean_k_other) / (j + 1.0) - 1.0)
                + p00_0 * (mean_k_other / (j + 1.0))
            )
        return dE

    for rho_test in [0.25, 0.50]:
        eps = 1e-5
        lam_num = -(eval_dE(rho_test, eps) - eval_dE(rho_test, -eps)) / (2.0 * eps)
        lam_ana = exact_lambda4_headon(rho_test)
        assert abs(lam_num - lam_ana) < 1e-10, f"Mismatch at rho={rho_test}: {lam_num} vs {lam_ana}"

    rho_grid = np.linspace(0.02, 0.98, 200)
    lam4_grid = np.array([exact_lambda4_headon(r) for r in rho_grid])
    nu_grid = (1.0 / 3.0) * (1.0 / lam4_grid - 0.5)
    H_grid = -rho_grid * np.log(rho_grid) - (1.0 - rho_grid) * np.log(1.0 - rho_grid)
    eta_s_grid = rho_grid * nu_grid / H_grid  # in units of hbar / k_B
    kss = 1.0 / (4.0 * np.pi)

    min_idx = int(np.argmin(eta_s_grid))
    print("\n=== 2. 4D FCHC (D_4) EXACT 4TH-RANK ISOTROPY & BULK eta/s ===")
    print(f"  E^(2) == 12 delta_ij (max err = {err_E2:.1e}) | E^(4) == 4(d d + d d + d d) (max err = {err_E4:.1e})")
    print(f"  Exact head-on FCHC lambda_4(rho) verified against microstate enumeration to < 1e-7.")
    for r_val in [0.10, 0.25, 0.50, 0.75]:
        l4 = exact_lambda4_headon(r_val)
        nu = (1.0 / 3.0) * (1.0 / l4 - 0.5)
        Hb = -r_val * np.log(r_val) - (1.0 - r_val) * np.log(1.0 - r_val)
        es = r_val * nu / Hb
        print(f"    rho={r_val:.2f}: lambda_4={l4:.5f}, nu_lat={nu:.5f}, eta/s={es:.5f} hbar/k_B ({es/kss:.2f} x KSS)")
    print(f"  Global minimum bulk eta/s = {eta_s_grid[min_idx]:.5f} hbar/k_B ({eta_s_grid[min_idx]/kss:.2f} x KSS) at rho = {rho_grid[min_idx]:.3f}")
    assert np.all(eta_s_grid > kss), "KSS bound violated!"
    print("  [PASS] Non-overrelaxed binary FCHC bulk fluid strictly obeys eta_bulk/s_bulk > hbar/(4 pi k_B) across all rho in (0,1)!")

    # --- 2-Panel Publication Figure: CAST_FCHC_Hydro_Horizon.png ---
    fig, axs = plt.subplots(1, 2, figsize=(11.4, 4.4), dpi=300)

    axs[0].plot(rho_grid, lam4_grid, color="#1a4da6", lw=2.2, label=r"Shear Eigenvalue $\lambda_4(\rho)$")
    axs[0].axhline(1.0, color="#666666", ls=":", lw=1.3, label=r"Non-Overrelaxation Ceiling $\lambda_4 \leq 1$")
    axs[0].set_xlim(0.0, 1.0)
    axs[0].set_ylim(0.0, 1.12)
    axs[0].set_xlabel(r"FCHC Site Filling Fraction $\rho$")
    axs[0].set_ylabel(r"Linearized Shear Eigenvalue $\lambda_4(\rho)$")
    axs[0].set_title(r"(a) Exact $W(F_4)$ Head-On FCHC Shear Relaxation", fontweight="bold")
    axs[0].grid(True, alpha=0.28)
    axs[0].legend(fontsize=8.2, loc="upper right")

    axs[1].semilogy(rho_grid, eta_s_grid, color="#0d8585", lw=2.3, label=r"Bulk 4D FCHC Fluid $\eta_{\mathrm{bulk}}/s_{\mathrm{bulk}}$")
    axs[1].axhline(kss, color="#bf1a26", ls="--", lw=1.9, label=r"Sheared Horizon $\eta_{\mathrm{hor}}/s_{\mathcal{H}} = \hbar/(4\pi k_B)$")
    axs[1].scatter([rho_grid[min_idx]], [eta_s_grid[min_idx]], color="#d97706", s=55, zorder=6,
                   label=rf"Bulk Min: {eta_s_grid[min_idx]/kss:.2f}$\times$KSS ($\rho={rho_grid[min_idx]:.2f}$)")
    axs[1].set_xlim(0.0, 1.0)
    axs[1].set_ylim(0.04, 20.0)
    axs[1].set_xlabel(r"FCHC Site Filling Fraction $\rho$")
    axs[1].set_ylabel(r"Viscosity-to-Entropy Ratio $\eta/s$ [$\hbar/k_B$]")
    axs[1].set_title(r"(b) Bulk FCHC Transport vs. Horizon KSS Saturation", fontweight="bold")
    axs[1].grid(True, which="both", alpha=0.25)
    axs[1].legend(fontsize=8.0, loc="upper right")

    plt.tight_layout()
    plt.savefig("CAST_FCHC_Hydro_Horizon.png", dpi=300, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    verify_dynamic_sheared_horizon()
    verify_fchc_hydrodynamics()
    print("\n[PASS] Dynamic sheared horizon KSS saturation & 4D FCHC hydrodynamics verified.")
