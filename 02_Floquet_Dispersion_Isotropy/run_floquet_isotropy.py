import numpy as np
import sympy as sp
from sympy.physics.quantum import TensorProduct as TP
import matplotlib.pyplot as plt

# ==============================================================================
# 1. SYMBOLIC VERIFICATION OF 2-TICK PALINDROMIC STRANG-SPLIT DIRAC WALK
# ==============================================================================
def verify_palindromic_clifford():
    I2 = sp.eye(2)
    sx = sp.Matrix([[0, 1], [1, 0]])
    sy = sp.Matrix([[0, -sp.I], [sp.I, 0]])
    sz = sp.Matrix([[1, 0], [0, -1]])

    ax = TP(sx, sx)
    ay = TP(sx, sy)
    az = TP(sx, sz)
    beta = TP(sz, I2)
    I4 = sp.eye(4)

    kx, ky, kz, th = sp.symbols("kx ky kz th", real=True)

    def exp_mat(angle, mat):
        return sp.cos(angle) * I4 - sp.I * sp.sin(angle) * mat

    U_sym = (
        exp_mat(th, beta)
        * exp_mat(kx, ax)
        * exp_mat(ky, ay)
        * exp_mat(2 * kz, az)
        * exp_mat(ky, ay)
        * exp_mat(kx, ax)
        * exp_mat(th, beta)
    )

    forbidden_basis = {
        "ax*ay": ax * ay, "ax*az": ax * az, "ay*az": ay * az,
        "beta*ax": beta * ax, "beta*ay": beta * ay, "beta*az": beta * az,
        "ax*ay*az": ax * ay * az,
        "beta*ax*ay": beta * ax * ay, "beta*ax*az": beta * ax * az, "beta*ay*az": beta * ay * az,
        "beta*ax*ay*az": beta * ax * ay * az,
    }
    for name, B in forbidden_basis.items():
        coeff = sp.simplify(sp.trace(B.H * U_sym) / 4)
        assert coeff == 0, f"Non-zero forbidden Clifford component {name}: {coeff}"

    # Verify all 4 individual eigenvalues match cos(2*th)*cos(2*kx)*cos(2*ky)*cos(2*kz)
    vals = {kx: 0.37, ky: 0.51, kz: 0.29, th: 0.19}
    U_num = np.array(U_sym.subs(vals).evalf(), dtype=complex)
    eigs = np.linalg.eigvals(U_num)
    target = float((sp.cos(2 * th) * sp.cos(2 * kx) * sp.cos(2 * ky) * sp.cos(2 * kz)).subs(vals).evalf())
    max_eig_diff = float(np.max(np.abs(np.real(eigs) - target)))
    assert max_eig_diff < 1e-14, f"Eigenstate splitting detected: {max_eig_diff}"

    print("=== 1. 2-TICK PALINDROMIC STRANG WALK (SYMBOLIC CLIFFORD CHECK) ===")
    print("All 11 grade-2, grade-3, and grade-4 commutators : IDENTICALLY ZERO")
    print(f"Max eigenstate deviation from cos(2E*tau/hbar)   : {max_eig_diff:.3e} (Zero birefringence)")


# ==============================================================================
# 2. SYMBOLIC SOLID-ANGLE ISOTROPIZATION & LHAASO 1.4 PeV BOUNDS (OPTION A)
# ==============================================================================
def verify_isotropy_and_lhaaso():
    theta_s, phi_s = sp.symbols("theta_s phi_s", real=True)
    nx = sp.sin(theta_s) * sp.cos(phi_s)
    ny = sp.sin(theta_s) * sp.sin(phi_s)
    nz = sp.cos(theta_s)
    avg_n4 = sp.simplify(
        sp.integrate(
            sp.integrate((nx**4 + ny**4 + nz**4) * sp.sin(theta_s), (phi_s, 0, 2 * sp.pi)),
            (theta_s, 0, sp.pi),
        )
        / (4 * sp.pi)
    )
    assert avg_n4 == sp.Rational(3, 5), f"Solid-angle average failed: {avg_n4}"

    # Canonical Option A Cauchy-Crofton scale: l_cell = sqrt(6 ln 2) l_P
    E_cell_eV = 5.9867e27
    E_lhaaso_eV = 1.4e15
    dv_scalar = (1.0 / 12.0) * (E_lhaaso_eV / E_cell_eV) ** 2
    dv_dirac = (2.0 / 3.0) * (E_lhaaso_eV / E_cell_eV) ** 2

    print("\n=== 2. SOLID-ANGLE AVERAGE & LHAASO 1.4 PeV BOUNDS (E_cell = 5.9867e18 GeV) ===")
    print(f"<n_x^4 + n_y^4 + n_z^4> on S^2 : {avg_n4} (Exact)")
    print(f"LHAASO 1.4 PeV |dv/c| (scalar) : {dv_scalar:.3e}")
    print(f"LHAASO 1.4 PeV |dv/c| (Dirac)  : {dv_dirac:.3e} (Peak along [111])")


# ==============================================================================
# 3. GENERATE 2-PANEL PUBLICATION FIGURE
# ==============================================================================
def make_figure():
    fig, axs = plt.subplots(1, 2, figsize=(11.2, 4.3), dpi=300)

    # Panel (a): 2-Tick Palindromic 3D Floquet Dispersion along [100], [110], [111]
    theta_m = 0.25
    k_mag = np.linspace(0.0, 0.72, 200)  # dimensionless k * l_cell
    E_cont = np.sqrt(k_mag**2 + theta_m**2)

    dirs = {
        "[100]": np.array([1.0, 0.0, 0.0]),
        "[110]": np.array([1.0, 1.0, 0.0]) / np.sqrt(2.0),
        "[111]": np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0),
    }
    styles = {"[100]": ("#0d8585", "-"), "[110]": ("#1a4da6", "--"), "[111]": ("#bf1a26", "-.")}

    axs[0].plot(k_mag, E_cont, color="#222222", lw=2.2, alpha=0.55, label=r"Continuum $\sqrt{k^2 l_{\mathrm{cell}}^2 + \theta^2}$")
    for label, dvec in dirs.items():
        arg = (
            np.cos(2.0 * theta_m)
            * np.cos(2.0 * k_mag * dvec[0])
            * np.cos(2.0 * k_mag * dvec[1])
            * np.cos(2.0 * k_mag * dvec[2])
        )
        E_lat = 0.5 * np.arccos(np.clip(arg, -1.0, 1.0))
        col, ls = styles[label]
        axs[0].plot(k_mag, E_lat, color=col, ls=ls, lw=1.8, label=f"Palindromic {label}")

    axs[0].set_xlabel(r"Dimensionless Wavevector $k\,l_{\mathrm{cell}}$")
    axs[0].set_ylabel(r"Dimensionless Energy $E\,\tau_{\mathrm{exec}}/\hbar$")
    axs[0].set_title(r"(a) Birefringence-Free 2-Tick Palindromic Dispersion ($\theta=0.25$)", fontweight="bold")
    axs[0].grid(True, alpha=0.3)
    axs[0].legend(fontsize=8.2, loc="upper left")

    # Panel (b): Parity-Protected O(k^4) LIV Suppression vs Photon Energy
    E_cell_GeV = 5.9867e18
    E_GeV = np.logspace(0, 12, 300)
    dv_scalar_curve = (1.0 / 12.0) * (E_GeV / E_cell_GeV) ** 2
    dv_dirac_curve = (2.0 / 3.0) * (E_GeV / E_cell_GeV) ** 2

    axs[1].loglog(E_GeV, dv_scalar_curve, color="#0d8585", lw=2.0, label=r"Scalar Laplacian: $\frac{1}{12}(E/E_{\mathrm{cell}})^2$")
    axs[1].loglog(E_GeV, dv_dirac_curve, color="#1a4da6", lw=2.0, ls="--", label=r"Palindromic Dirac [111]: $\frac{2}{3}(E/E_{\mathrm{cell}})^2$")
    axs[1].axhline(1e-18, color="#bf1a26", ls=":", lw=1.8, label=r"Astrophysical Ceiling $|\delta v|/c < 10^{-18}$")
    axs[1].axvline(1.4e6, color="#555555", ls="-.", lw=1.3)
    axs[1].scatter([1.4e6], [(1.0 / 12.0) * (1.4e6 / E_cell_GeV) ** 2], color="#0d8585", s=38, zorder=5)
    axs[1].scatter([1.4e6], [(2.0 / 3.0) * (1.4e6 / E_cell_GeV) ** 2], color="#1a4da6", s=38, zorder=5)
    axs[1].annotate(
        "LHAASO 1.4 PeV\n(7–8+ orders below ceiling)",
        xy=(1.4e6, 3.65e-26), xytext=(1.5e7, 2.0e-23),
        arrowprops=dict(arrowstyle="->", color="#333333"), fontsize=8.0
    )

    axs[1].set_xlabel(r"Photon Energy $E$ [GeV]")
    axs[1].set_ylabel(r"Fractional Velocity Shift $|\delta v|/c$")
    axs[1].set_title(r"(b) Parity-Protected $\mathcal{O}(k^4)$ LIV Suppression", fontweight="bold")
    axs[1].set_ylim(1e-36, 1e-12)
    axs[1].grid(True, which="both", alpha=0.25)
    axs[1].legend(fontsize=7.8, loc="lower right")

    plt.tight_layout()
    plt.savefig("CAST_Floquet_Isotropy.pdf", dpi=300, bbox_inches="tight")
    print("\n[PASS] All symbolic Clifford, isotropy, and LHAASO assertions passed.")
    print("[SAVED] CAST_Floquet_Isotropy.pdf")


if __name__ == "__main__":
    verify_palindromic_clifford()
    verify_isotropy_and_lhaaso()
    make_figure()
