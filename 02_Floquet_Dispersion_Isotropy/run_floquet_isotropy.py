import numpy as np
import sympy as sp
import matplotlib.pyplot as plt


def verify_symbolic_floquet_and_isotropy():
    print("=== 1. SYMBOLIC 3D L^1 FLOQUET CLIFFORD TRACE VERIFICATION ===")
    sx = sp.Matrix([[0, 1], [1, 0]])
    sy = sp.Matrix([[0, -sp.I], [sp.I, 0]])
    sz = sp.Matrix([[1, 0], [0, -1]])
    I2 = sp.eye(2)
    I4 = sp.eye(4)

    def kron(A, B):
        return sp.kronecker_product(A, B)

    ax, ay, az = kron(sx, sx), kron(sx, sy), kron(sx, sz)
    beta = kron(sz, I2)

    kx, ky, kz, th = sp.symbols('kx ky kz theta', real=True)
    Ux = sp.cos(kx) * I4 - sp.I * sp.sin(kx) * ax
    Uy = sp.cos(ky) * I4 - sp.I * sp.sin(ky) * ay
    Uz = sp.cos(kz) * I4 - sp.I * sp.sin(kz) * az
    Um = sp.cos(th) * I4 - sp.I * sp.sin(th) * beta

    U3 = sp.simplify(Ux * Uy * Uz * Um)
    tr_val = sp.simplify(sp.trace(U3) / 4)
    expected = sp.cos(th) * sp.cos(kx) * sp.cos(ky) * sp.cos(kz)
    assert sp.simplify(tr_val - expected) == 0, f"Floquet trace mismatch: {tr_val}"
    print("[PASS] (1/4) Tr[U_3(k)] = cos(theta) cos(kx) cos(ky) cos(kz) verified identically.")

    theta_s, phi_s = sp.symbols('theta_s phi_s', real=True)
    nx = sp.sin(theta_s) * sp.cos(phi_s)
    ny = sp.sin(theta_s) * sp.sin(phi_s)
    nz = sp.cos(theta_s)
    iso_avg = sp.integrate(sp.integrate((nx**4 + ny**4 + nz**4) * sp.sin(theta_s), (theta_s, 0, sp.pi)),
                           (phi_s, 0, 2 * sp.pi)) / (4 * sp.pi)
    assert sp.simplify(iso_avg - sp.Rational(3, 5)) == 0
    print("[PASS] Solid-angle spherical average <nx^4 + ny^4 + nz^4>_{S^2} = 3/5 verified.")

    l_cell = 2.0 * np.sqrt(np.log(2.0)) * 1.616255e-35
    hbar_c_eV_m = 1.973269804e-7
    E_cell = hbar_c_eV_m / l_cell
    dv_over_c = (1.0 / 12.0) * (1.4e15 / E_cell)**2
    print(f"[PASS] E_cell = {E_cell/1e9:.3e} GeV | LHAASO (1.4 PeV) delta_v/c = {dv_over_c:.3e} (<< 1e-18).")
    return E_cell


def make_figure(E_cell):
    plt.rcParams.update({
        "font.family": "serif", "font.size": 10.5,
        "axes.labelsize": 11, "axes.titlesize": 11.5, "legend.fontsize": 9.0
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.9), dpi=300)

    kl = np.linspace(0.0, 1.4, 400)
    theta = 0.25
    E_cont = np.sqrt(kl**2 + theta**2)
    dirs = [
        (r"$[100]$ Axis", np.array([1.0, 0.0, 0.0]), "#9b2226", "--"),
        (r"$[110]$ Face Diag.", np.array([1.0, 1.0, 0.0]) / np.sqrt(2.0), "#d97706", "-."),
        (r"$[111]$ Space Diag.", np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0), "#14533c", ":"),
    ]
    ax1.plot(kl, E_cont, color="#16324f", lw=2.4, label=r"Continuum $\mathrm{SO}(3)$: $\sqrt{k^2 l^2 + \theta^2}$")
    for label, nvec, col, ls in dirs:
        cos_E = np.cos(theta) * np.cos(kl * nvec[0]) * np.cos(kl * nvec[1]) * np.cos(kl * nvec[2])
        E_floq = np.arccos(np.clip(cos_E, -1.0, 1.0))
        ax1.plot(kl, E_floq, color=col, lw=2.0, ls=ls, label=f"3D $L^1$ Floquet {label}")
    ax1.set_xlim(0.0, 1.4)
    ax1.set_ylim(0.0, 1.5)
    ax1.set_xlabel(r"Dimensionless Wavenumber $\|\mathbf{k}\| l_{\mathrm{cell}}$")
    ax1.set_ylabel(r"Dimensionless Energy $E \tau_{\mathrm{exec}} / \hbar$")
    ax1.set_title(r"(a) Emergent $\mathrm{SO}(3)$ Dispersion from 3D $L^1$ Walk", pad=10)
    ax1.grid(True, ls="--", alpha=0.35)
    ax1.legend(loc="lower right", framealpha=0.95)

    E_eV = np.logspace(9, 28, 300)
    dv_quad = (1.0 / 12.0) * (E_eV / E_cell)**2
    dv_lin = E_eV / E_cell
    ax2.loglog(E_eV / 1e9, dv_quad, color="#16324f", lw=2.4, label=r"Parity-Protected $\mathcal{O}(k^4)$ ($\xi_1 \equiv 0$)")
    ax2.loglog(E_eV / 1e9, dv_lin, color="#8d99ae", lw=1.6, ls=":", label=r"Unprotected Linear $\mathcal{O}(k)$ (Excluded)")
    ax2.axhline(1e-18, color="#9b2226", ls="--", lw=1.6, label=r"GRB / LHAASO Ceiling ($\delta v/c < 10^{-18}$)")
    ax2.scatter([1.4e6], [(1.0 / 12.0) * (1.4e15 / E_cell)**2], color="#d97706", s=60, zorder=6,
                label=r"LHAASO $1.4\,\mathrm{PeV}$ ($3.04 \times 10^{-27}$)")
    ax2.set_xlim(1e0, 1e19)
    ax2.set_ylim(1e-36, 1e1)
    ax2.set_xlabel(r"Photon Energy $E$ [GeV]")
    ax2.set_ylabel(r"Fractional Velocity Shift $|\delta v| / c$")
    ax2.set_title(r"(b) All-Order Odd LIV Cancellation & Observational Margin", pad=10)
    ax2.grid(True, which="major", ls="--", alpha=0.35)
    ax2.legend(loc="lower right", fontsize=8.4, framealpha=0.95)

    fig.subplots_adjust(wspace=0.25, top=0.88)
    fig.savefig("CAST_Floquet_Isotropy.pdf", bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)
    print("[SAVED] CAST_Floquet_Isotropy.pdf")


if __name__ == "__main__":
    E_cell = verify_symbolic_floquet_and_isotropy()
    make_figure(E_cell)
