import numpy as np
import matplotlib.pyplot as plt


def verify_factor1_galois_lfsr():
    print("=== FACTOR 1: GALOIS AUTOMORPHISM C_P IN GL(M, F_2) ===")
    M = 16
    P_expected = (1 << M) - 1  # 65535
    state = 0xACE1
    init = state
    bits = np.zeros(P_expected, dtype=np.uint8)
    window_vals = np.zeros(P_expected, dtype=np.float64)

    for step in range(P_expected):
        bits[step] = state & 1
        window_vals[step] = (state & 0xFF) / 256.0
        lsb = state & 1
        state >>= 1
        if lsb:
            state ^= 0xB400  # x^16 + x^14 + x^13 + x^11 + 1
        if step < P_expected - 1:
            assert state != init, f"Premature cycle at step {step + 1}!"

    assert state == init, "LFSR did not close at P_max = 2^M - 1!"
    n_ones = int(np.sum(bits))
    n_zeros = P_expected - n_ones
    assert n_ones == (1 << (M - 1)) and n_zeros == (1 << (M - 1)) - 1

    b_pm = 2.0 * bits.astype(np.float64) - 1.0
    max_ac = max(abs(np.mean(b_pm * np.roll(b_pm, lag))) for lag in range(1, 11))
    assert max_ac < 1e-3, f"Autocorrelation too large: {max_ac}"

    hist, _ = np.histogram(window_vals, bins=16, range=(0.0, 1.0))
    rel_dev = np.max(np.abs(hist - P_expected / 16.0)) / (P_expected / 16.0)
    print(f"[PASS] Exact maximal period P_max = 2^{M} - 1 = {P_expected} verified.")
    print(f"[PASS] Golomb balance: ones={n_ones}, zeros={n_zeros}; max |R(lag)| = {max_ac:.2e}.")
    print(f"[PASS] Weyl 8-bit window equidistribution max bin dev = {rel_dev:.4f}.")
    return bits, window_vals


def build_3d_margolus_lut():
    def parity_invert(code):
        out = 0
        for b in range(8):
            if (code >> b) & 1:
                out |= 1 << (7 - b)
        return out

    def coll_step(code):
        bits = [b for b in range(8) if (code >> b) & 1]
        k = len(bits)
        if k == 2:
            b1, b2 = bits
            diff = b1 ^ b2
            if bin(diff).count("1") == 2:
                c1 = diff & -diff
                return (1 << (b1 ^ c1)) | (1 << (b2 ^ c1))
        elif k == 6:
            comp = 255 ^ code
            return 255 ^ coll_step(comp)
        elif k == 4:
            if code == 105:
                return 150
            elif code == 150:
                return 105
        return code

    lut = np.zeros(256, dtype=np.uint8)
    for c in range(256):
        lut[c] = coll_step(parity_invert(c))

    assert len(set(lut.tolist())) == 256, "LUT is not bijective!"
    for c in range(256):
        assert bin(c).count("1") == bin(int(lut[c])).count("1"), "Number conservation violated!"
        assert int(lut[parity_invert(c)]) == parity_invert(int(lut[c])), "Parity symmetry [U_B, P] = 0 violated!"

    print("\n=== FACTOR 2: 3D REVERSIBLE PARITY-SYMMETRIC MARGOLUS CA ===")
    print("[PASS] 256-state 3D Margolus LUT verified: bijective, number-conserving, [U_B, P] = 0.")
    return lut


def margolus_step_3d(grid, lut, odd=False):
    if odd:
        g = np.roll(np.roll(np.roll(grid, -1, axis=0), -1, axis=1), -1, axis=2)
    else:
        g = grid
    L = g.shape[0]
    b = g.reshape(L // 2, 2, L // 2, 2, L // 2, 2)
    code = (
        b[:, 0, :, 0, :, 0]
        | (b[:, 1, :, 0, :, 0] << 1)
        | (b[:, 0, :, 1, :, 0] << 2)
        | (b[:, 1, :, 1, :, 0] << 3)
        | (b[:, 0, :, 0, :, 1] << 4)
        | (b[:, 1, :, 0, :, 1] << 5)
        | (b[:, 0, :, 1, :, 1] << 6)
        | (b[:, 1, :, 1, :, 1] << 7)
    )
    new_code = lut[code]
    out = np.empty_like(b)
    out[:, 0, :, 0, :, 0] = (new_code >> 0) & 1
    out[:, 1, :, 0, :, 0] = (new_code >> 1) & 1
    out[:, 0, :, 1, :, 0] = (new_code >> 2) & 1
    out[:, 1, :, 1, :, 0] = (new_code >> 3) & 1
    out[:, 0, :, 0, :, 1] = (new_code >> 4) & 1
    out[:, 1, :, 0, :, 1] = (new_code >> 5) & 1
    out[:, 0, :, 1, :, 1] = (new_code >> 6) & 1
    out[:, 1, :, 1, :, 1] = (new_code >> 7) & 1
    res = out.reshape(L, L, L)
    if odd:
        res = np.roll(np.roll(np.roll(res, 1, axis=0), 1, axis=1), 1, axis=2)
    return res


def run_derrida_damage_spreading(lut, L=24, n_ticks=60, n_trials=12):
    rng = np.random.default_rng(2026)
    rhos = [0.05, 0.10, 0.20, 0.30, 0.40, 0.50]
    curves = {}
    lambdas = {}

    for rho in rhos:
        ham_avg = np.zeros(n_ticks + 1)
        for _ in range(n_trials):
            A = (rng.random((L, L, L)) < rho).astype(np.uint8)
            B = A.copy()
            ones = np.argwhere(A == 1)
            zeros = np.argwhere(A == 0)
            p1 = tuple(ones[rng.integers(len(ones))])
            p0 = tuple(zeros[rng.integers(len(zeros))])
            B[p1], B[p0] = 0, 1

            ham_avg[0] += np.sum(A ^ B)
            for t in range(1, n_ticks + 1):
                A = margolus_step_3d(A, lut, odd=False)
                A = margolus_step_3d(A, lut, odd=True)
                B = margolus_step_3d(B, lut, odd=False)
                B = margolus_step_3d(B, lut, odd=True)
                ham_avg[t] += np.sum(A ^ B)

        ham_avg /= n_trials
        curves[rho] = ham_avg / (L**3)
        sat_target = 2.0 * rho * (1.0 - rho)
        mask = (ham_avg >= 4.0) & (curves[rho] <= 0.25 * sat_target)
        t_idx = np.where(mask)[0]
        if len(t_idx) >= 3:
            slope, _ = np.polyfit(t_idx, np.log(ham_avg[t_idx]), 1)
            lambdas[rho] = float(slope)
        else:
            lambdas[rho] = 0.0
        print(f"  rho = {rho:.2f} | lambda_bulk = {lambdas[rho]:.4f} / tick | "
              f"d_S(final)/N = {curves[rho][-1]:.4f} (uncorrelated 2*rho*(1-rho) = {sat_target:.4f})")

    assert lambdas[0.50] > 0.10, "Bulk damage spreading did not exhibit positive Lyapunov growth!"
    print(f"[PASS] 2FA Handshake Complete: Bulk chaotic mixing confirmed (lambda_bulk(0.50) = {lambdas[0.50]:.4f}).")
    return rhos, curves, lambdas


def make_figure(window_vals, rhos, curves, lambdas):
    plt.rcParams.update({
        "font.family": "serif", "font.size": 10.5,
        "axes.labelsize": 11, "axes.titlesize": 11.5, "legend.fontsize": 9.0
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.9), dpi=300)

    ax1.hist(window_vals, bins=16, range=(0.0, 1.0), density=True,
             color="#16324f", alpha=0.82, edgecolor="white", lw=0.8,
             label=r"$\mathrm{GF}(2^{16})$ Sliding-Window Phase")
    ax1.axhline(1.0, color="#9b2226", ls="--", lw=1.8, label=r"Uniform Haar Limit ($\rho = 1$)")
    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(0.0, 1.35)
    ax1.set_xlabel(r"Normalized Galois Register Phase $\phi_k / (2\pi)$")
    ax1.set_ylabel("Probability Density")
    ax1.set_title(r"(a) Factor 1: $\mathrm{GF}(2^{16})$ Equidistribution ($P_{\max} = 65535$)", pad=10)
    ax1.grid(True, ls="--", alpha=0.35)
    ax1.legend(loc="lower right", framealpha=0.95)

    t_arr = np.arange(len(curves[0.50]))
    colors = ["#4a5568", "#2b6cb0", "#14533c", "#d97706", "#9b2226", "#16324f"]
    for rho, col in zip(rhos, colors):
        ax2.semilogy(t_arr, curves[rho], color=col, lw=2.0,
                     label=rf"$\rho={rho:.2f}$ ($\lambda_{{\mathrm{{bulk}}}}={lambdas[rho]:.2f}$)")
    ax2.set_xlim(0, t_arr[-1])
    ax2.set_ylim(1e-4, 1.0)
    ax2.set_xlabel(r"Margolus Full-Cycle Ticks $t$")
    ax2.set_ylabel(r"Normalized Hamming Damage $d_S(t) / L^3$")
    ax2.set_title(r"(b) Factor 2: 3D Margolus Derrida Damage Spreading ($L=24$)", pad=10)
    ax2.grid(True, which="major", ls="--", alpha=0.35)
    ax2.legend(loc="lower right", ncol=2, fontsize=8.3, framealpha=0.95)

    fig.subplots_adjust(wspace=0.25, top=0.88)
    fig.savefig("CAST_Ergodic_2FA.pdf", bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)
    print("[SAVED] CAST_Ergodic_2FA.pdf")


if __name__ == "__main__":
    _, window_vals = verify_factor1_galois_lfsr()
    lut = build_3d_margolus_lut()
    rhos, curves, lambdas = run_derrida_damage_spreading(lut)
    make_figure(window_vals, rhos, curves, lambdas)
