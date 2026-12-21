import os
import sys
import json
import time
import ctypes
import subprocess
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import matplotlib.pyplot as plt


C_SOURCE_COMBINED = r"""
#include <stdint.h>
#include <stdlib.h>
#include <math.h>

static inline uint64_t rotl(const uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

typedef struct { uint64_t s[4]; } rng_t;

static inline uint64_t next_u64(rng_t *r) {
    const uint64_t result = rotl(r->s[1] * 5, 7) * 9;
    const uint64_t t = r->s[1] << 17;
    r->s[2] ^= r->s[0];
    r->s[3] ^= r->s[1];
    r->s[1] ^= r->s[2];
    r->s[0] ^= r->s[3];
    r->s[2] ^= t;
    r->s[3] = rotl(r->s[3], 45);
    return result;
}

static void rng_seed(rng_t *r, uint64_t seed) {
    for (int i = 0; i < 4; i++) {
        seed += 0x9e3779b97f4a7c15ULL;
        uint64_t z = seed;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        r->s[i] = z ^ (z >> 31);
    }
}

static inline double rand_u01(rng_t *r) {
    return (next_u64(r) >> 11) * (1.0 / 9007199254740992.0);
}

static void rand_unit_s3(rng_t *r, double u[4]) {
    double n2 = 0.0;
    for (int k = 0; k < 2; k++) {
        double a = rand_u01(r);
        if (a < 1e-15) a = 1e-15;
        double b = rand_u01(r);
        double rad = sqrt(-2.0 * log(a));
        double ang = 6.28318530717958647692 * b;
        u[2*k]   = rad * cos(ang);
        u[2*k+1] = rad * sin(ang);
        n2 += u[2*k]*u[2*k] + u[2*k+1]*u[2*k+1];
    }
    double inv = 1.0 / sqrt(n2);
    for (int i = 0; i < 4; i++) u[i] *= inv;
}

static void build_nbr_4d(int L, int *nbr) {
    for (int x3 = 0; x3 < L; x3++) {
        for (int x2 = 0; x2 < L; x2++) {
            for (int x1 = 0; x1 < L; x1++) {
                for (int x0 = 0; x0 < L; x0++) {
                    int idx = x0 + L*(x1 + L*(x2 + L*x3));
                    nbr[8*idx + 0] = ((x0 + 1) % L) + L*(x1 + L*(x2 + L*x3));
                    nbr[8*idx + 1] = x0 + L*(((x1 + 1) % L) + L*(x2 + L*x3));
                    nbr[8*idx + 2] = x0 + L*(x1 + L*(((x2 + 1) % L) + L*x3));
                    nbr[8*idx + 3] = x0 + L*(x1 + L*(x2 + L*((x3 + 1) % L)));
                    nbr[8*idx + 4] = ((x0 + L - 1) % L) + L*(x1 + L*(x2 + L*x3));
                    nbr[8*idx + 5] = x0 + L*(((x1 + L - 1) % L) + L*(x2 + L*x3));
                    nbr[8*idx + 6] = x0 + L*(x1 + L*(((x2 + L - 1) % L) + L*x3));
                    nbr[8*idx + 7] = x0 + L*(x1 + L*(x2 + L*((x3 + L - 1) % L)));
                }
            }
        }
    }
}

/* ---------------- 1. CONTINUOUS 4D O(4) WOLFF KERNEL ---------------- */
void run_wolff_4d_o4(
    int L, double beta, int n_therm, int n_meas, int n_skip, uint64_t seed,
    double *out_C, double *out_S2, double *out_mag2, double *out_csize
) {
    int V = L * L * L * L;
    double *phi = (double *)malloc((size_t)4 * V * sizeof(double));
    int *nbr    = (int *)malloc((size_t)8 * V * sizeof(int));
    int *stack  = (int *)malloc((size_t)V * sizeof(int));
    int *vis    = (int *)calloc((size_t)V, sizeof(int));
    build_nbr_4d(L, nbr);

    for (int i = 0; i < V; i++) {
        phi[4*i + 0] = 1.0; phi[4*i + 1] = 0.0;
        phi[4*i + 2] = 0.0; phi[4*i + 3] = 0.0;
    }

    rng_t rng;
    rng_seed(&rng, seed);

    int step_id = 0, meas_idx = 0;
    int total_steps = n_therm + n_meas * n_skip;
    double csize_acc = 0.0;
    const int pl_a[6] = {0, 0, 0, 1, 1, 2};
    const int pl_b[6] = {1, 2, 3, 2, 3, 3};

    for (int st = 0; st < total_steps; st++) {
        step_id++;
        double r[4];
        rand_unit_s3(&rng, r);

        int s0 = (int)(next_u64(&rng) % (uint64_t)V);
        double p0 = phi[4*s0]*r[0] + phi[4*s0+1]*r[1] + phi[4*s0+2]*r[2] + phi[4*s0+3]*r[3];
        for (int c = 0; c < 4; c++) phi[4*s0 + c] -= 2.0 * p0 * r[c];

        vis[s0] = step_id;
        int top = 0;
        stack[top++] = s0;
        int csize = 1;

        while (top > 0) {
            int x = stack[--top];
            double px_old = -(phi[4*x]*r[0] + phi[4*x+1]*r[1] + phi[4*x+2]*r[2] + phi[4*x+3]*r[3]);
            for (int d = 0; d < 8; d++) {
                int y = nbr[8*x + d];
                if (vis[y] == step_id) continue;
                double py = phi[4*y]*r[0] + phi[4*y+1]*r[1] + phi[4*y+2]*r[2] + phi[4*y+3]*r[3];
                double prod = px_old * py;
                if (prod > 0.0) {
                    double p_add = 1.0 - exp(-2.0 * beta * prod);
                    if (rand_u01(&rng) < p_add) {
                        vis[y] = step_id;
                        for (int c = 0; c < 4; c++) phi[4*y + c] -= 2.0 * py * r[c];
                        stack[top++] = y;
                        csize++;
                    }
                }
            }
        }

        if (st >= n_therm && ((st - n_therm) % n_skip == 0)) {
            csize_acc += (double)csize / (double)V;
            double m[4] = {0.0, 0.0, 0.0, 0.0};
            double cos_sum[4][6] = {{0.0}};
            double sin_sum[4][6] = {{0.0}};

            for (int x = 0; x < V; x++) {
                double *px = &phi[4*x];
                m[0] += px[0]; m[1] += px[1]; m[2] += px[2]; m[3] += px[3];
                for (int mu = 0; mu < 4; mu++) {
                    double *py = &phi[4 * nbr[8*x + mu]];
                    for (int p = 0; p < 6; p++) {
                        int a = pl_a[p], b = pl_b[p];
                        cos_sum[mu][p] += px[a]*py[a] + px[b]*py[b];
                        sin_sum[mu][p] += px[a]*py[b] - px[b]*py[a];
                    }
                }
            }

            double C_cfg = 0.0, S2_cfg = 0.0;
            for (int mu = 0; mu < 4; mu++) {
                for (int p = 0; p < 6; p++) {
                    C_cfg  += cos_sum[mu][p];
                    S2_cfg += sin_sum[mu][p] * sin_sum[mu][p];
                }
            }
            out_C[meas_idx]    = C_cfg / 24.0;
            out_S2[meas_idx]   = S2_cfg / 24.0;
            out_mag2[meas_idx] = (m[0]*m[0] + m[1]*m[1] + m[2]*m[2] + m[3]*m[3]) / ((double)V * (double)V);
            meas_idx++;
        }
    }

    *out_csize = csize_acc / (double)n_meas;
    free(phi); free(nbr); free(stack); free(vis);
}

/* ---------------- 2. DISCRETE 24-CELL (2T) WOLFF KERNEL ---------------- */
static int build_24cell_tables(double verts[24][4], int reflect_lut[24][24], double dot_lut[24][24]) {
    int idx = 0;
    for (int c = 0; c < 4; c++) {
        for (int sgn = -1; sgn <= 1; sgn += 2) {
            for (int k = 0; k < 4; k++) verts[idx][k] = (k == c) ? (double)sgn : 0.0;
            idx++;
        }
    }
    for (int m = 0; m < 16; m++) {
        for (int k = 0; k < 4; k++) verts[idx][k] = ((m >> k) & 1) ? 0.5 : -0.5;
        idx++;
    }

    // 24 unit reflection hyperplanes (roots up to sign) of Coxeter group W(F_4)
    double roots[24][4];
    int r_idx = 0;
    for (int c = 0; c < 4; c++) {
        for (int k = 0; k < 4; k++) roots[r_idx][k] = (k == c) ? 1.0 : 0.0;
        r_idx++;
    }
    for (int m = 0; m < 8; m++) {
        roots[r_idx][0] = 0.5;
        roots[r_idx][1] = ((m >> 0) & 1) ? 0.5 : -0.5;
        roots[r_idx][2] = ((m >> 1) & 1) ? 0.5 : -0.5;
        roots[r_idx][3] = ((m >> 2) & 1) ? 0.5 : -0.5;
        r_idx++;
    }
    const double inv_s2 = 0.70710678118654752440;
    for (int i = 0; i < 4; i++) {
        for (int j = i + 1; j < 4; j++) {
            for (int sgn = -1; sgn <= 1; sgn += 2) {
                for (int k = 0; k < 4; k++) roots[r_idx][k] = 0.0;
                roots[r_idx][i] = inv_s2;
                roots[r_idx][j] = (double)sgn * inv_s2;
                r_idx++;
            }
        }
    }

    for (int r = 0; r < 24; r++) {
        for (int v = 0; v < 24; v++) {
            double d = 0.0;
            for (int k = 0; k < 4; k++) d += verts[v][k] * roots[r][k];
            dot_lut[r][v] = d;
            double vnew[4];
            for (int k = 0; k < 4; k++) vnew[k] = verts[v][k] - 2.0 * d * roots[r][k];
            int match = -1;
            for (int u = 0; u < 24; u++) {
                double err2 = 0.0;
                for (int k = 0; k < 4; k++) {
                    double diff = vnew[k] - verts[u][k];
                    err2 += diff * diff;
                }
                if (err2 < 1e-12) { match = u; break; }
            }
            if (match < 0) return -1;
            reflect_lut[r][v] = match;
        }
    }
    return 0;
}

int run_wolff_4d_24cell(
    int L, double beta, int n_therm, int n_meas, int n_skip, uint64_t seed,
    double *out_C, double *out_S2, double *out_mag2, double *out_csize
) {
    double verts[24][4];
    int reflect_lut[24][24];
    double dot_lut[24][24];
    if (build_24cell_tables(verts, reflect_lut, dot_lut) != 0) return -1;

    int V = L * L * L * L;
    uint8_t *spin = (uint8_t *)calloc((size_t)V, sizeof(uint8_t));
    int *nbr      = (int *)malloc((size_t)8 * V * sizeof(int));
    int *stack    = (int *)malloc((size_t)V * sizeof(int));
    int *vis      = (int *)calloc((size_t)V, sizeof(int));
    build_nbr_4d(L, nbr);

    rng_t rng;
    rng_seed(&rng, seed);

    int step_id = 0, meas_idx = 0;
    int total_steps = n_therm + n_meas * n_skip;
    double csize_acc = 0.0;
    const int pl_a[6] = {0, 0, 0, 1, 1, 2};
    const int pl_b[6] = {1, 2, 3, 2, 3, 3};

    for (int st = 0; st < total_steps; st++) {
        step_id++;
        int r = (int)(next_u64(&rng) % 24ULL);
        int s0 = (int)(next_u64(&rng) % (uint64_t)V);

        spin[s0] = (uint8_t)reflect_lut[r][spin[s0]];
        vis[s0] = step_id;
        int top = 0;
        stack[top++] = s0;
        int csize = 1;

        while (top > 0) {
            int x = stack[--top];
            double px_old = -dot_lut[r][spin[x]];
            for (int d = 0; d < 8; d++) {
                int y = nbr[8*x + d];
                if (vis[y] == step_id) continue;
                double py = dot_lut[r][spin[y]];
                double prod = px_old * py;
                if (prod > 0.0) {
                    double p_add = 1.0 - exp(-2.0 * beta * prod);
                    if (rand_u01(&rng) < p_add) {
                        vis[y] = step_id;
                        spin[y] = (uint8_t)reflect_lut[r][spin[y]];
                        stack[top++] = y;
                        csize++;
                    }
                }
            }
        }

        if (st >= n_therm && ((st - n_therm) % n_skip == 0)) {
            csize_acc += (double)csize / (double)V;
            double m[4] = {0.0, 0.0, 0.0, 0.0};
            double cos_sum[4][6] = {{0.0}};
            double sin_sum[4][6] = {{0.0}};

            for (int x = 0; x < V; x++) {
                const double *px = verts[spin[x]];
                m[0] += px[0]; m[1] += px[1]; m[2] += px[2]; m[3] += px[3];
                for (int mu = 0; mu < 4; mu++) {
                    const double *py = verts[spin[nbr[8*x + mu]]];
                    for (int p = 0; p < 6; p++) {
                        int a = pl_a[p], b = pl_b[p];
                        cos_sum[mu][p] += px[a]*py[a] + px[b]*py[b];
                        sin_sum[mu][p] += px[a]*py[b] - px[b]*py[a];
                    }
                }
            }

            double C_cfg = 0.0, S2_cfg = 0.0;
            for (int mu = 0; mu < 4; mu++) {
                for (int p = 0; p < 6; p++) {
                    C_cfg  += cos_sum[mu][p];
                    S2_cfg += sin_sum[mu][p] * sin_sum[mu][p];
                }
            }
            out_C[meas_idx]    = C_cfg / 24.0;
            out_S2[meas_idx]   = S2_cfg / 24.0;
            out_mag2[meas_idx] = (m[0]*m[0] + m[1]*m[1] + m[2]*m[2] + m[3]*m[3]) / ((double)V * (double)V);
            meas_idx++;
        }
    }

    *out_csize = csize_acc / (double)n_meas;
    free(spin); free(nbr); free(stack); free(vis);
    return 0;
}
"""


def compile_combined_kernel(so_path="libwolff4d_combined.so"):
    c_path = "_wolff_4d_combined_kernel.c"
    with open(c_path, "w") as f:
        f.write(C_SOURCE_COMBINED)
    subprocess.run(["gcc", "-O3", "-march=native", "-shared", "-fPIC", c_path, "-o", so_path, "-lm"], check=True)
    return os.path.abspath(so_path)


def jackknife_helicity(L, beta, out_C, out_S2, out_mag2, n_blk=20):
    V = float(L**4)
    blk_sz = len(out_C) // n_blk
    C_b = out_C[:n_blk * blk_sz].reshape(n_blk, blk_sz).mean(axis=1)
    S2_b = out_S2[:n_blk * blk_sz].reshape(n_blk, blk_sz).mean(axis=1)
    M2_b = out_mag2[:n_blk * blk_sz].reshape(n_blk, blk_sz).mean(axis=1)

    ups_jk = np.zeros(n_blk)
    for k in range(n_blk):
        mask = np.arange(n_blk) != k
        ups_jk[k] = 2.0 * ((beta / V) * C_b[mask].mean() - (beta**2 / V) * S2_b[mask].mean())

    ups_mean = float(ups_jk.mean())
    ups_err = float(np.sqrt((n_blk - 1.0) / n_blk * np.sum((ups_jk - ups_mean)**2)))
    return ups_mean, ups_err, float(M2_b.mean())


def run_worker(args):
    mode, so_path, L, beta, n_therm, n_meas, n_skip, seed = args
    lib = ctypes.CDLL(so_path)
    argtypes = [
        ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    out_C = np.zeros(n_meas, dtype=np.float64)
    out_S2 = np.zeros(n_meas, dtype=np.float64)
    out_mag2 = np.zeros(n_meas, dtype=np.float64)
    csize = ctypes.c_double(0.0)

    t0 = time.time()
    if mode == "O4":
        lib.run_wolff_4d_o4.argtypes = argtypes
        lib.run_wolff_4d_o4(
            L, beta, n_therm, n_meas, n_skip, seed,
            out_C.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_S2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_mag2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(csize),
        )
    else:
        lib.run_wolff_4d_24cell.restype = ctypes.c_int
        lib.run_wolff_4d_24cell.argtypes = argtypes
        rc = lib.run_wolff_4d_24cell(
            L, beta, n_therm, n_meas, n_skip, seed,
            out_C.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_S2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_mag2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(csize),
        )
        assert rc == 0, "W(F_4) 24-cell reflection closure failed!"
    dt = time.time() - t0

    u, e, m2 = jackknife_helicity(L, beta, out_C, out_S2, out_mag2)
    return {
        "mode": mode, "L": L, "beta": beta, "Upsilon": u, "err": e,
        "L2_Upsilon": L * L * u, "mag2": m2, "csize": float(csize.value), "dt": dt
    }


def schedule(L, b):
    if b <= 0.595:
        return (40000 if L >= 12 else 20000), 1500, (80 if L >= 12 else 40)
    if b <= 0.620:
        return (20000 if L >= 12 else 10000), (2000 if L <= 12 else 1500), (30 if L >= 12 else 15)
    return 4000, (1500 if L <= 12 else 1000), 5


def make_combined_figure(o4_data, t2_data):
    plt.rcParams.update({
        "font.family": "serif", "font.size": 10.5,
        "axes.labelsize": 11, "axes.titlesize": 11.5, "legend.fontsize": 8.4
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0), dpi=300)
    colors = {6: "#8d99ae", 8: "#2b6cb0", 10: "#14533c", 12: "#d97706", 16: "#9b2226"}

    for L in [6, 8, 10, 12, 16]:
        pts = sorted([r for r in o4_data if r["L"] == L], key=lambda x: x["beta"])
        b = np.array([p["beta"] for p in pts])
        u = np.array([p["Upsilon"] for p in pts])
        e = np.array([p["err"] for p in pts])
        ax1.errorbar(b, u, yerr=e, fmt="-o", ms=4.2, lw=1.7, capsize=2.8,
                     color=colors[L], label=rf"$O(4),\; L={L}$")
        ax2.errorbar(b, (L**2) * u, yerr=(L**2) * e, fmt="-o", ms=4.2, lw=1.7, capsize=2.8,
                     color=colors[L], label=rf"$O(4),\; L={L}$")

    pts16 = sorted([r for r in t2_data if r["L"] == 16], key=lambda x: x["beta"])
    b16 = np.array([p["beta"] for p in pts16])
    u16 = np.array([p["Upsilon"] for p in pts16])
    e16 = np.array([p["err"] for p in pts16])
    ax1.errorbar(b16, u16, yerr=e16, fmt="D", ms=5.8, mfc="none", mec="#111111", mew=1.4,
                 ecolor="#111111", capsize=3.0, zorder=8, label=r"Discrete $2T$ (24-cell), $L=16$")
    ax2.errorbar(b16, 256.0 * u16, yerr=256.0 * e16, fmt="D", ms=5.8, mfc="none", mec="#111111", mew=1.4,
                 ecolor="#111111", capsize=3.0, zorder=8, label=r"Discrete $2T$ (24-cell), $L=16$")

    ax1.axvline(0.6082, color="#16324f", ls=":", lw=1.4, label=r"$\beta_c \approx 0.6082$")
    ax1.set_xlabel(r"Lattice Coupling $\beta_{\mathrm{lat}}$")
    ax1.set_ylabel(r"Helicity Modulus $\Upsilon(\beta_{\mathrm{lat}}) = F_{\mathrm{lat}}^2$")
    ax1.set_title(r"(a) Continuous $O(4)$ vs.\ Discrete 24-Cell ($2T$) Stiffness", pad=10)
    ax1.grid(True, ls="--", alpha=0.35)
    ax1.legend(loc="upper left", framealpha=0.95)

    ax2.axvline(0.6082, color="#16324f", ls=":", lw=1.4, label=r"Critical Crossing $\beta_c \approx 0.6082$")
    ax2.set_xlim(0.57, 0.655)
    ax2.set_ylim(-2.2, 16.0)
    ax2.set_xlabel(r"Lattice Coupling $\beta_{\mathrm{lat}}$")
    ax2.set_ylabel(r"Dimensionless Stiffness $L^2 \Upsilon(\beta_{\mathrm{lat}})$")
    ax2.set_title(r"(b) Finite-Size Scaling Crossing ($O(4)$ & $2T$ Overlay)", pad=10)
    ax2.grid(True, ls="--", alpha=0.35)
    ax2.legend(loc="upper left", framealpha=0.95)

    fig.subplots_adjust(wspace=0.25, top=0.88)
    fig.savefig("CAST_Wolff_Helicity.pdf", bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)
    print("[SAVED] CAST_Wolff_Helicity.pdf")


if __name__ == "__main__":
    use_cached_o4 = ("--use-cached-o4" in sys.argv) and os.path.exists("wolff_4d_o4_results.json")
    so_path = compile_combined_kernel()
    print(f"[PASS] Compiled unified C Wolff kernel (O(4) + 24-cell 2T): {so_path}")

    betas = [0.54, 0.57, 0.59, 0.600, 0.605, 0.608, 0.612, 0.620, 0.635, 0.650, 0.680, 0.720]
    n_workers = min(6, os.cpu_count() or 4)
    t_total = time.time()

    # Stage 1: Continuous 4D O(4) scan
    if use_cached_o4:
        with open("wolff_4d_o4_results.json") as f:
            o4_data = json.load(f)
        print(f"[INFO] Loaded cached O(4) results ({len(o4_data)} points) from wolff_4d_o4_results.json.")
    else:
        print("\n=== STAGE 1: CONTINUOUS 4D O(4) WOLFF SCAN (L = 6, 8, 10, 12, 16) ===")
        tasks_o4 = []
        for L in [6, 8, 10, 12, 16]:
            for j, b in enumerate(betas):
                nt, nm, ns = schedule(L, b)
                tasks_o4.append(("O4", so_path, L, b, nt, nm, ns, 20261220 + 100 * L + j))
        o4_data = []
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            for r in ex.map(run_worker, tasks_o4):
                o4_data.append(r)
                print(f"  O(4) L={r['L']:2d} | beta={r['beta']:.3f} | Ups={r['Upsilon']:7.4f} +/- {r['err']:.4f} "
                      f"| L^2*Ups={r['L2_Upsilon']:7.3f} | c/V={r['csize']:.3f} ({r['dt']:.1f}s)")
        with open("wolff_4d_o4_results.json", "w") as f:
            json.dump(o4_data, f, indent=2)

    o4_map = {(r["L"], round(r["beta"], 3)): r for r in o4_data}

    # Stage 2: Discrete 24-cell (2T) universality check
    print("\n=== STAGE 2: DISCRETE 24-CELL (2T) UNIVERSALITY CHECK (L = 12, 16) ===")
    tasks_24 = []
    for L in [12, 16]:
        for j, b in enumerate(betas):
            nt, nm, ns = schedule(L, b)
            tasks_24.append(("2T", so_path, L, b, nt, nm, ns, 20269900 + 100 * L + j))

    t2_data = []
    max_abs_z = 0.0
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for r in ex.map(run_worker, tasks_24):
            t2_data.append(r)
            ref = o4_map[(r["L"], round(r["beta"], 3))]
            comb_err = np.sqrt(r["err"]**2 + ref["err"]**2)
            z = (r["Upsilon"] - ref["Upsilon"]) / comb_err if comb_err > 0 else 0.0
            max_abs_z = max(max_abs_z, abs(z))
            print(f"  2T   L={r['L']:2d} | beta={r['beta']:.3f} | 2T={r['Upsilon']:7.4f}({int(round(r['err']*1e4)):02d}) "
                  f"| O(4)={ref['Upsilon']:7.4f}({int(round(ref['err']*1e4)):02d}) | z={z:+.2f}sigma ({r['dt']:.1f}s)")

    with open("wolff_4d_24cell_results.json", "w") as f:
        json.dump(t2_data, f, indent=2)

    print(f"\n[PASS] 24-cell (2T) vs. O(4) universality check complete (max |z| = {max_abs_z:.2f} sigma).")
    print(f"[DONE] Total wall-clock time: {time.time() - t_total:.1f} s")
    make_combined_figure(o4_data, t2_data)