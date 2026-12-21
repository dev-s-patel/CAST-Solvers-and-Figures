# Emergent Spacetime Continuum, Relativistic Kinematics, and Horizon Thermodynamics: Verification Suite

[![Zenodo Concept DOI](https://img.shields.io/badge/Zenodo%20Concept%20DOI-10.5281%2Fzenodo.22916868-blue)](https://doi.org/10.5281/zenodo.22916868)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0003--1557--244X-A6CE39)](https://orcid.org/0009-0003-1557-244X)
![Python](https://img.shields.io/badge/Python-3.8%2B-blue)

Symbolic `SymPy` proofs, two-factor ergodic cellular automaton solvers, auto-compiled `gcc -O3` C/Python four-dimensional `O(4)` and discrete 24-cell (`2T`) Wolff cluster Monte Carlo engines, and publication figure pipelines accompanying:

> Dev S. Patel, *Emergent Spacetime Continuum, Relativistic Kinematics, and Horizon Thermodynamics from Reversible Cellular Networks*, Zenodo Preprint (2026), [`doi:10.5281/zenodo.22916868`](https://doi.org/10.5281/zenodo.22916868).

---

## Theoretical & Computational Overview

This repository provides end-to-end symbolic and numerical verification for a discrete, number-conserving reversible cellular automaton (NCRCA) spacetime substrate with canonical cellular regularizer scale $l_{\mathrm{cell}} \equiv 2\sqrt{\ln 2}\,l_P \approx 2.6914 \times 10^{-35}\,\mathrm{m}$ ($E_{\mathrm{cell}} \approx 7.332 \times 10^{18}\,\mathrm{GeV}$). It validates: (i) two-factor ergodic non-recurrence combining maximal-length $\mathrm{GF}(2^M)$ boundary automorphisms with 3D parity-symmetric Margolus billiard-ball damage spreading, (ii) exact 3D $L^1$ Floquet Clifford traces, $\mathrm{SO}(3)$ isotropization, and all-order odd LIV cancellation ($\xi_{2n+1} \equiv 0$), and (iii) non-perturbative 4D $O(4)$ and discrete 24-cell ($2T \subset SU(2)$) Wolff cluster helicity-modulus scaling across $\beta_c \approx 0.608$.

---

## Repository Structure

```text
CAST-Solvers-and-Figures/
|-- 01_Ergodic_2FA_Mixing/
|   |-- run_ergodic_2fa.py
|   `-- CAST_Ergodic_2FA.pdf
|-- 02_Floquet_Dispersion_Isotropy/
|   |-- run_floquet_isotropy.py
|   `-- CAST_Floquet_Isotropy.pdf
|-- 03_4D_O4_Wolff_Helicity/
|   |-- run_wolff_4d_o4.py
|   |-- wolff_4d_o4_results.json
|   |-- wolff_4d_24cell_results.json
|   `-- CAST_Wolff_Helicity.pdf
`-- README.md
```

---

## Included Modules & Key Benchmarks

### 1. `01_Ergodic_2FA_Mixing/`
Verifies the two-factor ergodic non-recurrence mechanism:
* **Factor 1 (Galois Boundary Lock):** Exhaustive `GF(2^16)` LFSR period check (`P_max = 65535`), Golomb balance (`32768` ones, `32767` zeros), two-level autocorrelation (`max |R(lag)| = 1.53e-5`), and 8-bit Weyl sliding-window phase equidistribution (max bin deviation `0.0002`).
* **Factor 2 (3D Bulk Chaotic Mixing):** Exhaustive 256-state algebraic verification of the 3D `2 x 2 x 2` Margolus billiard-ball lookup table (bijectivity, bit-number conservation, `O_h` isotropy, and parity commutativity `[U_B, P_B] = 0`), plus `L = 24` Derrida damage-spreading benchmarks across `rho in [0.05, 0.50]` confirming positive bulk Lyapunov exponents `lambda_bulk in [0.4337, 0.9882] tick^-1` and exact saturation to `2*rho*(1 - rho)`.
* **Output:** `CAST_Ergodic_2FA.pdf`.

### 2. `02_Floquet_Dispersion_Isotropy/`
Symbolic and numerical verification of relativistic kinematics and Lorentz invariance recovery:
* Exact `SymPy` proof of the 3D `L^1` sequential Floquet Clifford trace `(1/4) Tr[U_3(k)] = cos(theta) cos(k_x) cos(k_y) cos(k_z)` across all 16 Clifford monomials.
* Exact symbolic `S^2` solid-angle isotropization `<n_x^4 + n_y^4 + n_z^4> = 3/5`.
* Parity-protected quartic LIV velocity shift at LHAASO `1.4 PeV` (`delta_v / c = 3.038e-27 << 1e-18`) for `E_cell = 7.332e18 GeV`.
* **Output:** `CAST_Floquet_Isotropy.pdf`.

### 3. `03_4D_O4_Wolff_Helicity/`
Unified `gcc -O3` C/Python Wolff single-cluster Monte Carlo suite bridging discrete `2T` frame orientations to continuous `O(4)` stiffness:
* **Continuous 4D `O(4)` Scan (`L in {6, 8, 10, 12, 16}`):** Measures jackknife helicity modulus `Upsilon(beta_lat) = F_lat^2` and finite-size scaling crossing `L^2 Upsilon` near `beta_c ≈ 0.608`, converging to `Upsilon(0.720) = 0.1826(17)` at `L = 16`.
* **Discrete 24-Cell (`2T`) Universality Check (`L in {12, 16}`):** Uses exact `W(F_4)` root-hyperplane reflections (24 reflection planes, zero floating-point drift), confirming statistical agreement with `O(4)` across the continuum scaling window `beta_lat in [0.600, 0.650]` (`|z| <= 1.50 sigma` at `L = 16`) and the expected high-`beta` discrete-subgroup freezing crossover for `beta_lat >= 0.680` (`Upsilon_2T(0.720) = 0.2001(14)`, `+7.89 sigma`).
* **Outputs:** `wolff_4d_o4_results.json`, `wolff_4d_24cell_results.json`, `CAST_Wolff_Helicity.pdf`.

---

## Requirements & Reproduction

* Python 3 with `numpy`, `sympy`, and `matplotlib`
* GCC (`gcc` with `-O3 -march=native` support on Linux/WSL)

From the repository root, reproduce all symbolic proofs, numerical benchmarks, and publication figures via:

```bash
cd 01_Ergodic_2FA_Mixing && python3 run_ergodic_2fa.py
cd ../02_Floquet_Dispersion_Isotropy && python3 run_floquet_isotropy.py
cd ../03_4D_O4_Wolff_Helicity && python3 run_wolff_4d_o4.py
```

*(In `03_4D_O4_Wolff_Helicity`, passing `--use-cached-o4` reuses `wolff_4d_o4_results.json` and executes only the discrete `2T` universality check and figure regeneration.)*

---

## Citation

If you use this verification suite or its numerical benchmarks, please cite the accompanying preprint:

```bibtex
@misc{patel2026cast,
  author       = {Patel, Dev S.},
  title        = {Emergent Spacetime Continuum, Relativistic Kinematics, and Horizon Thermodynamics from Reversible Cellular Networks},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.22916868},
  url          = {[https://doi.org/10.5281/zenodo.22916868](https://doi.org/10.5281/zenodo.22916868)}
}
```
