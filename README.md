# Emergent Spacetime Continuum, Relativistic Kinematics, and Horizon Thermodynamics from Reversible Cellular Networks: Verification Suite

[![Zenodo Concept DOI](https://img.shields.io/badge/Zenodo%20Concept%20DOI-10.5281%2Fzenodo.22916868-blue)](https://doi.org/10.5281/zenodo.22916868)
[![Zenodo Software DOI](https://img.shields.io/badge/Zenodo%20Software%20DOI-10.5281%2Fzenodo.25476593-blue)](https://doi.org/10.5281/zenodo.25476593)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0003--1557--244X-a6ce39)](https://orcid.org/0009-0003-1557-244X)
[![Python](https://img.shields.io/badge/Python-3.8%2B-3776ab)](https://www.python.org/)

Numerical solvers, symbolic Clifford-algebra and horizon-thermodynamics verifiers, 3D Margolus and 4D FCHC lattice-gas engines, 4D $`O(4)/2T`$ Wolff cluster Monte Carlo simulations, a strictly deterministic reversible 4D $`2T`$ Creutz-demon cellular automaton, and publication figure scripts accompanying:

> Dev S. Patel, *Emergent Spacetime Continuum, Relativistic Kinematics, and Horizon Thermodynamics from Reversible Cellular Networks*, Zenodo Preprint (2026). DOI: `10.5281/zenodo.22916868`.

---

## 1. Theoretical & Phenomenological Overview

This repository verifies the microscopic cellular spacetime architecture in which continuous semi-Riemannian geometry, birefringence-free relativistic kinematics, stationary and dynamically sheared Jacobson horizon gravity, and infrared $`O(4)`$ chiral-frame stiffness emerge from a strictly local, reversible discrete substrate at the Cauchy–Crofton regularizer scale $`l_{\mathrm{cell}} = \sqrt{6\ln 2}\,l_P \approx 3.2961 \times 10^{-35}\,\mathrm{m}`$ ($`E_{\mathrm{cell}} \approx 5.9867 \times 10^{18}\,\mathrm{GeV}`$):

* **Two-Factor Skew-Product Ergodicity (`01_`):** Combines a strictly nearest-neighbor ($`r = 1`$) tridiagonal Rule 90/150 Linear Hybrid Cellular Automaton (LHCA) boundary clock ($`T_{\partial\mathcal{L}} \sim C_P`$, maximal period $`P_{\max} = 2^M - 1`$, $`T_{\mathrm{rec}} \approx 10^{1.023 \times 10^{122}}\,\mathrm{s}`$) with a bijective, Hamming-weight-conserving, parity-commuting 3D $`2 \times 2 \times 2`$ Margolus billiard-ball rule exhibiting bulk chaos ($`\lambda_{\mathrm{bulk}} \in [0.4337, 0.9882]\,\mathrm{tick}^{-1}`$).
* **Exact 256-State Sublattice Parity Involution (`01_`):** Exhaustively verifies $`N_{\mathrm{even}}(\mathbb{U}_{\mathcal{B}}(c)) \equiv N_{\mathrm{even}}(c) + \mathrm{wt}(c) \pmod 2`$ across all 256 block states, establishing a gapless Period-2 quotient cycle ($`\tilde{\mathbb{T}} = \sigma_x`$) at arbitrary bulk filling $`\rho`$ for odd $`N_{\mathrm{tot}}`$, reconciled with Bennett–Landauer entropy monotonicity under reversible SWAP-to-reservoir resets.
* **Birefringence-Free 2-Tick Palindromic Strang Dirac QCA (`02_`):** Symbolically verifies that all 11 grade-2, grade-3, and grade-4 Clifford commutators vanish identically in $`\hat{U}_{\mathrm{sym}}^{(2)}(\mathbf{k})`$, yielding exact eigenstate dispersion $`\cos(2E\tau_{\mathrm{exec}}/\hbar) = \cos(2\theta)\prod_{j=1}^3 \cos(2k_j l_{\mathrm{cell}})`$ with zero linear $`\mathcal{O}(l_{\mathrm{cell}})`$ chiral birefringence and parity-protected $`\mathcal{O}(l_{\mathrm{cell}}^2)`$ LHAASO bounds.
* **4D $`O(4)`$ / 24-Cell ($`2T`$) $`W(F_4)`$ Restoration (`03_`):** Non-perturbative 4D Wolff cluster Monte Carlo simulations ($`L \in \{6, 8, 10, 12, 16\}`$) confirming statistical agreement of the helicity modulus $`\Upsilon(\beta_{\mathrm{lat}})`$ between continuous $`O(4)`$ and exact $`W(F_4)`$-closed $`2T \subset SU(2)`$ spins across $`\beta_{\mathrm{lat}} \in [0.600, 0.650]`$.
* **4D FCHC ($`D_4`$) Hydrodynamics & Dynamic Sheared Horizon KSS Saturation (`04_`):** Verifies exact fourth-rank tensor isotropy ($`E^{(4)}_{ijkl} = 4(\delta_{ij}\delta_{kl} + \delta_{ik}\delta_{jl} + \delta_{il}\delta_{jk})`$), the exact non-overrelaxed head-on shear eigenvalue $`\lambda_4(\rho)`$ yielding $`\eta_{\mathrm{bulk}}/s_{\mathrm{bulk}} > \hbar/(4\pi k_B)`$ across all $`\rho \in (0,1)`$, and exact KSS saturation $`\eta_{\mathrm{hor}}/s_{\mathcal{H}} = \hbar/(4\pi k_B)`$ for dynamically sheared Rindler horizons.
* **Unweighted-CA No-Go & Deterministic Reversible 4D $`2T`$ Creutz-Demon CA (`05_`):** Demonstrates that unweighted Hamming-weight-conserving Margolus evolution gives $`\beta_{\mathrm{lat}}^{\mathrm{eff}} = 0`$, then resolves it via a strictly deterministic, bit-for-bit reversible 4D $`2T`$ Creutz-demon automaton (zero RNG) using 48-root $`W(F_4)`$ involutions that reproduces exact Boltzmann demon statistics and lands directly inside $`\beta_{\mathrm{lat}} \in [0.600, 0.650]`$. (Generating the infrared scale hierarchy naturally and supplying a gauge-fermion UV completion belong to the continuum EFT companion analysis, `doi:10.5281/zenodo.24825563`.)

---

## 2. Repository Directory Structure

```text
CAST-Solvers-and-Figures/
├── 01_Ergodic_2FA_Mixing/
│   ├── run_ergodic_2fa.py
│   └── CAST_Ergodic_2FA.pdf
├── 02_Floquet_Dispersion_Isotropy/
│   ├── run_floquet_isotropy.py
│   └── CAST_Floquet_Isotropy.pdf
├── 03_4D_O4_Wolff_Helicity/
│   ├── run_wolff_4d_o4.py
│   └── CAST_4D_O4_Wolff_Helicity.pdf
├── 04_FCHC_Hydro_and_Horizon/
│   ├── run_fchc_hydro_and_horizon.py
│   └── CAST_FCHC_Hydro_Horizon.png
└── 05_Creutz_24Cell_CA/
    ├── run_creutz_24cell_ca.py
    └── CAST_Creutz_24Cell_CA.png
```

---

## 3. Key Quantitative Verification Benchmarks

* **Factor 1 — 16-Bit Local Tridiagonal Rule 90/150 LHCA (Rule 150 at $`\{1, 3, 5\}`$):**
  * Maximal period: $`P_{\max} = 65{,}535`$ ($`\det T = 1 \pmod 2`$)
  * Golomb balance: $`32{,}768`$ ones / $`32{,}767`$ zeros
  * Autocorrelation error: $`\max |R(\tau) + 1/P_{\max}| = 0.000 \times 10^0`$
  * 16-bin Haar uniformity deviation: $`1.4 \times 10^{-5}`$ ($`< 0.02\%`$)
* **Factor 2 — 3D Margolus LUT & Derrida Spreading ($`L = 24`$, 12 trials, 60 ticks):**
  * Bijectivity, Hamming conservation, $`O_h`$ isotropy, $`[\mathbb{U}_{\mathcal{B}}, \mathcal{P}_{\mathcal{B}}] = 0`$, and sublattice parity identity (Lemma 3.1, 256/256 states): **PASS**
  * Theorem 3.3 chaotic global Period-2 parity ($`L = 8`$, $`\rho \approx 0.30`$, odd $`N_{\mathrm{tot}}`$): `[1, 0, 1, 0, 1, 0, 1, 0, 1, 0]` (**PASS**)
  * Bulk Lyapunov exponents: $`\lambda_{\mathrm{bulk}}(\rho) = 0.4337`$ ($`\rho = 0.05`$) to $`0.9882\,\mathrm{tick}^{-1}`$ ($`\rho = 0.20`$), saturating to $`2\rho(1 - \rho)`$
* **2-Tick Palindromic Strang Dirac Walk & LHAASO $`1.4\,\mathrm{PeV}`$ Bounds ($`E_{\mathrm{cell}} = 5.9867 \times 10^{18}\,\mathrm{GeV}`$):**
  * All 11 grade-2/3/4 Clifford commutators: **IDENTICALLY ZERO**
  * Max eigenstate deviation from $`\cos(2E\tau_{\mathrm{exec}}/\hbar)`$: $`1.110 \times 10^{-16}`$ (zero linear birefringence)
  * Solid-angle isotropy average $`\langle \sum n_j^4 \rangle_{\mathbb{S}^2} = 3/5`$ (exact)
  * LHAASO $`1.4\,\mathrm{PeV}`$ velocity anisotropy: $`|\delta v/c|_{\mathrm{scalar}} = 4.557 \times 10^{-27}`$, $`|\delta v/c|_{\mathrm{Dirac}[111]} = 3.646 \times 10^{-26}`$
* **4D $`O(4)`$ vs. 24-Cell $`2T`$ Wolff Cluster Monte Carlo ($`L \in \{6, 8, 10, 12, 16\}`$):**
  * Critical coupling: $`\beta_c \approx 0.608`$ (consistent with Lüscher–Weisz 4D $`O(4)`$)
  * Continuum scaling window: statistically indistinguishable $`\Upsilon(\beta_{\mathrm{lat}})`$ on $`\beta_{\mathrm{lat}} \in [0.600, 0.650]`$; discrete-subgroup freezing at $`\beta_{\mathrm{lat}} \ge 0.680`$
* **Dynamic Sheared Horizon Thermodynamics & 4D FCHC ($`D_4`$) Hydrodynamics (`04_`):**
  * Horizon entropy density & viscosity (SymPy exact): $`s_{\mathcal{H}} = c^3 k_B / (4 G_N \hbar)`$, $`\eta_{\mathrm{hor}} = c^3 / (16\pi G_N)`$ $`\implies`$ $`\eta_{\mathrm{hor}}/s_{\mathcal{H}} = \hbar/(4\pi k_B)`$ (**EXACT KSS SATURATION**)
  * FCHC tensor isotropy: $`E^{(2)}_{ij} = 12\delta_{ij}`$ and $`E^{(4)}_{ijkl} = 4(\delta_{ij}\delta_{kl} + \delta_{ik}\delta_{jl} + \delta_{il}\delta_{jk})`$ (max err $`0.0 \times 10^0`$)
  * Exact head-on $`\lambda_4(\rho)`$ verified against microstate enumeration to $`< 10^{-7}`$
  * Bulk 3D-projected viscosity-to-entropy ratio ($`\rho \in (0, 1)`$):
    * $`\rho = 0.10`$: $`\lambda_4 = 0.21513`$, $`\nu_{\mathrm{lat}} = 1.38277`$, $`\eta/s = 0.42536\,\hbar/k_B`$ ($`5.35 \times \mathrm{KSS}`$)
    * $`\rho = 0.25`$: $`\lambda_4 = 0.56727`$, $`\nu_{\mathrm{lat}} = 0.42094`$, $`\eta/s = 0.18714\,\hbar/k_B`$ ($`2.35 \times \mathrm{KSS}`$)
    * $`\rho = 0.50`$: $`\lambda_4 = 0.90914`$, $`\nu_{\mathrm{lat}} = 0.19998`$, $`\eta/s = 0.14426\,\hbar/k_B`$ ($`1.81 \times \mathrm{KSS}`$)
    * $`\rho = 0.75`$: $`\lambda_4 = 0.56727`$, $`\nu_{\mathrm{lat}} = 0.42094`$, $`\eta/s = 0.56142\,\hbar/k_B`$ ($`7.05 \times \mathrm{KSS}`$)
  * Global minimum bulk $`\eta_{\mathrm{bulk}}/s_{\mathrm{bulk}} = 0.13412\,\hbar/k_B`$ ($`1.69 \times \mathrm{KSS}`$) at $`\rho = 0.425`$ (**PASS**: strictly above KSS across all $`\rho \in (0, 1)`$)
* **Unweighted Margolus No-Go & Deterministic Reversible 4D $`2T`$ Creutz-Demon CA (`05_`, $`L = 8`$, Zero RNG):**
  * Unweighted 3D Margolus $`\to 2T`$ no-go: $`\langle \phi_x \cdot \phi_y \rangle = +0.01248 \pm 0.00366`$ (consistent with $`0 \implies \beta_{\mathrm{lat}}^{\mathrm{eff}} = 0`$)
  * Deterministic Creutz-demon runs (all **PASS** exact bit-for-bit reversibility & energy conservation):

  | Init (mode, $`D_0`$) | Conserved $`u_{\mathrm{tot}}`$ | Measured $`\beta_{\mathrm{lat}}`$ | Helicity $`\Upsilon`$ | Rev. & $`H_{\mathrm{tot}}`$ |
  | :---: | :---: | :---: | :---: | :---: |
  | `(1, 0)` | `-1.656` | $`0.8835 \pm 0.0006`$ | $`0.5293 \pm 0.0003`$ | PASS |
  | `(1, 1)` | `-1.156` | $`0.8177 \pm 0.0005`$ | $`0.3849 \pm 0.0007`$ | PASS |
  | `(1, 2)` | `-0.656` | $`0.7512 \pm 0.0005`$ | $`0.2585 \pm 0.0008`$ | PASS |
  | `(1, 3)` | `-0.156` | $`0.6888 \pm 0.0003`$ | $`0.1467 \pm 0.0007`$ | PASS |
  | **`(1, 4)`** | **`+0.344`** | **$`0.6334 \pm 0.0006`$** | **$`0.0545 \pm 0.0007`$** | **PASS** |
  | `(2, 0)` | `+0.817` | $`0.5736 \pm 0.0003`$ | $`-0.0005 \pm 0.0009`$ | PASS |
  | `(2, 1)` | `+1.317` | $`0.4793 \pm 0.0002`$ | $`-0.0003 \pm 0.0005`$ | PASS |
  | `(2, 2)` | `+1.817` | $`0.4019 \pm 0.0001`$ | $`0.0002 \pm 0.0004`$ | PASS |

---

## 4. Quick Reproduction Commands

Requires Python 3.8+ with `numpy`, `scipy`, `sympy`, and `matplotlib`, plus `gcc -O3` (on Windows, invoke modules using a C extension via WSL, e.g. `wsl python3 run_creutz_24cell_ca.py`).

```bash
# 1. Local Tridiagonal LHCA, Exact 256-State Parity Involution & 3D Margolus Derrida Mixing
cd 01_Ergodic_2FA_Mixing
python3 run_ergodic_2fa.py

# 2. Symbolic 2-Tick Palindromic Strang Walk, Solid-Angle Isotropy & LHAASO Bounds
cd ../02_Floquet_Dispersion_Isotropy
python3 run_floquet_isotropy.py

# 3. 4D O(4) vs. 24-Cell (2T) Wolff Cluster Monte Carlo Helicity Modulus
cd ../03_4D_O4_Wolff_Helicity
python3 run_wolff_4d_o4.py

# 4. Dynamic Sheared Horizon KSS Saturation & 4D FCHC (D4) Viscous Hydrodynamics
cd ../04_FCHC_Hydro_and_Horizon
python3 run_fchc_hydro_and_horizon.py

# 5. Unweighted Margolus No-Go & Deterministic Reversible 4D 2T Creutz-Demon CA (Zero RNG)
cd ../05_Creutz_24Cell_CA
python3 run_creutz_24cell_ca.py   # Windows: wsl python3 run_creutz_24cell_ca.py
```

---

## 5. Citation

```bibtex
@misc{patel2026cast,
  author    = {Patel, Dev S.},
  title     = {{Emergent Spacetime Continuum, Relativistic Kinematics, and Horizon Thermodynamics from Reversible Cellular Networks}},
  year      = {2026},
  month     = {dec},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.22916868},
  url       = {https://doi.org/10.5281/zenodo.22916868}
}
```
