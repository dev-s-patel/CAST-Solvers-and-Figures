# Emergent Spacetime Continuum, Relativistic Kinematics, and Horizon Thermodynamics from Reversible Cellular Networks: Verification Suite

[![Zenodo Concept DOI](https://img.shields.io/badge/Zenodo%20Concept%20DOI-10.5281%2Fzenodo.CAST__CONCEPT__DOI-blue)](https://doi.org/10.5281/zenodo.CAST_CONCEPT_DOI)
[![Zenodo Software](https://img.shields.io/badge/Zenodo%20Software-10.5281%2Fzenodo.CAST__SOFTWARE__DOI-007ec6)](https://doi.org/10.5281/zenodo.CAST_SOFTWARE_DOI)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0003--1557--244X-a6ce39)](https://orcid.org/0009-0003-1557-244X)
[![Python](https://img.shields.io/badge/Python-3.8%2B-3776ab)](https://www.python.org/)

Numerical solvers, symbolic Clifford-algebra verifiers, 3D Margolus cellular automaton engines, 4D $O(4)/2T$ Wolff cluster Monte Carlo simulations, and publication figure scripts accompanying:

> Dev S. Patel, *Emergent Spacetime Continuum, Relativistic Kinematics, and Horizon Thermodynamics from Reversible Cellular Networks*, Zenodo Preprint (2026). DOI: `10.5281/zenodo.CAST_CONCEPT_DOI`.

---

## 1. Theoretical & Phenomenological Overview

This repository verifies the microscopic cellular spacetime architecture in which continuous semi-Riemannian geometry, birefringence-free relativistic kinematics, Jacobson horizon gravity, and infrared $O(4)$ chiral-frame stiffness emerge from a reversible discrete substrate at the Cauchy–Crofton regularizer scale $l_{\mathrm{cell}} = \sqrt{6\ln 2}\,l_P \approx 3.2961 \times 10^{-35}\,\mathrm{m}$ ($E_{\mathrm{cell}} \approx 5.9867 \times 10^{18}\,\mathrm{GeV}$):

* **Two-Factor Skew-Product Ergodicity:** Combines a strictly nearest-neighbor ($r=1$) tridiagonal Rule 90/150 Linear Hybrid Cellular Automaton (LHCA) boundary clock ($T_{\partial\mathcal{L}} \sim C_P$, maximal period $P_{\max} = 2^M - 1$, $T_{\mathrm{rec}} \approx 10^{1.023 \times 10^{122}}\,\mathrm{s}$) with a bijective, Hamming-weight-conserving, parity-commuting 3D $2\times 2\times 2$ Margolus billiard-ball rule exhibiting bulk chaos ($\lambda_{\mathrm{bulk}} \in [0.4337, 0.9882]\,\mathrm{tick}^{-1}$).
* **Exact 256-State Sublattice Parity Involution:** Exhaustively verifies $N_{\mathrm{even}}(\mathbb{U}_{\mathcal{B}}(c)) \equiv N_{\mathrm{even}}(c) + \mathrm{wt}(c) \pmod 2$ across all 256 block states, establishing a gapless Period-2 quotient cycle ($\tilde{\mathbb{T}} = \sigma_x$) at arbitrary bulk filling $\rho$ for odd $N_{\mathrm{tot}}$, reconciled with Bennett–Landauer entropy monotonicity under reversible SWAP-to-reservoir resets.
* **Birefringence-Free 2-Tick Palindromic Strang Dirac QCA:** Symbolically verifies that all 11 grade-2, grade-3, and grade-4 Clifford commutators vanish identically in $\hat{U}_{\mathrm{sym}}^{(2)}(\mathbf{k})$, yielding exact eigenstate dispersion $\cos(2E\tau_{\mathrm{exec}}/\hbar) = \cos(2\theta)\prod_{j=1}^3 \cos(2k_j l_{\mathrm{cell}})$ with zero linear $\mathcal{O}(l_{\mathrm{cell}})$ chiral birefringence and parity-protected $\mathcal{O}(l_{\mathrm{cell}}^2)$ LHAASO bounds.
* **4D $O(4)$ / 24-Cell ($2T$) $W(F_4)$ Restoration:** Non-perturbative 4D Wolff cluster Monte Carlo simulations ($L \in \{6, 8, 10, 12, 16\}$) confirming statistical agreement of the helicity modulus $\Upsilon(\beta_{\mathrm{lat}})$ between continuous $O(4)$ and exact $W(F_4)$-closed $2T \subset SU(2)$ spins across $\beta_{\mathrm{lat}} \in [0.600, 0.650]$, unifying $O(4)$ chiral-frame restoration with 4D FCHC lattice-gas hydrodynamic isotropy.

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
└── 03_4D_O4_Wolff_Helicity/
    ├── run_4d_o4_wolff.py
    └── CAST_4D_O4_Wolff_Helicity.pdf
```

---

## 3. Key Quantitative Verification Benchmarks

* **Factor 1 — 16-Bit Local Tridiagonal Rule 90/150 LHCA (Rule 150 at $\{1, 3, 5\}$):**
  * Maximal period: $P_{\max} = 65{,}535$ ($\det T = 1 \pmod 2$)
  * Golomb balance: $32{,}768$ ones / $32{,}767$ zeros
  * Autocorrelation error: $\max |R(\tau) + 1/P_{\max}| = 0.000 \times 10^0$
  * 16-bin Haar uniformity deviation: $1.4 \times 10^{-5}$ ($< 0.02\%$)
* **Factor 2 — 3D Margolus LUT & Derrida Spreading ($L = 24$, 12 trials, 60 ticks):**
  * Bijectivity, Hamming conservation, $O_h$ isotropy, $[\mathbb{U}_{\mathcal{B}}, \mathcal{P}_{\mathcal{B}}] = 0$, and Lemma 3.1 (256/256 states): **PASS**
  * Theorem 3.3 chaotic global Period-2 parity ($L=8$, $\rho \approx 0.30$, odd $N_{\mathrm{tot}}$): `[1, 0, 1, 0, 1, 0, 1, 0, 1, 0]` (**PASS**)
  * Bulk Lyapunov exponents: $\lambda_{\mathrm{bulk}}(\rho) = 0.4337$ ($\rho=0.05$) to $0.9882\,\mathrm{tick}^{-1}$ ($\rho=0.20$), saturating to $2\rho(1-\rho)$
* **2-Tick Palindromic Strang Dirac Walk & LHAASO $1.4\,\mathrm{PeV}$ Bounds ($E_{\mathrm{cell}} = 5.9867 \times 10^{18}\,\mathrm{GeV}$):**
  * All 11 grade-2/3/4 Clifford commutators: **IDENTICALLY ZERO**
  * Max eigenstate deviation from $\cos(2E\tau_{\mathrm{exec}}/\hbar)$: $1.110 \times 10^{-16}$ (zero linear birefringence)
  * Solid-angle isotropy average $\langle \sum n_j^4 \rangle_{\mathbb{S}^2} = 3/5$ (exact)
  * LHAASO $1.4\,\mathrm{PeV}$ velocity anisotropy: $|\delta v/c|_{\mathrm{scalar}} = 4.557 \times 10^{-27}$, $|\delta v/c|_{\mathrm{Dirac}[111]} = 3.646 \times 10^{-26}$
* **4D $O(4)$ vs. 24-Cell $2T$ Wolff Cluster Monte Carlo ($L \in \{6, 8, 10, 12, 16\}$):**
  * Critical coupling: $\beta_c \approx 0.608$ (consistent with Lüscher–Weisz $4\mathrm{D}$ $O(4)$)
  * Continuum scaling window: statistically indistinguishable $\Upsilon(\beta_{\mathrm{lat}})$ on $\beta_{\mathrm{lat}} \in [0.600, 0.650]$; discrete-subgroup freezing at $\beta_{\mathrm{lat}} \ge 0.680$

---

## 4. Quick Reproduction Commands

Requires Python 3.8+ with `numpy`, `sympy`, and `matplotlib`.

```bash
# 1. Local Tridiagonal LHCA, Exact 256-State Parity Involution & 3D Margolus Derrida Mixing
cd 01_Ergodic_2FA_Mixing
python3 run_ergodic_2fa.py

# 2. Symbolic 2-Tick Palindromic Strang Walk, Solid-Angle Isotropy & LHAASO Bounds
cd ../02_Floquet_Dispersion_Isotropy
python3 run_floquet_isotropy.py

# 3. 4D O(4) vs. 24-Cell (2T) Wolff Cluster Monte Carlo Helicity Modulus
cd ../03_4D_O4_Wolff_Helicity
python3 run_4d_o4_wolff.py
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
  doi       = {10.5281/zenodo.CAST_CONCEPT_DOI},
  url       = {[https://doi.org/10.5281/zenodo.CAST_CONCEPT_DOI](https://doi.org/10.5281/zenodo.CAST_CONCEPT_DOI)}
}
```