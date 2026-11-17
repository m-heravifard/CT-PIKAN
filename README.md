# CS-PIKAN: Curvilinear Separable Physics-Informed Kolmogorov–Arnold Networks

JAX implementation accompanying the paper

> M. E. Heravifard, K. Hejranfar, *CS-PIKAN: Curvilinear Separable Physics-Informed Kolmogorov–Arnold Networks with Autograd-Based Metric Evaluation and Certified Error Bounds for PDEs on Complex Domains.*

It contains the new solver **CS-PIKAN**, a JAX port of the point-wise baseline **CT-PIKAN** ([arXiv:2608.06660](https://arxiv.org/abs/2608.06660); original PyTorch code in this repository), the finite-difference reference solvers, and the scripts that produce every table and figure of the paper.

## The method in one paragraph

A smooth map `Φ: (ξ, η) → (x, y)` takes the unit square onto the curvilinear domain. All metric quantities (Jacobian, metric tensor, `√g`, and the derivatives entering the Laplace–Beltrami operator) are obtained by **automatic differentiation of the map**, so no metric term is derived by hand. CS-PIKAN represents the pulled-back solution as a **rank-R sum of products of one-dimensional KANs**, one per computational coordinate, with a **Fourier** first layer for periodic (closed) coordinates and **Chebyshev** layers otherwise. Boundary and initial data are imposed **exactly** (separable envelope plus a transfinite Boolean-sum lift), so the loss is a single **√g-weighted residual** on a stratified tensor grid. The training loss is an unbiased estimate of the squared residual norm, which enters **computable a-posteriori error bounds** (Theorems 1–2 of the paper).

## Installation

```bash
pip install -r requirements.txt          # CPU
# or, for NVIDIA GPUs:  pip install "jax[cuda12]" optax scipy matplotlib
```

Tested with Python 3.12, JAX 0.12, optax 0.2.8, NumPy 2.5, SciPy 1.18, Matplotlib 3.11.

## Quick start

```bash
python example_annulus.py
```

This solves `-Δu = f` on an annulus in about one minute on one CPU core. It prints the certified error bound and saves `example_annulus.png`. To solve on your own geometry, write a differentiable map `(ξ, η) → (x, y)` in `jax.numpy` and pass it to `Problem` (see `geometry.py` for examples, including a map built only from sampled boundary points).

## Repository layout

| File | Content |
|---|---|
| `geometry.py` | The seven coordinate maps, autograd metrics, and the body-fitted finite-difference Laplace–Beltrami / Crank–Nicolson reference solvers |
| `models.py` | `CSPIKAN` (separable curvilinear KAN), `CTPIKAN` (point-wise baseline), `Problem`, training loop |
| `cases.py` | The nine benchmark problems, exact solutions, reference solutions, error measures, Poincaré constant and certified bounds |
| `run_case.py` | Train one case/method/seed and save errors, timing, bound and fields to `results/` |
| `gen_refs.py` | Fine/coarse finite-difference references (Richardson extrapolation) |
| `poincare_check.py` | Compares the certified Poincaré constant with the sharp FD eigenvalue |
| `timing.py`, `fd_cost.py` | Contention-free timing; finite-difference cost versus accuracy |
| `make_figs.py`, `make_ext.py`, `make_figures.py` | All figures of the paper (`python make_figures.py`) |
| `tests/test_fd.py` | Second-order verification of the FD scheme by manufactured solutions |
| `tests/test_cs.py` | Checks the separable operator assembly against point-wise autograd |
| `run_all.sh` | Reproduces every result of the paper |
| `results/*.json` | Summaries of the runs reported in the paper (errors, timings, bounds) |

## Benchmarks (`run_case.py CASE METHOD`)

| CASE | Problem |
|---|---|
| `adv_cart`, `adv_polar2`, `adv_polar8`, `adv_wavy` | Advection on Cartesian, polar-sector (β = 2, 8) and wavy domains |
| `poi_annulus`, `poi_tfi` | Poisson on an annulus and on a domain known only through sampled boundary points |
| `heat_channel`, `heat_star_g`, `heat_star_s` | Heat conduction on a wavy channel and a star-shaped domain (two initial conditions) |

METHOD: `cs` (CS-PIKAN), `cs_mlp` (MLP factors), `ct` (CT-PIKAN baseline), and the ablations `cs_cheb`, `cs_soft`, `cs_unif`, `ctmlp`, `direct`.

## Reproducing the paper

```bash
bash run_all.sh
```

This takes roughly 10–12 hours on one CPU core, most of it in the point-wise CT-PIKAN baseline; a GPU shortens this considerably. Reported timings were measured with one CPU thread per process (set in `run_all.sh`). Runs whose results already exist are skipped; use `--force` to re-run.

## Citation

```bibtex
@article{heravifard_cspikan,
  author  = {Heravifard, Mohammad E. and Hejranfar, Kazem},
  title   = {{CS-PIKAN}: Curvilinear Separable Physics-Informed {Kolmogorov--Arnold} Networks with Autograd-Based Metric Evaluation and Certified Error Bounds for {PDEs} on Complex Domains},
  year    = {2026}
}
```
