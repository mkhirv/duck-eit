# Numerical example: reconstruction of a dome in a rubber duck

This code reproduces the numerical example (Section 6) of the manuscript *An adaptive direct
reconstruction method for a linearized problem of electrical impedance tomography* (M. Hirvensalo,
2026), [arXiv:2612.09715](https://arxiv.org/abs/2612.09715). Section, figure, theorem and equation numbers in this repository refer to that
manuscript. The example is the reconstruction of
a conductivity perturbation `eta` (a dome-shaped shell in the head of a rubber duck, a
non-convex Lipschitz domain) with Theorem 2.1, from simulated difference measurements, in two
stages:

1. **Stage 1** reconstructs in the enclosing ball (the unit ball, the duck is normalized to
   it), which needs no prior information; the reconstruction locates the perturbation.
2. **Stage 2** reconstructs in a zoom ball `B_rho(x_c)` with new currents (the embedded
   patterns of the zoom ball) and new measurements. The zoom ball contains the support
   estimate from Stage 1, and its sphere lies as close as possible to the boundary of the duck.

The study is split as an experiment: the **measurement** side knows the true duck and `eta`,
the **reconstruction** side knows only a model of the duck, and they communicate only through
the files in `shared_contents/`, which contain only numbers (the electrode positions, the
currents, the measured voltages, and the reference coefficients of `eta` for comparison).

```
mesh/               the true duck (duck_fine, curved quadratic) and its model (duck_coarse, linear)
util/               Zernike basis, the constants Q (exact, precomputed table), the recursion,
                    the embedded currents, boundary FE tools, and the stability tools
measurement/        the experiment in the true duck (knows eta): perturbation, reference
                    coefficients, FE simulation of the measurements
reconstruction/     the experiment design and the inversion in the model (knows only data):
                    currents, reconstruction, zoom ball, figures
experiments/        noise propagation, a noisy two-stage reconstruction, and a violated
                    support condition (Sections 6.4-6.6)
```

## Requirements

Python 3 with numpy, scipy, scikit-fem and matplotlib (tested with Python 3.15, numpy 2.5,
scipy 1.18, scikit-fem 12.0 and matplotlib 3.11). The meshes are generated with
`mesh/make_duck.py`, which additionally needs gmsh and meshio.

## Before the first run

Data files and images are not version controlled (see `.gitignore`), so the two inputs are
generated first:

```
cd mesh && python3 make_duck.py          # the meshes duck_fine.vtu and duck_coarse.vtu
cd ../util && python3 Q_coefficients.py  # the table Q_table.npz of the constants Q
```

The constants Q are computed exactly in rational arithmetic, which takes a while. The meshes
depend on the version of gmsh, so the numbers may differ slightly from those of the manuscript.

## Running

```
./run_all.sh
```

runs the whole example (about 30 minutes on a laptop) and copies the figures of the manuscript
to `manuscript_figures/`, with the file names used in the manuscript. Every script can also be
run separately from its own directory; the scripts of the two stages take the stage (1 or 2) as
a command line argument, e.g. `python3 measure.py 2`.

| script                                        | output                                                       | manuscript |
|-----------------------------------------------|--------------------------------------------------------------|------------|
| `mesh/plot_meshes.py`                         | `duck_meshes.png`, mean boundary edge lengths                | Figure 6.1 |
| `reconstruction/design_currents.py <stage>`   | `shared_contents/stage<stage>/experiment_setup.npz`          |            |
| `measurement/reference_coefficients.py <stage>` | `shared_contents/stage<stage>/C_eta.npy`                   |            |
| `measurement/measure.py <stage>`              | `shared_contents/stage<stage>/measurements.npz`              |            |
| `reconstruction/reconstruct.py <stage>`       | `reconstruction/Results/stage<stage>/coefficients.npy`       |            |
| `reconstruction/zoom_ball.py`                 | `reconstruction/Results/zoom_ball.npz` (after Stage 1)       | Section 6.2 |
| `reconstruction/plot_currents.py <stage>`     | `reconstruction/Figures/stage<stage>/currents/`              | Figure 6.2 |
| `reconstruction/plot_slice.py <stage>`        | `reconstruction/Figures/stage<stage>/slice.png`              | Figures 6.3, 6.4 |
| `experiments/stability_experiments.py`        | `experiments/Figures/`, `experiments/numerics_summary.txt`   | Sections 6.4-6.6, Figures 6.5-6.7 |

The numbers reported in Section 6 are printed by `zoom_ball.py` (the zoom ball and its
amplification factor), `measure.py` (the degrees of freedom and the electrodes) and
`plot_meshes.py`, and written to `experiments/numerics_summary.txt` (the errors of both stages,
the noise propagation, the cut-offs of the noisy reconstruction and the support violation).

`util/run_test.py` checks the basic tools (the errors should be close to machine precision), and
`util/Q_coefficients.py` regenerates the table `util/Q_table.npz` of the constants Q.

## Notes

- The electrodes are the boundary vertices of the model. Every electrode drives its share
  `I_e = int p phi_e dS` of the embedded current pattern `p` (designed in the model, `phi_e` the
  P1 hat function) uniformly on its patch of the true surface, and measures the point voltage.
- The data are the nonlinear differences `(Lambda(1 + eta) - Lambda(1)) p`, so the
  linearization error is included in all reconstructions.
- In `experiments/`, the input currents are normalized to unit `L^2` norm, and the voltage
  change of every measurement gets Gaussian noise `sigma z` (independent at every electrode)
  with `sigma = delta max_k ||v_k||_{L^2} / |boundary|^{1/2}`, `delta = 1e-3`, where `v_k` is
  the voltage change of the normalized Stage 1 current. All random numbers use fixed seeds.

## License

The code is released under the MIT License, see `LICENSE`.

## Citation

If you use this code, please cite

```bibtex
@misc{Hirvensalo2026,
  author        = {Markus Hirvensalo},
  title         = {An adaptive direct reconstruction method for a linearized problem of
                   electrical impedance tomography},
  year          = {2026},
  eprint        = {2612.09715},
  archivePrefix = {arXiv},
  primaryClass  = {math.NA},
  doi           = {10.48550/arXiv.2612.09715}
}
```
