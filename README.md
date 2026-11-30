# Piecewise Linear Signal Fitting

I worked on this task for Optimization and Algorithms at Instituto Superior Técnico. The goal was to recover changes in slope from noisy measurements by fitting a mixture of four lines. In this portfolio reconstruction, my Levenberg–Marquardt solver reduced in-sample RMSE from **2.307 to 0.190** on the seeded synthetic example.

![Synthetic signal, mixture weights, objective and gradient norm](figures/fit-results.svg)

This is a portfolio reconstruction of the signal-fitting task from [Optimization and Algorithms at Instituto Superior Técnico](https://fenix.tecnico.ulisboa.pt/disciplinas/OA22/2024-2025/1-semestre/ver-post/welcome). The original group source was unavailable in the archives and Fénix. I rebuilt the solver from the stated mathematical model for this portfolio.

## Method

The prediction is a weighted sum of four affine functions. Softmax gates vary with time, and the last gate is fixed to remove redundant parameters. I implemented an analytical Jacobian, stable softmax evaluation, diagonal scaling, and adaptive damping. An update is accepted when it reduces the squared residual.

## Results

I skipped Jacobian construction on trial steps that only need predictions, and reused the final Jacobian for reporting. On the seeded example, the median solver time over five runs fell from **0.362 s to 0.305 s** on my verification machine. The fitted parameters and complete objective history were identical.

On the included seeded synthetic example, the mixture reduced in-sample RMSE from **2.307** for a single line to **0.190**. It reached the 5,000-iteration limit with a gradient norm of approximately 0.00036. On the course check and task datasets, the mixture reached RMSE **2.541** and **1.908** respectively. These are fit errors on the observations used for training. The objective is nonconvex, and results can depend on the initial parameters.

Panel A shows the observations and fit, panel B shows the gate weights, and panels C and D report the objective and gradient norm. Both the [PDF figure](figures/fit-results.pdf) and [metrics](figures/results.json) are available.

## Reproduce

```sh
python -m pip install -r requirements.txt
python fit_signal.py
```

To use course data obtained separately, run `python fit_signal.py --mat path/to/lm_dataset_task.mat --output figures/course`. The MAT file must contain the vectors `x`, `y`, `s`, `r`, `u` and `v`.

I added an optional `--starts 6` search that includes a time-ordered piecewise regression initialization and seeded perturbations. On the course check dataset, the lowest in-sample RMSE fell from **2.541 to 2.081**. The course task dataset remained at **1.908** to three decimal places. I keep one start as the default for a direct recreation of the original initialization.

[Course check fit and convergence](figures/course-check-multistart.pdf) · [Metrics](figures/course-check-multistart.json)

[Generated example data](figures/synthetic-data.npz) contains the noisy observations and the initial parameters.
