# Piecewise Linear Signal Fitting

A single line averages over changes in slope. This project fits a mixture of four lines, assigning each observation a time-dependent weight so that the model can follow local trends through noisy transitions.

![Synthetic signal, mixture weights, objective and gradient norm](figures/fit-results.svg)

This is a portfolio reconstruction of the signal-fitting task from [Optimization and Algorithms at Instituto Superior Técnico](https://fenix.tecnico.ulisboa.pt/disciplinas/OA22/2024-2025/1-semestre/ver-post/welcome). The original group source was unavailable in the archives and Fénix. This repository contains a new implementation of the stated mathematical model.

## Method

The prediction is a weighted sum of four affine functions. Softmax gates vary with time, and the last gate is fixed to remove redundant parameters. The solver uses an analytical Jacobian, stable softmax evaluation, diagonal scaling, and adaptive damping. An update is accepted when it reduces the squared residual.

## Results

On the included seeded synthetic example, the mixture reduced in-sample RMSE from **2.307** for a single line to **0.190**. It reached the 5,000-iteration limit with a gradient norm of approximately 0.00036. On the course check and task datasets, the mixture reached RMSE **2.541** and **1.908** respectively. These are fit errors on the observations used for training. The objective is nonconvex, and results can depend on the initial parameters.

Panel A shows the observations and fit, panel B shows the gate weights, and panels C and D report the objective and gradient norm. Both the [PDF figure](figures/fit-results.pdf) and [metrics](figures/results.json) are available.

## Reproduce

```sh
python -m pip install -r requirements.txt
python fit_signal.py
```

To use course data obtained separately, run `python fit_signal.py --mat path/to/lm_dataset_task.mat --output figures/course`. The MAT file must contain the vectors `x`, `y`, `s`, `r`, `u` and `v`.

[Generated example data](figures/synthetic-data.npz) contains the noisy observations and the initial parameters.
