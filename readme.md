# Runge-Kutta Optimisers: A Comparison of Preconditioned RK4, AdamW, and Muon on MNIST

This project studies neural network optimisation from an ODE perspective on MNIST. The main idea is that standard gradient descent is also a numerical solver. In particular, vanilla gradient descent and SGD can be viewed as the **forward Euler** discretisation of gradient flow,

$$
\dot{\theta}(t) = - \nabla L(\theta(t)).
$$

I came a paper titled ``` Learning by Solving Differential Equations``` ([Paper link](https://arxiv.org/pdf/2505.13397)) in a blog by ji-ha kim [(blog_link)](https://jiha-kim.github.io/posts/optimizers-and-odes/) where
the authors tackle the question of whether higher-order ODE solvers can be used to improve deep learning optimization by tracking gradient flow much better than standard gradient descent. i.e. What happens when we replace the simplest solver with a higher-order one?

To explore that question, this repository compares **AdamW**, **Muon+AdamW**, and **preconditioned RK4** on a 3-layer MLP trained on MNIST. In this notebook, I focused on the comparison between regualar optimisers (like AdamW or Muon+AdamW) and **RK4 with AdaGrad-like preconditioning**, with separate small-batch and large-batch RK regimes. The paper contains more test than what is in this repository but their code isnt public.

## Overview

The paper frames training as numerical integration of gradient flow and argues that higher-order ODE solvers can follow that flow more accurately than Euler. SGD is the simplest explicit one-step method, while RK4 evaluates the gradient field at multiple intermediate points before taking an update.

The preconditioned gradient flow considered in the paper is

$$
\dot{\theta}(t) = - A(\theta(t)) g(\theta(t)),
$$

where

$$
g(\theta) = \nabla L(\theta).
$$

The paper shows that along the exact solutions of this flow,

$$
\frac{dL(\theta(t))}{dt} = - \| g(\theta(t)) \|_A^2,
$$

so the loss still decreases as long as the preconditioner $A(\theta)$ is symmetric positive definite.

The AdaGrad-style accumulation is based on

$$
G_n = \sum_{l=1}^{n} g(\theta_l) g(\theta_l)^T.
$$

Classical AdaGrad uses

$$
A_n(\theta) = \left( \epsilon + \operatorname{diag} G_n \right)^{-1/2},
$$

but the paper proposes the modified preconditioner

$$
A_n'(\theta) = \left( 1 + \operatorname{diag} G_n \right)^{-1/2},
$$

which is the version used here. The motivation is largely geometric: preconditioning smooths the local metric seen by the gradient flow, scales the eigenvalue appropraitely and clean up near-linear dependance.

I did **not** implement DALR / DALR-rescaled adaptive learning rates in this project. The focus here is narrower: isolate the effect of **higher-order integration plus preconditioning** (with batch-size comparisons), then compare it against strong practical baselines.

## Main Visuals

<p align="center">
  <img src="images/test_accuracy_vs_epoch.png" width="48%" />
  <img src="images/test_accuracy_vs_wallclock_time.png" width="48%" />
</p>

<p align="center">
  <img src="images/train_loss_vs_epoch.png" width="48%" />
  <img src = images\update_norm_vs_epoch.png
   width="48%">
</p>


## Optimisation Diagnostics

<p align="center">
  <img src="images/gradient_norm_vs_epoch.png" width="48%" />
  <img src="images/update_norm_vs_epoch.png" width="48%" />
</p>

<p align="center">
  <img src="images/parameter_norm_vs_epoch.png" width="48%" />
  <img src="images/RK_preconditioner_scale_vs_epoch.png" width="48%" />
</p>


## Experimental Setup

The model is a 3-layer MLP with hidden sizes $128, 128, 128$, trained on MNIST.

The optimisers are:

| Optimiser | Notes |
|---|---|
| `adamw` | Standard AdamW baseline |
| `muon_adamw` | Muon on 2D matrix-like parameters, AdamW on the rest |
| `rk_smallbatch` | RK4 with modified AdaGrad-style preconditioning, batch size 128 |
| `rk_largebatch` | Same RK4 method, but with a very large batch size, batch size 1024 |

The point of splitting RK4 into small-batch and large-batch settings is that the paper highlights a  change: RK methods can look good in small-batch settings, but in large-batch training they can suffer a generalisation gap unless extra techniques helps stabilise them.

## Results Summary

The table below reports the aggregate results across the experiment seeds.

| Optimiser | Mean best test acc | Std best test acc | Mean final test acc | Mean final train loss | Mean epoch time (s) | Mean total time (s) |
|---|---:|---:|---:|---:|---:|---:|
| Muon+AdamW | 0.9842 | 0.0004 | 0.9829 | 0.0002 | 14.75 | 221.25 |
| AdamW | 0.9788 | 0.0004 | 0.9762 | 0.0183 | 13.53 | 203.02 |
| RK4 small batch | 0.9582 | 0.0010 | 0.9582 | 0.1374 | 17.20 | 257.97 |
| RK4 large batch | 0.7910 | 0.0200 | 0.7910 | 0.9115 | 10.99 | 164.89 |

 Muon+AdamW is the strongest optimiser in this notebook, reaching the best test accuracy while remaining very stable across seeds. AdamW remains an excellent baseline and is only slightly behind. Preconditioned RK4 is clearly more sensitive to batch regime: the small-batch version is workable and reaches the mid-$95\%$ range, while the large-batch version underperforms badly.

## Interpreting the Batch Size Effect

The most important negative result in this project is the large-batch RK curve.

The figure below makes that visible.

<p align="center">
  <img src="images/test_accuracy_vs_epoch.png" width="60%" />
</p>

The **green curve** (`rk_largebatch`) improves slowly and never reaches the performance of the other optimisers. This is exactly the kind of failure mode the paper discusses. In the large-batch regime, stochasticity is reduced, the dynamics become more deterministic, and any mismatch between the numerical solver and the optimisation geometry becomes more exposed. A higher-order explicit solver like RK4 may still track the local gradient flow more accurately than Euler, but that  does not guarantee good generalisation.

The wall-clock plot also matters here. Large-batch RK4 is not only worse in final accuracy; it is also not competitive enough in wall-clock efficiency to offset that loss in quality.

## Why This ODE View Matters


Modern optimisers are often introduced as purely optimisation heuristics, but they can also be understood as numerical methods for differential equations. SGD is forward Euler. Momentum introduces temporal averaging into that discretisation. AdaGrad, RMSProp, and Adam change the geometry through diagonal scaling or exponential statistics. RK methods push in a different direction: they try to integrate the underlying flow more faithfully by evaluating the vector field multiple times per step.

## What Worked Well

Muon+AdamW was the strongest modern baseline in this study, both in accuracy and consistency. AdamW remained a very strong reference point. The RK4 implementation with modified AdaGrad-style preconditioning was also sufficient to reproduce the main qualitative batch-size story from the paper: **small-batch RK is much healthier than large-batch RK**.

The diagnostic plots also turned out to be valuable. The preconditioner scale plot shows that the small-batch RK regime adapts more aggressively over time, while the large-batch regime stays much closer to scale $1$, suggesting weaker effective correction.

## Limitations and Small Mistakes

First, I did not explore the paper’s **DALR** adaptive learning rate mechanism, even though it is one of the paper’s strongest extensions. Would probably do it in the future, I just didnt have enough time to understand it (cant implement what I dont understand). Second, the model is intentionally small and restricted to MNIST, so the conclusions should be taken as a controlled optimisation study rather than a broad benchmark. Third, the RK implementation uses a diagonal preconditioner only; 

There were also a couple of implementation issues during development, mostly around autograd contexts and in-place parameter updates inside the RK step. Those were fixed, custom multi-stage optimisers are easier to get subtly wrong than standard first-order training loops.

## Repository Structure

```text
RK4_mnist_optimizers/
├── images/
├── result_summary/
├── RK4_and_optimizers.ipynb
└── README.md
```
Files
- ```RK4_and_optimizers.ipynb``` contains the full experiment.
- ```result_summary/mnist_optimizer_summary.csv``` contains per-seed summaries.
- ```result_summary/mnist_optimizer_aggregate.csv``` contains optimiser-level aggregates.
- ```images/``` contains the plots used in this README.
Reference

Paper: Learning by Solving Differential Equations. Link ([Paper](https://arxiv.org/pdf/2505.13397))

This project is a practical MNIST-scale implementation inspired by that paper’s view of optimisation as ODE solving, with emphasis on preconditioned RK4 and the role of batch size.