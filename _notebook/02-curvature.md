---
number: "02"
key: curvature
topic: Optimization
title: When does a gradient stop being trustworthy?
finding: A descent direction can lead uphill at the chosen step length.
reading: Second-order expansion in weight space
reading_path: /2025/09/12/理解二阶曲率3-权重-二阶泰勒展开/
takeaway: The error in a gradient prediction depends on how the slope changes along the actual step.
---

For *L(x) = 0.01x + ½kx²*, the slope at zero is always 0.01. Moving left by a distance *h* gives a first-order prediction of *−0.01h*. Substituting *x = −h* into the loss gives the exact change.

> ΔL = −0.01h + ½kh²

Take *h = 0.1*. The slope predicts a decrease of 0.001. At *k = 0* the prediction is exact. At *k = 0.2* the two terms cancel. At *k = 1* the quadratic term adds 0.005, so the loss **increases by 0.004**.

For a twice continuously differentiable loss, integrate the directional derivative along *d* and subtract the initial slope. The remainder is a weighted integral of the directional curvature along the entire step.

> L(θ + d) − L(θ) − gᵀd = ∫₀¹ (1 − t) dᵀH(θ + td)d dt

Here *g* is the gradient at θ and *H* is the Hessian. In the quadratic example the curvature is constant, so halving the step length divides the prediction error by four. For a general loss the Hessian can vary along the path, and its value at the start alone cannot guarantee that reduction.
