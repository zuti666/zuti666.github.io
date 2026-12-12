---
number: "01"
key: lora
topic: Optimization
title: What exactly does LoRA constrain?
finding: Two factorizations can start at the same weight and take different steps.
reading: SAM and LoRA
reading_path: /2025/05/03/ContinualLearning-6-Rethink-SAM-LoRA/
takeaway: Even when two updates point in different directions, they can produce the same loss.
---

A LoRA adapter adds a matrix *BA* to a frozen weight. If *B* has *r* columns and *A* has *r* rows, the product has rank at most *r*. Its entries can still be arbitrarily large. Even the difference between two such products can have rank *2r* when the dimensions allow it.

**One weight, many factorizations.** Take *w = ba* with loss *½w²*. Let *a = c* and *b = 1/c* for any positive *c*. Every choice gives *w = 1* and a loss derivative of 1 with respect to *w*. By the chain rule, the derivatives with respect to *a* and *b* are now *b* and *a*. One simultaneous gradient step of size η on both factors gives

> w′ = (b − ηa)(a − ηb) = 1 − η(c² + c⁻²) + η²

With η = 0.1, the balanced case *c = 1* gives 0.81. At *c = 2* the new weight is 0.585. At *c = 4* it changes sign, reaching −0.59625.

**What if the two steps have the same length?** Set *B = (1/c, 0)ᵀ*, *A = (c, 0)* and minimize ½‖BA − T‖²<sub>F</sub> with target *T = [[1, −1], [−1, 0]]*. A simultaneous factor step gives

> Δ(BA) = [[0, −η/c²], [−ηc², η²]]

For *c = 2* and *c = ½*, the two updates are transposes of each other. At η = 0.1 both have Frobenius norm 0.401 to three decimal places, yet their cosine similarity is only 0.125. The two final matrices are also transposes. Since the target is symmetric, their squared distances to it agree.

[Hu et al. · Low-Rank Adaptation](https://arxiv.org/abs/2106.09685)
