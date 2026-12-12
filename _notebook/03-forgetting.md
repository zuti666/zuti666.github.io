---
number: "03"
key: forgetting
topic: Continual learning
title: Where does forgetting actually happen?
finding: One new class can change a prediction while every old logit stays fixed.
reading: Introduction to continual learning
reading_path: /2024/01/10/ContinualLearning-1-Introduction/
takeaway: A drop in old-class accuracy alone cannot establish that the model lost its earlier features.
---

An image scores **2.0** for its true class and **1.6** for its strongest rival among the old classes. A new class scores **2.1**. It wins even though the feature vector and every old score stay fixed.

**Pair the predictions.** For each image whose true label belongs to the old classes, use the same scores twice. First choose the highest-scoring old class. Then choose from all classes. Preserve the order of the old labels and give them priority in a tie. In the example, a new score of exactly **2.0** would leave the original prediction unchanged.

An old label that already lost to another old label still loses when more candidates enter. Each image therefore contributes either zero to the difference in correct counts, or one if a new class displaces a correct prediction. Dividing by the full number of old examples gives

> Δ<sub>competition</sub> = A<sub>old-only</sub> − A<sub>all</sub> = (correct old predictions lost to new classes) / (all old examples)

Both accuracies use the same images, including those the classifier already got wrong. The gap measures the effect of expanding the candidate set. A genuinely similar new class and an overconfident new classifier can both produce a positive gap.

[Wu et al. · Large Scale Incremental Learning](https://arxiv.org/abs/1905.13260)
