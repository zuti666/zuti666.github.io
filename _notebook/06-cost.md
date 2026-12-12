---
number: "06"
key: cost
topic: Agent memory
title: The cost of remembering
finding: A cheaper lookup can still cost more overall if the memory expires too soon.
takeaway: At equal quality, memory saves resources only once cumulative savings exceed the cost of writing it.
---

Suppose writing and validating a skill costs 120 units. An ordinary attempt costs 12. Using the skill costs 8 per attempt, including lookup. At 4 units saved per use, it takes 30 uses to recover the initial 120. Both options have then cost 360. On **use 31**, the totals reach 372 and 368, so the skill finally saves 4 units overall.

Let *W* be the one-time cost, *B* the baseline cost per use and *R* the recurring cost with memory. Assume equal quality and constant costs. After *N* uses, the baseline costs *NB* and the memory costs *W + NR*. The memory is cheaper when

> N(B − R) &gt; W

For a positive initial cost, the memory can never pay for itself if *B ≤ R*. When *B &gt; R*, the first use with positive savings is ⌊W/(B − R)⌋ + 1. For example, raising the recurring cost from 8 to 11 delays the first saving from use 31 to use 121.

The rule may expire before that point. If success rates differ, cost per successful task gives another perspective. It divides the total cost, including failed attempts and maintenance, by the number of successes. With zero successes this ratio is undefined.
