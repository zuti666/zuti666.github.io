---
number: "04"
key: memory
topic: Agent memory
title: Does an agent really learn from memory?
finding: A useful hint can improve one attempt without transferring to a new task.
takeaway: Success with a hint leaves open whether the agent can solve a new task without it.
---

Imagine an agent searching for a key. Yesterday it saved the hint “look in the top drawer first.” Today the key is still there. Tomorrow someone might move it to the bottom drawer. The same hint can save time on one search and waste it on another.

**How often must the hint help?** Consider a hypothetical model with two outcomes. Relative to searching without a hint, a helpful hint raises the success rate by 10 percentage points and a misleading one lowers it by 20. Let *p* be the fraction of helpful hints. These numbers are assumptions for the example.

> Expected change in percentage points = 10p − 20(1 − p) = 30p − 20

At 60% relevance, the expected change is 6 − 8 = **−2 percentage points**. Two useful hints exactly offset one misleading hint. The average gain becomes positive only when more than two thirds of the hints help.

An agent could achieve that gain simply by reading the saved location each time. Learning a search strategy that works in an unfamiliar room is a separate ability.

[Shinn et al. · Reflexion](https://arxiv.org/abs/2303.11366)
