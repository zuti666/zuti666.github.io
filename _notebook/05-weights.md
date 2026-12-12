---
number: "05"
key: weights
topic: Agent memory
title: When should an agent update its weights?
finding: A rule may transfer across tasks even when the fact that prompted it expires.
related_demo: cost
takeaway: The value of updating weights depends on how long the rule stays useful and what happens to earlier skills.
---

Imagine a parcel depot where a clerk reads the destination, checks a routing table and sends a parcel to counter three. An agent observing that exchange could remember the counter number or learn the procedure for choosing it.

**How long will each lesson last?** The counter assignment may change tomorrow. An agent that looks it up can use the latest table as soon as the clerk edits it. An agent that has learned the number in its weights may keep sending parcels to the wrong place. The procedure of checking the destination could remain useful even at another depot.

**What would make a weight update worthwhile?** Suppose the agent can either retrieve instructions on each visit or learn the procedure through a small adapter. Quality includes both routing new parcels correctly and retaining earlier skills. When those outcomes are comparable, the cost of each option can be expressed in a common unit.

> Total cost = preparation and training + repeated use + later corrections

Repeated use includes inference and any lookups. A frequently used instruction can still be expensive to keep current. If one option costs less but makes more mistakes, choosing between them requires a value for the errors avoided.

[Ovadia et al. · Fine-Tuning or Retrieval?](https://arxiv.org/abs/2312.05934)
