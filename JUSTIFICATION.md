# JUSTIFICATION — which route, and why

## 1. What was held identical

**What I wrote and what was supplied.** I wrote three functions:
- `bellman_backup`, the expected one-step lookahead `Q(s,a) = R(s,a) + γ Σ P(s'|s,a) V(s')`, vectorised with `einsum` over the next-state axis, with orders that don't fit set to −inf;
- `epsilon_greedy`, which picks a uniform legal order with probability ε and otherwise the greedy legal order (ties go to the smaller order);
- `q_update`, the sampled Q-learning step towards `r + γ max_a' Q(s',a')`. It takes the max over legal orders only and always bootstraps, because the 100-day cut is truncation, not termination.

Everything else was supplied unchanged in `lab07_core.py`: the shop, the transition model, the drivers (`run_value_iteration`, `run_q_learning`, `run_order_up_to_sweep`), the scoring rule and `compare_strategies`.

**Checks.** Both `check_bellman_backup` and `check_q_learning` passed.
- The backup check tests three things: with `V = 0`, the result equals `R`; with a constant `V`, it equals `R + γc` (the rows of `P` sum to 1); and for a lumpy `V`, it matches an expectation computed directly from `day_outcome`.
- The Q check tests: the greedy choice at ε = 0; legality and spread at ε = 1; the greedy share at ε = 0.2 (should fall between 0.80 and 0.93); and one hand-computed update (10 → 18.7) that changes only that one entry.
- They do **not** test: convergence over a long run, behaviour under a decaying α, or the truncation handling inside the driver. I rely on the supplied driver for those.

**Held identical.** All three routes, in Part 3 (`cmp_lecture`) and Part 4b (`cmp_fee`), were run through one call to `compare_strategies`. That call uses:
- the same `ShopParams` (lecture shop, then the shop with fee K = `[[FIXED_COST]]`);
- γ = 0.95;
- the same scoring rule: `score_policy`, the exact discounted value from start stock 5 in an endless shop;
- the same ten seeds, `SEEDS = 0..9`, for both random routes.

**Not identical:** the **days of experience**.
- Value iteration uses 0 days (it reads `P`, `R`).
- The sweep uses 11 levels × 30 episodes × 100 days = 33,000 days.
- Q-learning uses 100,000 days.

Part 4c removes this difference by giving both sample-based routes the same budget.

## 2. Why each route behaves as it does

**Order-up-to sweep: Monte Carlo evaluation over a restricted policy class.**
- *Principle:* the mean of simulated returns is an unbiased estimate of a policy's value, and its standard error shrinks like 1/√n.
- *What it explains:* the sweep can only be as good as the best order-up-to-S rule. With no fee, that rule is optimal or nearly optimal, so the sweep's regret on the lecture shop is small (`[[sweep regret mean, lecture]]`). Neighbouring levels have close values, so noise sometimes picks the wrong one (levels picked: `[[levels]]`).
- *Where it stops applying:* when the optimum is not in its class. With a delivery fee, the best policy waits and then orders a batch (an (s, S) rule). The sweep can't express that, so its regret stays at `[[best order-up-to regret at K]]` however many days it gets (Part 4a). It also needs a simulator, which a real manager may not have.

**Value iteration: the Bellman optimality equation as a contraction.**
- *Principle:* the backup is a γ-contraction, so `V` converges geometrically to `V*`, and the greedy policy on `V*` is optimal.
- *What it explains:* it converged in `[[N]]` sweeps with `[[backups]]` expected backups and 0 days of experience, and scored the optimum `[[optimum]]` tenge. With the fee, it found `[[VI policy at K]]`, a rule outside the sweep's class.
- *Where it stops applying:* it needs the exact `P` and `R`. If the demand distribution is unknown or drifts, or the state isn't Markov (delivery lead time, trends), it optimises the wrong model. Its cost also grows with |S|²|A|.

**Q-learning: stochastic approximation of the Bellman optimality equation from samples.**
- *Principle:* with every pair visited infinitely often (guaranteed by ε-greedy) and step sizes that decay (Σα = ∞, Σα² < ∞, as with the harness's `α/(1+n/50)`), `Q` converges to `Q*` with no model.
- *What it explains:* with 100,000 days its mean regret is `[[Q regret mean]]` (sd `[[sd]]`). Part 4c shows its regret shrinking as the budget grows (`[[regret at 1,000]]` → `[[regret at 100,000]]`). That is the "improves with days" behaviour the principle predicts.
- *Where it stops applying:* when days are scarce. At small budgets, rarely visited pairs are still near zero and the greedy policy is unreliable (max regret `[[max at 1,000 or 3,000]]`). The guarantee is also asymptotic, and nothing promises a good policy at a finite budget. A constant α or a non-stationary shop breaks it as well.

## 3. What was measured

**Conditions:**
- Scoring: exact discounted value from stock 5, endless shop, γ = 0.95.
- Seeds: 0..9 for every random route.
- Sweep: 30 episodes per level.
- Q-learning: 100,000 days, α = 0.5 with half-life 50, ε = 0.2.
- Value iteration: tol = 1e-6.
- Fee shop: K = `[[FIXED_COST]]` tenge per delivery.

Everything is seeded, so rerunning the notebook reproduces the tables. They are also saved in `results.json`.

**Lecture shop (K = 0), 10 seeds:**

| route | score mean | sd | regret mean | env days |
|---|---|---|---|---|
| value iteration | [[ ]] | 0 | 0 | 0 |
| order-up-to sweep | [[ ]] | [[ ]] | [[ ]] | 33,000 |
| Q-learning | [[ ]] | [[ ]] | [[ ]] | 100,000 |

**Fee shop (K = [[FIXED_COST]]), 10 seeds:**

| route | score mean | sd | regret mean | env days |
|---|---|---|---|---|
| value iteration | [[ ]] | 0 | 0 | 0 |
| order-up-to sweep | [[ ]] | [[ ]] | [[ ]] | 33,000 |
| Q-learning | [[ ]] | [[ ]] | [[ ]] | 100,000 |

**Equal budgets (Part 4c, fee shop):**

| days | Q regret mean (sd, max) | sweep days used | sweep regret mean (max) |
|---|---|---|---|
| 1,000 | [[ ]] | 2,200 | [[ ]] |
| 3,000 | [[ ]] | 2,200 | [[ ]] |
| 10,000 | [[ ]] | 9,900 | [[ ]] |
| 30,000 | [[ ]] | 29,700 | [[ ]] |
| 100,000 | [[ ]] | 99,000 | [[ ]] |

Q-learning's mean regret is below the sweep's at: `[[list printed]]`.

**Why this fee.** In Part 4a, the best order-up-to rule's regret is `[[0]]` at K = 0 and grows to `[[value]]` at K = `[[FIXED_COST]]`, where value iteration's policy becomes `[[policy]]`.
- K = `[[FIXED_COST]]` equals one unit's margin (200 tenge).
- It is the smallest fee in the table where the gap is clearly larger than the noise between seeds, while the shop is still profitable and the optimal policy is still a readable (s, S) rule.

**Why regret, why the same seeds.**
- With a fee, scores can be negative, and an offset doesn't change rankings. Regret against the exact optimum puts every route on one scale and reads directly as "tenge lost".
- The same seeds mean every route faces the same demand sequences (common random numbers). The differences then come from the route, not from luck in the draws, and the spread across seeds shows how far a single run can be trusted.

## 4. The choice, and what would reverse it

**Recommendation:** *value iteration*, for a manager who knows, or can estimate well from historical sales, the demand distribution and the cost structure, and for whom a day of experimentation costs real money. It reaches the exact optimum with 0 days of experience in `[[seconds]]` seconds:
- it beats the sweep by `[[sweep regret mean at K]]` tenge of regret on the fee shop;
- it beats Q-learning by `[[Q regret mean at K]]` tenge, even after Q-learning's 100,000 days (about 270 years of a real shop).

**For a manager without a model,** who only has the days that have passed and no simulator, the choice is between the two sample-based routes at equal days (Part 4c):
- with no fixed fee, the **sweep** is cheaper and safer, because the optimum lies in its class;
- with a fee, **Q-learning** wins once the budget reaches `[[first budget where Q < sweep]]` days, because only it can learn the (s, S) rule;
- below that budget, the sweep's simple rule is the safer bet (worst case `[[ ]]` vs `[[ ]]`).

**What would reverse it:**
- **No trustworthy model** (new product, drifting demand): value iteration's optimum is the optimum of the wrong shop, so prefer Q-learning (with a large budget or a simulator) or the sweep.
- **Very few days and no simulator:** neither learner is reliable, so use a simple order-up-to rule from rough estimates.
- **No delivery fee:** the sweep is about as good as value iteration and needs no model.
- **A much larger state space** (many products, lead times): exact value iteration becomes infeasible, which points to approximate or sample-based methods.

## 5. What this comparison cannot settle

- **One shop, one fee, one γ, one start stock.** The ranking is shown for K ∈ {0, `[[FIXED_COST]]`} and start stock 5 only. Other demand distributions or capacities weren't tested.
- **Ten seeds.** Differences smaller than about 2 sd/√10 between routes are not reliable. `[[Name any pair, e.g. sweep vs Q at 10,000 days, whose means differ by less than the seed spread.]]`
- **Learner settings fixed.** α = 0.5, half-life 50 and ε = 0.2 were not tuned. A different schedule could move Q-learning's crossover budget substantially. The sweep's 30 episodes were also not varied in Part 3.
- **The model is assumed exact.** Value iteration's "optimum" assumes the `P` it is given is the truth. With an estimated `P`, its real-world advantage would be smaller, and this comparison doesn't measure that.
- **Wall-clock times** are from one machine and are indicative only.

**What I would run next:**
- more seeds (e.g. 50) with confidence intervals on regret;
- a sweep over α, half-life and ε for Q-learning;
- several fees and demand distributions;
- value iteration on a `P` estimated from N days of data, so that it competes at equal days.

Until then, the claim in section 4 holds for this shop under these settings, and the crossover budget in particular should be read as approximate.

## 6. AI-use declaration

I used an AI coding assistant (Antigravity, running Claude) in this assignment for:
- writing the three notebook functions (`bellman_backup`, `epsilon_greedy`, `q_update`) and explaining why each is correct;
- suggesting a fixed-cost value for Part 4b;
- drafting `DECOMPOSITION.md` and the structure and wording of this document;
- explaining how to commit from Colab to GitHub.

All numbers in this document were taken from my own notebook run (`results.json`), not from the AI. I ran the notebook, checked that both self-checks passed, checked the fee choice against the Part 4a table, and reviewed and edited the text. `[[Adjust this paragraph to describe honestly what you did yourself and check it against the course AI-use policy on Canvas.]]`
