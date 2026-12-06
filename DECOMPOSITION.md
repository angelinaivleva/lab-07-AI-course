# DECOMPOSITION — the task in named parts, before any code

## 1. The subproblems

| # | Subproblem | What it does |
|---|---|---|
| S1 | **Shop definition** | Fixes one `ShopParams` (prices, costs, demand, capacity, start stock) and one discount factor γ that every other part uses. |
| S2 | **Sweep route** | Simulates every order-up-to level `S = 0..capacity` on the same seeded demand sequences and keeps the level with the best mean simulated return. |
| S3 | **Value-iteration route** | Uses the model (`P`, `R`) to repeat the Bellman optimality backup until `V` stops moving, then takes the greedy policy. |
| S4 | **Q-learning route** | Lives in the simulated shop for a fixed number of days with no access to `P` or `R`. It picks orders ε-greedily, updates one `Q(s,a)` per day, then takes the greedy policy. |
| S5 | **Scoring** | Turns any policy into one number: its exact expected discounted return from the start stock in an endless shop. Regret = optimum − score. |
| S6 | **Comparison** | Runs S2–S4 on the same shop, γ and seeds, repeats the random routes over several seeds, and tabulates score, spread, regret and cost (days of experience, backups, time). |
| S7 | **Condition change** | Changes exactly one shop condition (e.g. `order_fixed_cost > 0`), re-runs S6 and records what moved. |
| S8 | **Recommendation** | Uses the S6 and S7 tables plus what each route needs (simulator / model / experience only) to recommend one route in writing. |

**Completeness and no overlap.** The task statement has five verbs: *obtain* (by three routes), *score*, *compare*, *change*, *recommend*.
- *Obtain* maps to S2, S3 and S4, one per route.
- *Score* maps to S5. *Compare* maps to S6. *Change* maps to S7. *Recommend* maps to S8.
- S1 is what they all share.

Each verb maps to exactly one group, so a reader can check the set line by line against the task. There is no overlap because:
- Each route only *produces* a policy and never scores it.
- Scoring never produces a policy.
- The comparison only orchestrates and adds no logic of its own.

**Why not fewer.** S2–S4 could be merged into one "get a policy" step, but they need different inputs (simulator vs model vs experience). That difference is exactly what the task compares, so they stay separate. S5 is kept apart from the routes so that no route can grade itself: the sweep's own noisy estimate is **not** its score. S7 is S6 with different parameters, but it is kept separate because it has a separate question (what changes and why).

## 2. Inputs, outputs and data flow

| Subproblem | Input | Output |
|---|---|---|
| S1 | — | `params: ShopParams`, `gamma: float` (0 ≤ γ < 1), `seeds: tuple[int, ...]` (≥ 2) |
| S2 | `params`, `gamma`, `n_episodes: int`, `seed: int` | `policy: TablePolicy` (11×11, one 1 per row), chosen level `S: int`, `env_steps: int` |
| S3 | `params` → `P: (A, S, S')` and `R: (S, A)`, `mask: bool (S, A)`, `gamma`, `tol` | `q: (S, A)`, greedy `policy: TablePolicy`, number of sweeps |
| S4 | `params` (only to build the env and `mask`), `gamma`, `n_steps`, `seed`, `alpha`, `half_life`, `epsilon` | `q: (S, A)` (−inf where illegal), greedy `policy: TablePolicy` |
| S5 | `params`, `policy: TablePolicy`, `gamma` | `score: float` (tenge) |
| S6 | outputs of S1 | per route: mean / sd / min / max score, regret, env steps, backups, seconds |
| S7 | S1 with one field changed | a second S6 table |
| S8 | the S6 and S7 tables | text recommending one route |

**Flow:**
1. S1 → shared `params, gamma, seeds`.
2. S1 → S2, S3, S4 (independently; S3 runs once, S2 and S4 run once per seed).
3. Each route's `policy` → S5 → `score`.
4. S3's score = optimum. Regret for S2/S4 = optimum − score.
5. S5 scores → S6 table.
6. S1 with one change → steps 2–5 again → S7 table.
7. S6 + S7 → S8.

**When inputs or results are bad:**
- S1 rejects invalid parameters: probabilities that don't sum to 1, negative costs, `start_stock` outside the shelf.
- S3 stops with an error if `V` has not settled after `max_sweeps`, or if a backup returns the wrong shape or a non-finite value on a legal action.
- S4 never chooses or bootstraps from an order that doesn't fit (it masks with −inf).
- Any policy that puts probability on an illegal order, or has rows that don't sum to 1, is rejected when the `TablePolicy` is built, before scoring.
- S5 needs γ < 1. Otherwise the endless-shop value is undefined, and it raises an error.

## 3. Constraints, assumptions and the reason for the split

**Constraints:**
- **Same for all routes:** the same `params`, the same γ, the same seeds, and the same scoring rule (S5). The comparison is only fair if the route is the only thing that differs.
- **S2** may only simulate. It sees noisy returns, never `P`/`R`.
- **S3** may use `P`/`R` and uses zero days of experience.
- **S4** may use only `(s, a, r, s')` samples and never `P`/`R`. The 100-day calendar cut is truncation, so the last day still bootstraps.
- **S5** must be exact (no simulation noise) so that differences in score come from the policy, not the measurement.
- **S7** changes exactly one condition, so any change in the table can be blamed on it.

**Assumptions:**
- Lead time is zero and unmet demand is lost. This makes the stock on the shelf alone a Markov state. Matters for S3 and S4.
- Demand is i.i.d. and stationary. If it is not, `P` is wrong (S3) and old experience misleads (S4).
- The start stock (5) is representative. S5 scores from it only.
- Ten seeds are enough to see the spread of S2 and S4. Matters for S6.
- Wall-clock time is indicative only. Matters for S6 and S8.

**Why this split.** It follows *what each route is allowed to know*, because that is what the task asks us to judge. It also keeps the "produce a policy" parts separate from the "judge a policy" part.

**Rejected alternative:** splitting by *algorithm type*, i.e. "planning" (sweep + value iteration, both evaluated through `exact_value`) vs "learning" (Q-learning). I rejected it because:
- It hides the main difference between the sweep (simulator, restricted policy class) and value iteration (full model, all policies).
- It tempts you to score the sweep with its own simulated estimate instead of the shared rule, which breaks fairness.

**Riskiest assumption:** that the state is Markov in the stock on the shelf (zero lead time, i.i.d. demand). If deliveries were delayed or demand had trends:
- S3's `P` would describe the wrong problem, and its "exact optimum" would no longer be optimal.
- S4's table over 11 states would be missing information.
- The scoring rule (S5), which is built on the same model, would also be wrong, so the whole comparison would lose its reference point.
