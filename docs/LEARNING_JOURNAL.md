# Learning Journal

OptiStock uses warehouse replenishment to learn reinforcement learning one milestone at a time. The journal will connect concepts to inventory examples, equations, and code as each lesson is completed. Add dated entries in chronological order.

## Entry template

- **Date and phase**
- **Topic learned**
- **Beginner-friendly explanation**
- **Important mathematics and symbol definitions**
- **Code implemented**
- **Worked example**
- **Problems encountered**
- **Solutions and reasoning**
- **Key takeaways**
- **Interview questions**

## 2026-12-07 — Phase 0 — The warehouse decision loop

- **Topic learned** — Agents, environments, observations, actions, policies, rewards, and returns.
- **Beginner-friendly explanation** — The agent chooses an order quantity using information the environment exposes. The environment processes demand and deliveries, tracks stock, and returns the next observation and the reward. A policy is the rule the agent uses to choose an action.
- **Important mathematics** — Units sold equal the smaller of available stock and demand. Ending stock is available stock minus units sold. Unmet demand is demand minus units sold. In this example the daily reward is the negative of ordering, holding, and shortage costs combined. With rewards `r1` and `r2`, the two-day discounted return is `r1 + γ × r2`, where `γ` is the discount factor.
- **Code implemented** — None. Ran standalone Python assertions to verify the arithmetic.
- **Worked example** — Assume $1 per unit ordered, $1 per unit held at day-end, and $3 per unit of unmet demand. Orders arrive the next morning, and unmet demand is lost. Day 1 starts with five units. An order for four arrives the next day. Demand is seven, so five sell and two are unmet. Ending stock is zero and reward is −$10. Day 2 starts with the four delivered units. Order zero, sell three against demand of three, and finish with one unit. Reward is −$1. At `γ = 0.9`, the two-day return is −$10.90.
- **Problems encountered** — None in the arithmetic checks.
- **Solutions and reasoning** — Track the order as a future delivery so it cannot fill today's demand. The lesson assumptions are illustrative.
- **Key takeaways** — An order can incur a cost today and affect stock tomorrow. A reward describes one step, while a return combines rewards across steps.
- **Interview questions** — Why can't the day 1 order fill day 1 demand? What information is available before ordering? How do you compute the two-day return?
- **Comprehension review** — The learner correctly computed three unmet units for demand of eight and available stock of five. We clarified that the actual shortage is known after demand is observed and that a next-day order does not change stock available today. We also reviewed why a discount factor of 1 gives the second reward full weight.

## 2026-12-07 — Phase 0 — The inventory Markov decision process

- **Topic learned** — Modeling warehouse decisions as a Markov decision process (MDP).
- **Beginner-friendly explanation** — A state contains the information needed to describe what can happen next for a given action. In a warehouse, two days with the same shelf stock can lead to different outcomes if outstanding deliveries arrive at different times.
- **Important mathematics** — Tomorrow's available stock equals today's ending stock plus the deliveries due tomorrow. The Markov property means that given the current state and action, earlier history adds no information about the probabilities of the next state and reward.
- **Code implemented** — No application code. Ran standalone Python assertions for three illustrative transition and reward cases.
- **Worked example** — Two warehouses start with five units each, order zero today, and sell four. Both end with one unit. Each has four incoming units, but Warehouse A receives them tomorrow and Warehouse B receives them the morning after. A starts tomorrow with five units and B with one.
- **Problems encountered** — None in the transition checks.
- **Solutions and reasoning** — Track incoming quantities by delivery date. Total outstanding quantity alone hides when usable stock arrives.
- **Key takeaways** — Under independent daily demand, a simple candidate state consists of stock available at decision time and outstanding quantities by arrival day. The action is the order quantity. The transition processes sales, advances delivery dates, and receives due stock. The reward is negative ordering, holding, and shortage costs. The discount factor sets the weight of future rewards. If demand follows a known day-of-week pattern, include weekday in the state to capture its effect on demand. These are draft model choices.
- **Interview questions** — Why can two warehouses with identical on-hand stock and total incoming stock have different next states? When would weekday help describe demand?

## 2026-12-07 — Phase 0 — Decisions under uncertain demand

- **Topic learned** — Stochastic demand, expected cost, policies, and delayed effects.
- **Beginner-friendly explanation** — A decision is made before tomorrow's demand is known. A policy chooses an order from the current state. To compare candidate actions, calculate their cost under each possible demand outcome and weight the costs by the chances of those outcomes. A low cost today can cause a larger shortage cost tomorrow.
- **Important mathematics** — For outcomes with probabilities `p_i` and costs `C_i`, expected cost is `E[C] = sum(p_i × C_i)`. A policy `π` maps each state `s` to an action `a = π(s)`. The objective in this illustration is to minimize expected total cost over the two days, equivalently maximize expected total reward when reward is negative cost and the discount factor is 1.
- **Code implemented** — None. Ran standalone Python arithmetic assertions for both expected costs.
- **Worked example** — Start with zero stock. An order placed today arrives tomorrow. Tomorrow's demand is zero or two units with probability 0.5 each. Ordering costs $1 per unit, holding costs $1 per leftover unit, and unmet demand costs $4 per unit. Order zero: costs are $0 or $8, so expected cost is $4. Order two: costs are $4 when demand is zero ($2 order + $2 holding) or $2 when demand is two, so expected cost is $3. The cost of the order is paid today. Demand and any holding or shortage cost occur tomorrow.
- **Problems encountered** — None in the arithmetic check.
- **Solutions and reasoning** — The example explicitly lists outcomes and their probabilities before calculating expectations. These numbers illustrate the decision rule and are not measured project results.
- **Key takeaways** — The agent cannot choose using tomorrow's realized demand. A good action depends on demand probabilities and all relevant costs. The order's benefit appears after its lead time.
- **Interview questions** — Available on request.

## 2026-12-07 — Phase 0 — State values and the Bellman idea

- **Topic learned** — Action values, state values, discounting, and the Bellman relationship.
- **Beginner-friendly explanation** — An action's value includes its reward now and the value of the situation it creates. Comparing actions therefore requires following their consequences beyond the current day. A state value describes the best expected return available from a state under the chosen objective.
- **Important mathematics** — For a finite decision horizon, `Q(s, a) = E[r_now + gamma × V(s_next)]`. The optimal state value is `V(s) = max_a Q(s, a)`. The expectation averages uncertain next states. Terminal states have no future value. These equations describe the optimality form of the Bellman relationship, with consistent timing for rewards and deliveries.
- **Code implemented** — None. Ran standalone Python arithmetic checks using exact fractions.
- **Worked example** — Continue the two-day example from Lesson 3. Stock is zero today. An order of two costs $2 today and arrives tomorrow. Tomorrow's demand is zero or two units with equal probability, and no new order is placed tomorrow. With zero ordered today, tomorrow's rewards are $0 or −$8, so Q is `0 + 0.9 × (−4) = −3.6`. With two ordered, tomorrow's rewards are −$2 for holding or $0 after selling both units. Q is `−2 + 0.9 × (−1) = −2.9`. The better action has the higher expected return.
- **Problems encountered** — None in the arithmetic check.
- **Solutions and reasoning** — Separated the $2 ordering cost today from the possible holding or shortage costs tomorrow, then discounted only tomorrow's reward. These figures illustrate the equation and are not project experiment results.
- **Key takeaways** — Future consequences can change which action is preferred. Q values are for state-action pairs, while V values are for states. The discount factor determines how strongly later rewards affect today's comparison.
- **Interview questions** — Available on request.

## 2026-12-07 — Phase 0 — Reward design and episode boundaries

- **Topic learned** — Aligning rewards with business costs and defining when a simulated run ends.
- **Beginner-friendly explanation** — The reward tells the agent which outcomes the project values. If reward is the negative of operating cost, maximizing reward means reducing that cost. An episode is one complete simulated run, such as 30 days. Decisions near its final day can behave differently because later consequences may fall outside the episode.
- **Important mathematics** — In an illustrative lost-sales model, `r_t = -(c_o q_t + c_h I_end,t + c_s U_t)`, where `q_t` is the quantity ordered, `I_end,t` is stock remaining after demand, and `U_t` is unmet demand. The coefficients are ordering, holding, and shortage cost per unit. Over a T-step episode, `G_0 = sum from t=0 to T-1 of gamma^t r_t`. Terminal value is zero only after the chosen episode accounting is complete.
- **Code implemented** — None. Ran a standalone Python assertion for a daily reward example.
- **Worked example** — Five units are available, four are ordered for tomorrow, and demand is seven. Five sell, zero remain, and two units of demand go unmet. At $1 ordering, $1 holding, and $3 shortage per unit, today's cost is `4 + 0 + 3 × 2 = $10`, so reward is `−$10`. The new order cannot satisfy today's demand.
- **Problems encountered** — None in the arithmetic check.
- **Solutions and reasoning** — A proposed 30-day episode requires an explicit rule for stock and orders still in transit at the end. Otherwise an agent could exploit the boundary by ignoring costs that would occur after day 30. The terminal accounting rule remains a Phase 1 design decision.
- **Key takeaways** — Reward units and event timing must match the warehouse objective. A shortage penalty is a modeling choice. Episode length and terminal accounting can change preferred behavior.
- **Interview questions** — Available on request.

### Clarification from Lesson 4

For a policy `pi`, action value is the expected discounted return after taking action `a` in state `s` and then following `pi`: `Q^pi(s,a) = E_pi[sum from k=0 to T-t-1 of gamma^k R_(t+k+1) | S_t=s, A_t=a]`. Its one-step Bellman form is `Q^pi(s,a) = E[R_(t+1) + gamma V^pi(S_(t+1)) | s,a]`, where `V^pi(s')` is the expected return when following `pi` from the next state. For an optimal policy, replace `V^pi(s')` with `max_a' Q*(s',a')`.

## 2026-12-07 — Phase 0 — Learning from experience

- **Topic learned** — Exploration, exploitation, observed transitions, and a value update.
- **Beginner-friendly explanation** — The agent sees the stock and incoming orders, chooses an order, then observes demand, the reward, and the next state. Exploitation chooses the action currently believed to be best. Exploration tries another action to learn whether that belief is accurate. Repeated experience can improve estimated action values.
- **Important mathematics** — A one-step Q-learning update uses target `y = r + gamma × max_a' Q(s',a')` for a nonterminal transition, then `Q_new(s,a) = Q_old(s,a) + alpha × (y - Q_old(s,a))`. Here `alpha` is the learning rate, and `y - Q_old` is the temporal-difference error. For a terminal transition, the future term is zero. This is an introductory value-learning example, not the planned DQN implementation.
- **Code implemented** — None. Ran a standalone decimal-arithmetic assertion for the illustrative update.
- **Worked example** — Suppose an order action currently has estimated value −5. The observed reward is −2, the estimated best value from the next state is −3, gamma is 0.9, and alpha is 0.2. The target is `−2 + 0.9 × (−3) = −4.7`. The updated estimate is `−5 + 0.2 × (−4.7 − (−5)) = −4.94`.
- **Problems encountered** — None in the arithmetic check.
- **Solutions and reasoning** — The update moves the estimate 20% of the way toward the target. One observed transition gives only a noisy estimate when demand is uncertain, so repeated, varied experience matters.
- **Key takeaways** — Exploration gathers evidence about alternatives. Training can include exploratory actions, while evaluation should measure the chosen policy under fixed, comparable conditions. The numbers are illustrative and are not project experiment results.
- **Interview questions** — Available on request.

## 2026-12-07 — Phase 0 — Connecting the MDP to a simulator

- **Topic learned** — A complete inventory decision cycle and the information needed to simulate it.
- **Beginner-friendly explanation** — At the beginning of a day, the agent sees current stock and scheduled deliveries, then chooses an order. The simulator draws demand, sells from stock available that day, calculates unmet demand and cost, advances outstanding orders, and returns the next day's observation. The chosen order affects future stock after its lead time.
- **Important mathematics** — With available stock `I_t`, demand `D_t`, and action `q_t`, sales are `min(I_t, D_t)`, ending stock is `I_t - sales`, and unmet demand is `D_t - sales`. For an illustrative one-day lead time, `I_(t+1) = ending stock + q_t`. Reward is the negative of ordering, holding, and shortage costs. A two-day return is `r_t + gamma × r_(t+1)`.
- **Code implemented** — None. Ran standalone Python checks for the illustrative transition, rewards, and two-day return.
- **Worked example** — Start day 1 with five units, order four for tomorrow, and experience demand of seven. Sell five, miss two, finish with zero, and receive reward −$10 at the lesson's cost rates. Day 2 begins with four delivered units. With demand of three and no new order, finish with one and receive reward −$1. At gamma 0.9, the return is −$10.90.
- **Problems encountered** — None in the arithmetic check.
- **Solutions and reasoning** — Keep the timing explicit so the order placed today cannot satisfy today's demand. The example is a proposed starting point. Final choices about lead times, capacity, demand distribution, shortage handling, episode length, and terminal accounting belong to the approved simulator design milestone.
- **Key takeaways** — The simulator must expose only information available when an action is chosen. The same stock and delivery rules must be used by baseline and RL policies. Seeded scenarios and hand-calculated trajectories make its behavior verifiable.
- **Interview questions** — Available on request.

### Phase 0 review status

The seven lessons cover the planned fundamentals and a candidate inventory MDP. Worked transitions and returns were checked with Python. The project plan asks the learner to explain a decision cycle and compute a return independently before Phase 0 is marked complete. This self-paced review remains pending. Phase 1 requires explicit approval.

## 2026-12-07 — Phase 0 — Plain-language recap

- **Topic learned** — How the whole inventory learning problem fits together.
- **Beginner-friendly explanation** — The warehouse looks at stock on its shelves and deliveries already on the way. It chooses how much to order before customers arrive. Customers then ask for goods, the warehouse sells what it has, and it pays for ordering, leftover stock, and customers it could not serve. Tomorrow, scheduled deliveries arrive and the process repeats. Ordering more can prevent future shortages but can also leave unused stock. The system improves by trying decisions, seeing their consequences, and comparing how well different decisions work over many days.
- **Important mathematics** — Reviewed in earlier entries. This recap intentionally uses no formulas.
- **Code implemented** — None.
- **Worked example** — An order placed today arrives tomorrow, so it cannot help today's customers. It may help tomorrow's customers, and any unused goods may cost money to store.
- **Problems encountered** — None in this recap.
- **Solutions and reasoning** — Present the full decision cycle in everyday language before moving to simulator design.
- **Key takeaways** — The first build will simulate this daily cycle. The lesson material is covered, while independent demonstration of the return calculation remains unverified under the project plan.
- **Interview questions** — Available on request.

## Phase 1 — Implementing the daily warehouse cycle

- **What we built** — A single-product Gymnasium environment. InventoryConfig holds the warehouse settings. InventoryEnv.reset starts a run and seeds demand generation. InventoryEnv.step takes an order and returns the next observation, reward, completion flags, and a breakdown of what happened.
- **Timing and arithmetic** — Sales are limited to available stock. Today's order is paid for immediately, while its accepted quantity becomes available tomorrow. Holding cost uses the stock left before tomorrow's receipt. Reporting tomorrow's receipt and discarded units in the step details makes the stock balance traceable.
- **Worked example** — Replayed orders 4 and 0 with seed 33. Demand was 7 then 3. The returned observations were [4, 1] and [1, 0], with daily rewards of −10 and −1.
- **Checks and debugging** — All 13 tests passed with Gymnasium 1.4.0 and NumPy 2.5.5, including the Gymnasium API checker. The initial dependency install could not reach the package index from the sandbox. The approved retry installed the dependencies in the local virtual environment.
- **Limits** — Demand is independent across days, supply takes exactly one day, shortages are lost sales, and the episode gives zero value to inventory after its last day.

## 2026-12-08 — Phase 1 — Verifying a full warehouse run

- **What we checked** — Added an automated check that runs the default 30-day simulator twice with seed 33 and the same repeating order sequence.
- **Warehouse logic** — Opening stock is accounted for by sales and ending stock. At the next opening, accepted deliveries are added to ending stock. Ordered units are accounted for as received, discarded, or in transit. Daily reward equals the negative of the three cost components.
- **Result** — Both runs returned identical daily observations, rewards, completion flags, and reported details. The test exercised both missed sales and capacity overflow, and verified that the final order remained in transit. All 14 tests passed. The simulator required no fixes.

## 2026-12-08 — Phase 1 — Simulator demonstration and handoff

- Re-ran the README example and documented the first five days of the default seeded run. The rewards were −6, −17, −13, −5, and −10. The replay caught an incorrect sum in the earlier explanation. The corrected total is −51, corresponding to cost 51.
- The warehouse balances stock after sales, caps the next delivery by available space, and charges ordering, holding, and shortage costs. Fixed one-day delivery and independent daily demand simplify verification. Lost sales, discarded overflow, and zero final inventory value are modeling assumptions.
- The 14-test suite passed. Phase 1 is complete. Phase 2 awaits explicit approval.

## Phase 2 — Fixed-quantity reorder rule

- **Rule** — The policy takes an observation and orders a fixed quantity if opening stock is strictly below the reorder point. At the threshold and above it, it orders zero. It validates the quantity against the warehouse's order limit.
- **Example** — With a reorder point of 4 and a quantity of 5, opening stock of 3 triggers an order of 5. Opening stock of 4 triggers an order of 0.
- **Simulator check** — With seed 33 over three days, demand was 7, 3, and 3. Orders were 0, 5, and 0, and daily rewards were −6, −14, and −2. The same seed replayed the full result. All 23 tests passed.
- **Trade-off** — The fixed quantity makes decisions easy to explain. An order-up-to rule would vary the amount according to how much stock is missing. The fixed-quantity rule also treats the last day like other days. Its parameters are illustrative.

## Phase 2 — Order-up-to rule

- **Rule** — Subtract opening stock from the target. Use zero if stock is already at or above the target, and cap the order at the warehouse's daily limit.
- **Inventory position** — This is on-hand stock plus outstanding orders minus backorders. For the current warehouse, next-morning deliveries are processed before the next decision and unmet demand becomes lost sales. Opening stock therefore represents the inventory position.
- **Example** — With target 7 and an order limit of 5, opening stock of 3 calls for 4 units. Opening stock of 1 leaves a gap of 6, so the rule orders 5.
- **Simulator check** — With seed 33, a target of 7, and a daily order limit of 5, the three-day walkthrough ordered 2, 5, and 2. The rewards were −8, −8, and −4. The final order remained in transit. All 34 tests passed.
- **Trade-off** — The order amount responds to current stock. The target is fixed by hand, and the rule applies for the entire run, including the final day.

## Phase 2 — Comparing baselines on matched demand

- **What we built** — The shared evaluator accepts named stateless policies, one warehouse configuration, and demand seeds. It resets the warehouse to the same seed for each policy and returns the total cost, demand, and unmet demand per episode.
- **Worked comparison** — The three-day scenarios use seed 33 and seed 11 with a daily order limit of 5. For seed 33, the fixed-quantity rule costs 22 and misses 5 units, while the order-up-to rule costs 20 and misses 3. For seed 11, those figures are 24 and 4 versus 16 and 1.
- **Checks** — All 36 tests passed. Tests checked hand-calculated costs and shortages, seed reuse, and repeatability. The README example was run successfully.
- **Limits** — Settings were chosen by hand and the scenarios were short. The comparison demonstrates the evaluator. Wider evaluation needs more scenarios and separate tuning and test seeds. The simulator's fixed one-day lead time leaves no outstanding orders at decision time.

## 2026-12-08 — Phase 3 — Connecting DQN to the warehouse

- **What we built** — `create_dqn` initializes a seeded Stable-Baselines3 network on the CPU. `greedy_order` takes one warehouse observation and returns the whole-unit order with the highest network score. The network uses both stock and days remaining and has one output score for each allowed quantity. Using the simulator's original observation and action spaces keeps its warehouse rules consistent across policies.
- **Worked example** — With 3 units, 10 days remaining, and an order limit of 5, the network produced six finite scores, one for each order from 0 through 5. In the README run the initial network chose 5. The warehouse returned observation [5, 9], and the model reported zero training steps. The selected order reflects the network's initial scores.
- **Verification and debugging** — All 37 tests passed with Stable-Baselines3 2.9.2 and PyTorch 2.15.0. The initial install could not reach the package index from the sandbox. The approved retry installed the optional DQN dependencies in the project virtual environment.
- **Next milestone** — Run short seeded training and verify that a saved model can be loaded and used. That milestone awaits approval.
