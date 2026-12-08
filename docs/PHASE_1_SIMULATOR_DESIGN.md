# Phase 1 Simulator Design

This specification describes the first OptiStock environment. The worked checks were calculated independently before implementation.

## Warehouse rules

| Rule | Proposed starting point |
| --- | --- |
| Product and time | One product, counted in whole units. One decision per day. |
| Starting stock and capacity | Start with 5 units and room for 10. Both are configurable. |
| Orders | Choose 0 through 8 units before seeing demand. Pay for every unit ordered that day. Delivery takes one day. |
| Demand | Draw a whole number from 0 through 8 each day, independently and with equal chances. Use a seed so a run can be reproduced. Use known demand values to verify worked examples. |
| Shortages | Any demand beyond available stock becomes a lost sale for that day. |
| Capacity | At morning delivery, accept only what fits. Discard any excess and report its quantity. The original order still costs the full amount. |
| Costs | Proposed defaults are 1 per unit ordered, 1 per unit left at day-end, and 3 per unit of unmet demand. Keep these configurable. The reward is the negative of the sum. |
| Episode | Run 30 days by default. The agent sees the number of days left, including today. Final-day rewards include that day's operating costs. The episode assigns zero value to leftover stock and in-transit orders. |

## Daily sequence

1. Show morning stock after any scheduled receipt and the number of days remaining. With next-morning delivery there are no older outstanding orders at decision time. An order schedule becomes part of the observation if longer delays are added.
2. Take a whole-unit order within the configured limit. Draw demand after the order choice.
3. Sell the smaller of available stock and demand. Subtract sales from stock to get ending stock, and from demand to get unmet demand.
4. Calculate the reward. Charge holding on ending stock before the next receipt.
5. If another day remains, receive the current order up to remaining capacity and show the resulting stock. If this was the last day, show ending stock and zero days remaining. Report the final order as still in transit, then discard episode state when resetting.

Stock at the next opening equals ending stock plus accepted delivery. At the end of an episode, the final observation and reported costs should reflect the true end of the modeled horizon. Report realized demand, sales, shortages, costs, and delivery quantities separately from the observation used to choose an action.

## Worked checks

| Case | Expected outcome |
| --- | --- |
| Start with 5, order 4, demand 7 | Sell 5, miss 2, end with 0, reward −10, open tomorrow with 4. |
| Start with 4, order 0, demand 3 | Sell 3, end with 1, reward −1, open tomorrow with 1. |
| Start with 9, order 4, demand 1 | End with 8, reward −12, accept 2 tomorrow and discard 2. |
| Final day. Start with 5, order 4, demand 3 | End with 2, reward −6, report 4 in transit and no next-day receipt. |

The simple demand model and fixed lead time make the first environment easier to inspect. Flat demand omits weekday patterns, lost sales omit backorders, and zero value after the final day can make smaller orders sensible near the end. These are limits of the proposed model.

The implementation includes tests for reproducible resets, delivery timing, inventory balances, capacity and order boundaries, cost arithmetic, episode completion, and visibility of information at decision time. The README contains a runnable two-day example.

## Five-day walkthrough

Start the default 30-day warehouse with `reset(seed=33)`. Call `step(order)` with orders 0, 8, 8, 0, and 4 in sequence. The table shows the first five days of that run.

| Day | Opening stock | Order | Demand | Sold | Unmet | Stock left | Next opening | Cost | Reward |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 5 | 0 | 7 | 5 | 2 | 0 | 0 | 6 | −6 |
| 2 | 0 | 8 | 3 | 0 | 3 | 0 | 8 | 17 | −17 |
| 3 | 8 | 8 | 3 | 3 | 0 | 5 | 10 | 13 | −13 |
| 4 | 10 | 0 | 5 | 5 | 0 | 5 | 5 | 5 | −5 |
| 5 | 5 | 4 | 7 | 5 | 2 | 0 | 4 | 10 | −10 |

On day 3, ordering 8 units and holding 5 costs 13. The morning delivery fills the 5 available spaces and the other 3 units are discarded. The five days cost 51 in total, with an undiscounted reward of −51.

`reset` returns the opening observation and an information dictionary. `step` returns the next observation, daily reward, termination flag, truncation flag, and details about the completed day. The observation contains stock and days remaining. Fields such as `demand`, `unmet_demand`, and `discarded` explain what happened after the order was chosen.
