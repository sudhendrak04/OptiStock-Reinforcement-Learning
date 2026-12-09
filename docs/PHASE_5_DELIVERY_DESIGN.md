# Phase 5 Delivery Lead Times

Lead time is how many mornings pass between placing an order and receiving it. Set the delay with `InventoryConfig(lead_time_days=2)`. The default of 1 keeps next-morning delivery. With a delay of 2, an order placed on day 1 arrives before the day 3 decision.

## Warehouse rules

1. At the morning decision, show stock already on the shelf, days remaining, and quantities scheduled for each future morning before a new order could arrive.
2. Accept a whole-unit order within the existing limit. Charge for the full order today and schedule it for the morning after the configured delay.
3. Draw demand after the decision. Sell from opening stock and charge for ending stock and unmet demand under the existing cost rules.
4. If another day remains, accept the next morning's due delivery up to available space and report any overflow. Other deliveries stay scheduled.
5. On the final day, charge that day's costs and report all outstanding units, including the last order, as in transit. The completed observation shows ending stock, zero days remaining, and empty schedule slots. Outstanding stock has zero value at the end of the episode.

The stock balance is next opening stock = ending stock + accepted delivery. The order balance is outstanding units before the decision + today's order = received units + discarded units + units still in transit.

## Worked example

Start with 5 units, no outstanding orders, a two-day lead time, and the existing unit costs of 1 for ordering, 1 for holding, and 3 for missed sales.

| Day | Opening stock | Order today | Demand | Sold | Missed | Reward | Next morning |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 5 | 4 | 7 | 5 | 2 | −10 | Day 2 opens with 0. The 4 units are due on day 3. |
| 2 | 0 | 3 | 3 | 0 | 3 | −12 | Day 3 opens with 4. The new order is due on day 4. |
| 3 | 4 | 0 | 3 | 3 | 0 | −1 | Day 4 opens with 4, including 3 delivered units. |

If the run ends on day 2, both orders are still in transit for a total of 7 units. If a 4-unit delivery is due and only 2 spaces remain, the warehouse receives 2 and reports 2 discarded.

## Compatibility and implementation checks

- The default one-day observation and step details stay compatible with existing policies and tests.
- For a longer delay, the observation keeps its first two entries and adds the known incoming quantities by morning. For example, at the start of day 2 in the worked example the observation would contain stock 0, the days remaining, and 4 units due tomorrow.
- Both traditional policies add opening stock and all scheduled deliveries before applying their reorder threshold or target. This helps prevent repeat orders for the same gap. Existing DQN and PPO checkpoints expect the one-day observation and will need training with the expanded observation before evaluation under longer delays.
- The tests verify delivery timing, overlapping outstanding orders, capacity overflow at arrival, and final-day accounting. The default one-day evaluation was also rerun and matched the previously recorded results.

## Variable lead times

The supplier confirms an arrival morning just after an order is placed. The policy sees dates for orders it has already placed. It chooses today's quantity before learning today's delay or customer demand.

- Keep `lead_time_days` as the fixed delay when no maximum is set. With `lead_time_days=1` and `max_lead_time_days=3`, the supplier chooses 1, 2, or 3 days with equal chances. The maximum is a whole number at least as large as the minimum. Equal bounds use fixed delivery rules.
- Draw one possible supplier delay per simulated day, even on a day with no order. Use separate random streams for customer demand and supplier delays. Replaying the same seed gives competing policies the same demand and the same possible delay for an order placed on a given day.
- Keep the schedule sorted by arrival morning. Include a slot for each of the next `max_lead_time_days - 1` mornings in the observation. Add shipments due on the same morning before applying the capacity limit. Observation bounds must allow a slot to contain more than one day's maximum order.
- Keep the same cost rules. Charge for the full order on the day it is placed and count all undelivered orders as in transit if the episode ends. The existing one-day checkpoints remain suitable for the default observation. Longer schedules require models trained with their expanded observation.

### Worked example with a shared arrival

| Order day | Units ordered | Supplier delay | Arrival day |
| --- | ---: | ---: | --- |
| Monday | 4 | 3 days | Thursday |
| Tuesday | 3 | 2 days | Thursday |
| Wednesday | 2 | 1 day | Thursday |

All 9 units are due on Thursday morning. If 4 units are already on the shelf and capacity is 10, the warehouse accepts 6 and discards 3. If the episode ends on Wednesday, report all 9 units as in transit.

A fixed delay is easier to reason about. Drawing delays independently from a short range adds uncertainty while keeping the process reproducible. Supplier delays are drawn independently, and the supplier honors its promised date. The tests verify arrival dates, shared arrivals, overflow, final-day reporting, and repeatability across policies, including policies that place no order. In variable mode, the step details include the day's possible delay as `supplier_delay`, even when the order quantity is zero.
