# Interview Notes


## Project walkthrough

**Goal.** Learn when a trained inventory policy can make better orders than hand-written rules. A good policy keeps enough stock available to serve customers while controlling the cost of ordering and storing it.

**One warehouse day.** The policy sees what is on the shelf, how many days are left, and any incoming orders. It chooses an order quantity before seeing demand. The simulator sells what it can, calculates costs, and moves due deliveries into the next morning's stock. For example, with 5 units available and demand for 7, the warehouse sells 5 and misses 2. An order placed that day can help only after delivery.

**What makes the agents learn.** DQN estimates the long-term reward for each available order and learns from stored experiences. PPO learns the chance of choosing each order, using a separate estimate of how well the current situation is expected to go. Its clipped update discourages large changes based on one group of experiences.

**What we compared.** The fixed-quantity rule orders a preset amount below a threshold. Order up to fills the gap to a preset target, subject to the order limit. Both count stock on the shelf and stock on the way. The agents learn their own decisions from warehouse feedback.

**How we tested.** We used separate training, reload-check, and final test seeds. Each policy faced the same test demand and supplier conditions in a given scenario. We reported cost and unmet demand together because a policy can serve more customers by spending more.

**What we found.** Order up to had the best average cost and missed units in both longer-delivery settings. One PPO training run under fixed two-day delivery missed 20.80 units per run compared with order up to's 56.90, but cost 258.05 instead of 254.45. The average across three PPO runs was worse on both measures. The model results varied with training seed. See [ROBUST-002](EXPERIMENT_LOG.md#robust-002--longer-delivery-comparison-with-trained-agents).

**Scope.** The simulation covers one product, independent daily demand, and supplier dates that become known after ordering. Its short training runs show how to compare these methods under controlled conditions. An improvement study would choose model settings on validation scenarios and compare the final candidates on a fresh test set.

### Relationships worth remembering

- **Units sold** = the smaller of available stock and demand.
- **Next opening stock** = today's ending stock + accepted deliveries.
- **Inventory position** = stock on the shelf + stock already ordered.
- **Daily reward** = −(ordering cost + holding cost + missed demand cost).
- **Fill rate** = units sold divided by units demanded when demand is above zero. The current reports use missed units directly.

## Reinforcement learning fundamentals

- What are the agent and environment in a warehouse replenishment problem?
- How does a reward differ from a return?

## Markov Decision Processes

- What information might the state need when deliveries take multiple periods?

## Inventory simulation

When several shipments arrive together, add their quantities before applying the capacity limit. This lets the simulator account for every ordered unit as received, discarded, or in transit.

## Reward design

The shortage penalty is a design choice. Raising it makes missed sales more expensive than storage. At the end of a run, the simulator assigns zero value to leftover and in-transit stock, which can affect decisions near the final day.

## Traditional inventory policies

Two warehouses can have the same inventory position and different risks if their deliveries are due on different days. Both rules use the total on the way, so they can miss that timing difference.

## DQN

The replay buffer holds past action, reward, and next-state examples. A separate target network provides a steadier estimate for future rewards while the main network learns.

## PPO

PPO uses recent warehouse decisions and compares the new chance of taking an action with its previous chance. It uses that ratio and the estimated advantage to adjust the actor, the part of the model that chooses orders.

## Evaluation methodology

- Why should we compare policies on matched held-out scenarios?

## Debugging and engineering challenges

A manual five-day total was originally reported as 48. Replaying the same seed confirmed all five daily costs and corrected the total to 51. The daily records made it possible to trace the discrepancy to the sum.

## Project architecture

The simulator provides a common interface to rules and agents. The evaluator saves episode records, and the dashboard reads those records to display comparisons. See the [architecture overview](ARCHITECTURE.md).
