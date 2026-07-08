# Section 5.4 — Attack Resource and Feasibility Analysis

This analysis treats generated transactions, controlled auxiliary addresses, and transferred ETH as independent observable resource dimensions. It does not define or optimize any weighted attack-cost score.

Resource summaries include all eligible attack attempts, whether successful or unsuccessful, because the resources are committed before the attacker knows the outcome. ASR is the conditional ASR over correctly detected phishing targets from Section 5.3.
When multiple configurations have the same minimum resource value, the automatic selector prefers higher ASR and then the lower budget; this tie-breaking does not combine resource dimensions.

## Practical comparison at transaction budget 20

- Fewest transactions: **incoming** (4.878 actual generated transactions on average).
- Least transferred ETH: **diversification** (1.03472e-17 ETH on average).
- Fewest auxiliary addresses: **incoming** (1.000 addresses on average).
- Highest ASR: **value** (0.547).

## Effectiveness–resource trade-off

The Pareto-efficient variants are: **diversification, incoming, outgoing, value**. No weights are imposed across resource types, so these non-dominated alternatives represent different attacker assumptions rather than one universal cost ranking.
Among the non-dominated variants, **value** has the highest ASR (0.547) and is the strongest practical candidate when effectiveness is prioritized after excluding dominated choices. Capital- or address-constrained attackers may rationally choose a different member of the same frontier.

## Model-specific practical recommendations

### LightGBM

- Highest attack effectiveness: **value** at budget 100 (ASR=0.619).
- Best transaction efficiency: **outgoing** at budget 1 (ASR/transaction=0.395).
- Best capital efficiency: **incoming** at budget 1 (ASR/ETH=1.768e-02).
- Fewest auxiliary addresses: **value** at budget 100 (1.000 addresses on average).
- Under limited capital, **incoming** at budget 1 is preferred by capital efficiency; the lowest raw-capital configuration is **combined [effectiveness_guided]** at budget 1.
- Under a limited transaction budget, **outgoing** at budget 1 is preferred by ASR per generated transaction.
- To minimize observable behavioral changes, the data select **combined [effectiveness_guided]** at budget 1 (56.090 changed features on average).

### XGBoost

- Highest attack effectiveness: **value** at budget 100 (ASR=0.569).
- Best transaction efficiency: **outgoing** at budget 1 (ASR/transaction=0.316).
- Best capital efficiency: **incoming** at budget 1 (ASR/ETH=1.302e-02).
- Fewest auxiliary addresses: **value** at budget 100 (1.000 addresses on average).
- Under limited capital, **incoming** at budget 1 is preferred by capital efficiency; the lowest raw-capital configuration is **combined [effectiveness_guided]** at budget 1.
- Under a limited transaction budget, **outgoing** at budget 1 is preferred by ASR per generated transaction.
- To minimize observable behavioral changes, the data select **combined [effectiveness_guided]** at budget 1 (56.081 changed features on average).

## Resource–effectiveness relationship

Across model/operator/budget configurations:
  - added_transactions: Pearson=0.719, Spearman=0.780.
  - auxiliary_addresses: Pearson=0.263, Spearman=0.199.
  - transferred_eth: Pearson=0.727, Spearman=0.804.

Correlation is descriptive and does not establish that spending a resource causes a proportional ASR improvement.

## Saturation and diminishing returns

Using the explicit rule that the 50→100 ASR gain is no more than 0.01 or no more than half of the 20→50 gain, 5/10 configurations (50.0%) enter a saturation region.
Across consecutive 10→20, 20→50, and 50→100 comparisons, 4/10 configurations contain at least one interval where a resource grows by at least 50% while absolute ASR gain is at most 0.01 or relative ASR gain is at most 5%.
Increasing the maximum budget beyond moderate values therefore shows diminishing returns whenever additional transactions, addresses, or meaningful ETH grow substantially while ASR improvement is marginal. The detailed absolute changes, relative changes, and interval flags are reported in `resource_saturation_summary.csv`.

## Practical feasibility

Under a general blockchain-feasibility interpretation, **value** is the leading practical attack because it is Pareto efficient and provides the highest ASR within that set. This conclusion remains conditional: transaction fees, available capital, address-control capability, and attack latency differ between attackers and are intentionally not collapsed into a single score.
