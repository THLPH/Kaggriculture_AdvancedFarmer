# Economic Orchestrator V2 — Penalty-Aware Optimization

An experimental extension of **Kavya's Economic Orchestrator**, introducing penalty-aware decision-making to investigate the trade-off between economic profitability, financial risk, and resource allocation in the Kaggriculture competition.

## Overview

V2 extends the original heuristic-based economic strategy by incorporating state-dependent penalties into investment and operational decisions. The objective is to discourage excessive capital exposure, preserve financial flexibility, and improve resource utilization without abandoning the original agent's economic planning framework.

## Key Enhancements

- **Liquidity Management:** Penalizes investments that would reduce available capital below a designated reserve threshold.
- **Capital Concentration:** Discourages excessive investment in individual commodities or assets.
- **Risk-Adjusted Crop Selection:** Incorporates financial exposure and operational costs into crop evaluation.
- **Livestock Investment:** Considers capital requirements and maintenance costs alongside projected returns.
- **Worker Coordination:** Introduces penalty-weighted task prioritization to account for movement costs and operational efficiency.
- **Inventory Management:** Improves inventory unloading and connects crop recommendations more directly to planting decisions.

## Optimization Approach

Decisions are evaluated using a penalty-adjusted utility model:

$$
U(a,s) = R(a,s) - \sum_i \lambda_i P_i(a,s)
$$

Here, $R(a,s)$ represents the estimated reward of action $a$ in state $s$, $P_i(a,s)$ represents a state-dependent penalty, and $\lambda_i$ is its fixed heuristic weight.

The coefficients are manually configured rather than learned through gradient-based optimization. The equation summarizes the design principle; individual decisions use their own scoring logic.

## Experimental Results

Initial local benchmarking reported the following results:

| Evaluation | Result |
|---|---:|
| V2 vs. original | 6 wins in 6 matches |
| Average head-to-head margin | +$10,058 |
| V2 average final cash vs. starter | $53,940 |
| Original average final cash vs. starter | $65,531 |

These results suggest that penalty-aware constraints can improve direct competitive outcomes without necessarily maximizing earnings against every opponent.

The comparison covers three seeds from both player positions. Because V2 also changes operational behavior, differences cannot be attributed exclusively to the penalty coefficients. The results are local benchmarks, not Kaggle leaderboard results.

## Implementation and Evaluation

The accompanying Colab notebook contains the original implementation, the penalty-aware agent, and a comparative benchmarking workflow. It can be used to reproduce the evaluation under matching simulation configurations.

## Conclusion

V2 explores the effect of risk-sensitive constraints on a heuristic economic decision framework. The experiment illustrates why optimization strategies should be evaluated under multiple competitive conditions rather than assuming that additional constraints guarantee superior performance.
