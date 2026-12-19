# Genetic Programming with Hierarchical Search and Diversity Control

Genetic programming (GP) can discover hundreds of formulas that make nearly the same stock selections. In the one-day synthetic experiment in this repository, the ten highest-scoring formulas from the baseline search had an average pairwise similarity of **0.994**. A portfolio built from ten such factors may depend almost entirely on a single trading signal.

This project asks two questions. **Can GP find useful formulas more efficiently by reusing promising parts of simpler expressions? And can it keep finding different signals once it has discovered a strong one?**

## Why ordinary genetic programming can struggle

A genetic program represents each factor as a tree. The leaves are market variables such as open, close and volume. The branches apply arithmetic or rolling operations. The program scores each tree by how well it predicts future returns, then exchanges or mutates branches to produce new formulas.

Two problems arise when the goal is to build a library of factors.

- **The search space grows rapidly with tree depth.** A random deep tree combines many choices before the search gets any feedback. A useful subexpression found early can be difficult to rediscover from scratch.
- **Selection can reward repetition.** If one signal predicts returns well, many small variations can also score well. For example, both `open / close` and `open - close` tend to favor stocks that fell during the session. A different expression tree does not guarantee a different stock ranking.

These problems interact. Reusing successful branches can focus the search, but it can also spread one signal throughout the population. The experiment therefore examines search efficiency and redundancy together.

## How the search changes

I implemented the hierarchical search and diversity controls described by [Zhang et al. (2020), AutoAlpha, Sections 2–3](https://arxiv.org/abs/2002.08245v2). The implementation separates the **population** of trees available for breeding from the **archive** of formulas retained for evaluation.

1. **Build complex formulas from simpler ones.** Enumerate one-level trees and score each by its training information coefficient (IC), the average daily correlation between factor values and future returns across stocks. At the next depth, seed one branch with a strong archived expression. Compare this approach with growing branches randomly.
2. **Control how successful trees spread.** Start each deeper level with more candidates than the population can hold. Keep the strongest valid candidates, then make offspring compete with their own parents. This gives unrelated branches a chance to keep evolving.
3. **Check whether a new formula adds a distinct signal.** Compare two archive filters. The direct filter measures how similarly two factors score stocks each day. The PCA filter compresses each factor into one time series and compares those series. Compression reduces the size of each comparison, but computing the principal component takes time and may discard information about stock rankings.

## Search and evaluation workflow

The two diversity-controlled variants follow the same four steps.

```mermaid
flowchart TD
    A[Price and volume data] --> B[Hierarchical GP search]
    B --> C[Direct or PCA screening]
    C --> D[Holdout IC and quintile backtest]
```

## One-day results on synthetic data

I generated 280 sessions for 40 simulated stocks with seed 42 and deliberately built in a reversal signal. The table reports outputs from this code, not the original paper or historical stock data.

The four runs below use the same synthetic data and search settings. The first two isolate the effect of reusing branches. The last two add alternative diversity screens. I evaluate the final ten formulas from **every** run using the same direct similarity measure, even when PCA made the admission decisions.

| One-day search | Mean pairwise similarity on training data | Mean holdout IC |
| --- | ---: | ---: |
| Random branches | 0.994 | 0.164 |
| Hierarchical search | 0.994 | 0.164 |
| Hierarchical search with direct screening | 0.157 | 0.055 |
| Hierarchical search with PCA screening | 0.850 | 0.142 |

[One-day results](examples/day1.csv) · [Five-day results](examples/day5.csv)

**Why did PCA miss some duplicates?** The two leading one-day formulas it accepted were `open / close` and `vwap - close` after sign adjustment. In the simulator, VWAP is the midpoint of open and close, so the second formula equals half of `open - close`. Their direct similarity was **0.989**, yet their PCA similarity was only **0.067**. Comparing the leading time series missed how similarly the two formulas scored stocks on the same day.

The simulator deliberately embeds one reversal signal. Direct screening removed many versions of it, which also reduced average holdout IC. The included runs illustrate this trade-off for one seed. They do not establish profitability on real market data or a general speed advantage for PCA.

## Quick start

Use Python 3.10–3.12 in a fresh environment. Run from the repository root.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -v
python main.py --mode all --out results/day1
python main.py --mode all --h 5 --out results/day5
```

The default input is generated locally. No API key, GPU or network access is needed after installation. For one PCA run, use `python main.py`. See `python main.py --help` for options. Use a fresh output directory for each experiment to avoid overwriting files.

## Experiment design

| Mode | Seed deeper trees from the previous archive | Archive admission rule |
| --- | --- | --- |
| plain | No | Unique formula |
| hierarchical | Yes | Unique formula |
| exact | Yes | Absolute mean daily correlation below 0.70 |
| pca | Yes | Absolute PC score correlation below 0.90 |

All modes enumerate one-level trees, stratify by depth, use warm starts and compete within parent pairs. **plain** is a controlled random-initialization baseline. It does not implement gplearn. Equal proposal budgets can produce different counts of unique trees. Search time includes scoring and archive checks, excluding reporting and backtesting.

1. Enumerate simple formulas from six fields. Operators include arithmetic, five-session mean, sample standard deviation, difference and cross-sectional percentile rank.
2. At depth d, draw one root branch from retained depth d−1 expressions when available. Draw the other branch randomly for binary operators. Fall back to random growth if the previous archive is empty.
3. Rank valid candidates by absolute mean daily Pearson IC. Fix the sign on training data. Keep the strongest population from up to `warm × population` proposals. The diversity filter applies to the archive, so redundant seeds can still breed.
4. Sample parent pairs uniformly, exchange root branches of equal depth and optionally regrow a branch. Replace both parents if both children are valid, the better child beats both parents and passes archive admission. Its sibling may breed even if excluded from the archive.
5. Rank archived expressions by training IC. Inspect their immediate children, compute pairwise redundancy and freeze the top K signs and formulas before scoring the holdout.

### Similarity

For each date, center and normalize the exposure vector across assets. The dot product of two flattened panels divided by the date count equals their mean daily correlation. PCA instead centers each asset across time and takes the first left singular vector, proportional to the PC score series. Absolute correlations avoid arbitrary PCA signs and flag sign-reversed duplicates. This implementation uses absolute correlations where the paper gives a signed definition.

The PCA archive stores one vector per factor. Computing it with dense SVD can dominate runtime. A PCA pass does not guarantee the exact threshold. Compare `pairs.csv` across modes. Pairs are conditional on selection and do not estimate the error on all proposals.

## Daily data

```bash
python main.py --csv data/prices.csv --mode pca --cost-bps 10 --out results/custom
```

Use one row per trading date and symbol with consistent adjustment across all price fields.

```csv
date,symbol,open,high,low,close,volume,vwap
2023-01-03,AAA,100,104,99,102,125000,101.5
2023-01-03,BBB,53,54,50,51,97000,52
```

The snippet illustrates the schema. Supply a complete rectangular panel with at least ten symbols and enough dates for warmup, 20 usable training observations and ten test observations. Duplicate keys, missing values, nonpositive data and inconsistent daily ranges fail validation. No automatic forward filling. A fixed universe can introduce survivorship bias. For historical index studies, implement point-in-time membership and tradability first.

### Timing and portfolio assumptions

- Split dates chronologically 70/30. Discard the first five sessions per level of maximum depth. Purge training labels whose exits would cross the split.
- A signal after close t uses the return from open t+1 to open t+1+h. This delay changes the paper’s close-to-close target. Trailing features can use pre-split history.
- Daily IC and Rank IC include overlapping labels for h=5. ICIR is mean daily IC divided by its sample standard deviation, unannualized. Invalid or constant training exposures are rejected. Undefined selected exposures on test stop the run to prevent silent reselection.
- Average cross-sectionally standardized exposures with equal factor weights. Sort into five equal-count groups (sizes may differ by one, ties follow column order). Q5 owns the highest scores. Rebalance every h sessions without overlap. Each group is long-only and equally weighted at entry.
- Charge 10 bps per side by default on absolute weight changes after drift, including initial entry and terminal liquidation. Costs are deducted from period returns using a first-order turnover approximation. No slippage model, limit moves, trading suspensions or capacity constraints.

## Results

| File | Contents |
| --- | --- |
| config.json, summary.csv | Parameters, split, runtime, archive counts, mean test IC, redundancy and cumulative net Q5 return |
| archive.csv, search.csv | Formulas and signs, per-depth evaluations and replacements |
| root_genes.csv | Training IC of each selected formula and its immediate branches |
| factors.csv | Training and test IC, test Rank IC and ICIR |
| pairs.csv | Training-only exact and PCA similarity by selected rank |
| quintiles.csv | Signal, entry and exit dates, net period returns, NAV and Q5 traded fraction |

`above_005` counts archived formulas above 0.05 training IC under each mode’s own rule. Only exact mode enforces the full pairwise cutoff. A blank pair statistic means fewer than two selected factors. See [example summary](examples/day1.csv) and [example day-five results](examples/day5.csv).

The demo uses 280 synthetic business days and 40 assets. The generator deliberately embeds reversal in the next tradable return. The example files verify execution and expose weaknesses in PCA screening. They provide no evidence of market profitability or reproduction of the paper’s A-share results. Runtime varies by machine. For research, compare multiple seeds and rolling splits before drawing conclusions.

## Code guide

- `gp/data.py` builds and validates panels and forward labels.
- `gp/tree.py` defines immutable trees, evaluation, crossover and mutation.
- `gp/search.py` manages populations, archives and search budgets.
- `gp/metrics.py` computes similarity, diagnostics and quintile returns.
- `main.py` orchestrates train/test isolation and exports.

## Reference

Tianping Zhang, Yuanqi Li, Yifei Jin and Jian Li (2020). *AutoAlpha: an Efficient Hierarchical Evolutionary Algorithm for Mining Alpha Factors in Quantitative Investment*. [arXiv:2002.08245v2](https://arxiv.org/abs/2002.08245v2).
