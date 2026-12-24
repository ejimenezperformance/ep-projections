# Pre-registration: ep-projections

Written and committed **before** any model was fit or any test-season error was seen.
Only the 2025 leaderboard header was looked at (to confirm column names).

## Decision question
When a club projects next season for a hitter or pitcher, does adding Statcast quality-of-contact and
pitch-level skill measures to a Marcel-style projection reduce error, and when the two disagree, which one should it trust?

## Data
Baseball Savant custom leaderboards, regular season, 2015–2026, every player with at least 1 PA (hitters) or 1 batter faced (pitchers).
One row per player-season.

## Targets
- **Hitters:** wOBA in season *t* minus the league wOBA of season *t* (PA-weighted). Scored on players with ≥ 200 PA in *t*, weighted by PA in *t*.
- **Pitchers:** wOBA allowed in *t* minus league wOBA of *t*. Scored on pitchers with ≥ 200 batters faced (BF) in *t*, weighted by BF.
- Centering on the league removes run-environment changes (ball, rules) that neither method can know in advance.
- Secondary (reported, no decision rule): pitcher ERA minus league ERA, pitchers with ≥ 60 IP, weighted by IP.

## Eligibility
A player is projected for *t* if he had ≥ 100 PA (or BF) in *t*−1. Both methods are scored on exactly the same players.

## Baseline: Marcel-style
Tango's Marcel structure, applied to the league-centered rate:
- Hitters: seasons *t*−1, *t*−2, *t*−3 weighted 5/4/3 by PA, plus 1,200 PA at the league mean (0).
- Pitchers: weights 3/2/1 by BF, plus 1,200 BF at the league mean.
- Age (in *t*): multiply the projected **raw** rate by 1 + 0.006·(29 − age) if age < 29, else 1 − 0.003·(age − 29). Implemented on the centered rate as an additive shift of league wOBA × that factor.
- 2020 counts with its real PA (short season, low weight by construction).

## Statcast model
Ridge regression. Inputs, each computed with the same Marcel weights and regression to the league mean:
- Hitters: centered wOBA, centered xwOBA, K%, BB%, barrel%, hard-hit%, average EV, average launch angle, sweet-spot%, whiff%, chase%, sprint speed; plus the Marcel projection, age, age², log of weighted PA.
- Pitchers: centered wOBA allowed, centered xwOBA allowed, K%, BB%, whiff%, barrel% allowed, hard-hit% allowed, GB%, chase%, fastball velocity, share of games started; plus the Marcel projection, age, age², log of weighted BF.
- Missing inputs (e.g. no sprint speed) are filled with the league mean of that season and flagged.
- Ridge penalty chosen by leave-one-season-out CV **inside** the training seasons only.

## Out-of-sample test
- Test seasons: 2021, 2022, 2023, 2024, 2025, 2026. For each, train on all target seasons before it (2016 onward, 2020 excluded as a target).
- Primary metric: PA- (BF-) weighted RMSE, pooled over the six test seasons.
- Uncertainty: paired bootstrap, resampling **players** (all of a player's test seasons together), 2,000 draws.

## Hypotheses and decision rules
| | Hypothesis | `CONFIRMED` if |
|:--|:--|:--|
| H1 | Statcast model has lower error than Marcel for hitters | 95% CI of (Marcel − model) RMSE excludes 0 **and** improvement ≥ 2% |
| H2 | Same for pitchers | same rule |
| H3 | The gain is larger for players with short histories (weighted PA/BF below the median) | 95% CI of (gain short − gain long) excludes 0 |
| H4 | When the two disagree most (top 10% of absolute difference), the model is closer to the actual result more than half the time | one-sided binomial p < 0.05, for hitters and pitchers separately |

Results that fail a rule are reported as `NOT CONFIRMED`, with the estimate.

## Outputs fixed in advance
- 2027 projections for every eligible hitter and pitcher, with 80% intervals from the empirical test-season residuals of players with similar history length.
- The 2027 players where the two methods disagree most, in both directions.

## Known-answer checks before real data
Synthetic players with a true talent: when xwOBA carries real signal the model must beat Marcel; when xwOBA is pure noise it must not.

## Addendum (before any real-data fit, after the synthetic checks)
The synthetic checks showed that a ridge model can beat raw Marcel **without any Statcast signal**, only by
re-tuning how much Marcel regresses and how it ages players. Crediting that to Statcast would be wrong.
So every hypothesis is also scored against a **recalibrated Marcel**: the same ridge model, same training
seasons and penalty search, fed only the Marcel wOBA blend, the Marcel projection, age, age² and playing time.

| | Hypothesis | `CONFIRMED` if |
|:--|:--|:--|
| H1b | Statcast model beats recalibrated Marcel (hitters) | same rule as H1 |
| H2b | Same for pitchers | same rule as H2 |

H1/H2 (vs. raw Marcel) stay as written. The headline claim about **Statcast** rests on H1b/H2b.
