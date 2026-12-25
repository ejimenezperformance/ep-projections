# EP Projections: does Statcast improve a Marcel projection?

**Headline: adding Statcast skill measures to a Marcel-style projection cut next-season error by 5.7% for hitters and 7.2% for pitchers, across six seasons it never saw. Against the strictest baseline (the same model without Statcast), the gain is 4.1% and 5.7%. When the two disagree most, Statcast was closer to the real result in about two of every three cases.**

![Projection error by method](figures/projection_error.png)

**Decision question:** when a club projects next season for a hitter or pitcher, should it add Statcast to a Marcel-style projection, and when the two disagree, which one should it trust?

| Test (out of sample, 2021–2026) | Hitters | Pitchers |
|:--|:--|:--|
| Error, Marcel (wOBA points) | 31.1 | 32.8 |
| Error, Marcel + Statcast | **29.3** | **30.5** |
| H1/H2 · Gain vs Marcel (95% CI) | 5.7% (4.4–6.9) `CONFIRMED` | 7.2% (5.4–9.1) `CONFIRMED` |
| H1b/H2b · Gain vs recalibrated Marcel (95% CI) | 4.1% (2.6–5.5) `CONFIRMED` | 5.7% (4.0–7.5) `CONFIRMED` |
| H4 · Biggest disagreements: Statcast closer | 124 of 176 (70%), p < 0.001 `CONFIRMED` | 104 of 157 (66%), p < 0.001 `CONFIRMED` |
| H4 vs recalibrated Marcel | 111 of 176 (63%), p < 0.001 `CONFIRMED` | 99 of 157 (63%), p < 0.001 `CONFIRMED` |
| H3 · Larger gain for short histories | vs Marcel: 8.0% vs 3.7%, `CONFIRMED`; vs recalibrated: `NOT CONFIRMED` | `NOT CONFIRMED` |

1,753 hitter-seasons (590 hitters) and 1,570 pitcher-seasons (653 pitchers). Each test season was predicted only from seasons before it.

## Findings

1. **Statcast adds real information, beyond re-tuning Marcel (`CONFIRMED`).** A model can beat Marcel without Statcast, just by learning how much to regress and how to age players. That part (the "recalibrated Marcel") is worth about 1.6% here. Statcast adds **4.1%** for hitters and **5.7%** for pitchers on top of it. The gain shows up in every test season, for both groups.

2. **Trust Statcast in the big disagreements (`CONFIRMED`).** In the 10% of cases where the projections differed most (16+ wOBA points for hitters, 22+ for pitchers), Statcast was closer to what happened **70%** of the time for hitters and **66%** for pitchers. Against the recalibrated baseline it was **63%** for both. *Practical rule:* when the two disagree by that much, lean toward the Statcast projection.

3. **Where the gain comes from differs by role (exploratory, not pre-registered).** I removed one group of inputs at a time and reran the full test (`output/ablation.csv`).
   - **Hitters:** contact quality (barrel%, hard-hit%, exit velocity, launch angle, sweet spot) carries the most. Removing it cuts the gain from 4.1% to 3.3%.
   - **Pitchers:** strikeouts and walks (K%, BB%, whiff%, chase%) carry the most: 5.7% → 4.0%. xwOBA allowed adds nothing once those are in.
   - `INTERPRETATION`: for pitchers, missing bats is more stable than the quality of contact allowed. For hitters, how hard and how well they hit the ball is more stable than their results.

4. **Pitcher ERA follows the same pattern (secondary, no decision rule).** For pitchers with 60+ IP, the correlation with next-season ERA (vs league) rose from **0.32** with Marcel to **0.46** with the Statcast model (n = 1,244).

5. **Short histories:** against raw Marcel, hitters with little history gained more (8.0% vs 3.7%, `CONFIRMED`). Against the recalibrated baseline the difference was not significant, so it is mostly better regression, not Statcast.

## 2027 projections

`output/projections_2027_hitters.csv` (465 hitters) and `output/projections_2027_pitchers.csv` (517 pitchers). Each file has Marcel, recalibrated Marcel, the Statcast model, an 80% interval and the gap between methods. Values are wOBA (allowed, for pitchers), assuming the 2027 league level equals 2026.

**Largest disagreements, regulars with 300+ PA/BF in 2026** (full lists in `output/disagreements_2027_*.csv`):

| Hitters: Statcast higher | gap | Hitters: Statcast lower | gap |
|:--|--:|:--|--:|
| Lars Nootbaar | +22 | TJ Rumfield | −43 |
| Dylan Crews | +18 | Nick Kurtz | −28 |
| Austin Riley | +17 | Luke Keaschall | −26 |
| Trent Grisham | +16 | Nolan Arenado | −25 |
| Oneil Cruz | +16 | Jose Altuve | −25 |

| Pitchers: Statcast projects better | gap | Pitchers: Statcast projects worse | gap |
|:--|--:|:--|--:|
| Tanner Gordon | −37 | Randy Vásquez | +27 |
| Jack Perkins | −27 | Trey Yesavage | +27 |
| Ryan Zeferjahn | −24 | Michael McGreevy | +26 |
| Yohan Ramírez | −24 | Yoshinobu Yamamoto | +25 |
| Aaron Ashby | −24 | Shane McClanahan | +25 |

Gaps are in wOBA points (Statcast minus Marcel). For pitchers, negative means fewer runs allowed. These are the cases the backtest says to watch. They are not certainties: Statcast was wrong in about a third of such cases.

## Method

- **Data:** Baseball Savant custom leaderboards, regular season 2015–2026, one row per player-season (`src/pull_data.py`).
- **Target:** wOBA (hitters) or wOBA allowed (pitchers) minus that season's league average. Scored on players with 200+ PA/BF in the target season, weighted by PA/BF. Projected if they had 100+ PA/BF the season before.
- **Marcel-style baseline:** 5/4/3 (hitters) or 3/2/1 (pitchers) season weights by playing time, 1,200 PA/BF of regression to the league mean, Marcel age step.
- **Recalibrated Marcel:** ridge regression on the Marcel blend, the Marcel projection, age, age² and playing time.
- **Statcast model:** the same ridge, plus Marcel-weighted, regressed blends of the Statcast inputs listed in `PREREGISTRATION.md`. The penalty is chosen by leave-one-season-out CV inside the training seasons only.
- **Test:** each of 2021–2026 is predicted from a model trained only on earlier target seasons (2016 onward; 2020 excluded as a target). Paired bootstrap over players, 2,000 draws.
- **Pre-registration:** `PREREGISTRATION.md` was committed before any model was fit. The addendum (recalibrated-Marcel comparator) was committed after the synthetic checks and before the real data was run. The git history shows the order.
- **Known-answer tests** (`tests/`, 6): synthetic leagues where xwOBA has real signal (the model must win) or is pure noise (it must not). They also check the Marcel arithmetic, the direction of the age step and innings parsing. These tests are what exposed the recalibration issue.

```bash
pip install -r requirements.txt
python src/pull_data.py
cd src && python run.py && python ablation.py && python figure.py
python -m pytest tests -q
```

## Data notes and corrections
- **Pitchers batting before the universal DH (2015–2021)** are removed from the hitter league mean, so the league level does not jump in 2022.
- **Duplicate rows:** Savant lists Pat Venditte (switch-pitcher) twice in each season. Duplicates are dropped.
- **Age step for pitchers:** because lower wOBA allowed is better, the Marcel age step is applied in the opposite direction for pitchers. The pre-registration did not spell this out.

## Limitations
- **Rate only, not playing time.** The projections assume the player plays. Players who lost their job or were injured are not scored, for either method.
- **xwOBA is defined today.** Savant computes xwOBA for past seasons with its current model, which may use information from later years. The ablation shows xwOBA adds little here, so the effect on the result should be small.
- **League level for 2027** is set equal to 2026.
- **The 80% intervals** come from the test-season errors of players with similar history length. They do not account for how much a player will play in 2027.
- **This is a Marcel-style implementation on wOBA,** not Tango's official Marcel, which projects each component (HR, BB, ...) separately.
- **Professional projection systems** (Steamer, ZiPS, THE BAT) were not compared. FanGraphs keeps their historical preseason projections (Steamer since 2012, ZiPS since 2010), but for paying members only, and they cannot be redistributed here. Steamer and ZiPS are expected to be at least as accurate as this model; the test in this repo is built so they can be added as two more columns.

## References
- Tango, T. (2004). *Marcel the Monkey Forecasting System.* tangotiger.net.
- Baseball Savant. Expected statistics (xwOBA) and custom leaderboards. baseballsavant.mlb.com.

---

# Proyecciones EP: ¿Statcast mejora una proyección Marcel? (ES)

**Titular: agregar medidas de Statcast a una proyección estilo Marcel redujo el error de la siguiente temporada un 5.7% en bateadores y un 7.2% en pitchers, en seis temporadas que el modelo no vio. Contra la línea base más exigente (el mismo modelo sin Statcast), la mejora es de 4.1% y 5.7%. Cuando los dos métodos difieren más, Statcast estuvo más cerca del resultado real en cerca de dos de cada tres casos.**

**Pregunta de decisión:** cuando un equipo proyecta la próxima temporada de un bateador o un pitcher, ¿debe agregar Statcast a una proyección Marcel? Y cuando los dos no coinciden, ¿a cuál creerle?

## Hallazgos
1. **Statcast aporta información real, más allá de reajustar Marcel (`CONFIRMED`).**
   - Un modelo puede ganarle a Marcel sin Statcast, solo ajustando cuánto regresar al promedio y cómo envejecer a los jugadores. Eso vale cerca de 1.6%.
   - Encima de eso, Statcast agrega **4.1%** en bateadores y **5.7%** en pitchers, en todas las temporadas de prueba.
2. **En los desacuerdos grandes, hay que creerle a Statcast (`CONFIRMED`).**
   - En el 10% de los casos con más diferencia, Statcast acertó más el **70%** de las veces en bateadores y el **66%** en pitchers.
   - Contra la línea base reajustada, acertó más el **63%** en los dos grupos.
3. **De dónde viene la mejora (exploratorio, no prerregistrado):**
   - En bateadores, de la calidad del contacto: barrel%, hard-hit%, velocidad de salida y ángulo.
   - En pitchers, de ponches y bases por bolas: K%, BB%, whiff% y chase%. El xwOBA permitido no agrega nada.
4. **ERA de pitchers (secundario):** la correlación con la ERA de la siguiente temporada subió de 0.32 con Marcel a 0.46 con el modelo.
5. **Historial corto:** contra Marcel, los bateadores con poco historial mejoraron más (8.0% contra 3.7%). Contra la línea base reajustada, la diferencia no fue significativa.

## Proyecciones 2027
- Los archivos tienen 465 bateadores y 517 pitchers, con un intervalo del 80% y la diferencia entre métodos.
- Las tablas de arriba muestran los jugadores donde los dos métodos más difieren. Son los casos a vigilar, no certezas: Statcast falló en cerca de un tercio de esos casos.

## Limitaciones
- Solo se proyecta el rendimiento por turno, no el tiempo de juego.
- El xwOBA de temporadas pasadas se calcula con el modelo actual de Savant.
- Para 2027 se asume el mismo nivel de liga que en 2026.
- No se comparó contra Steamer, ZiPS ni THE BAT. FanGraphs guarda sus proyecciones históricas de pretemporada, pero solo para miembros de pago, y no se pueden redistribuir aquí. Se espera que Steamer y ZiPS sean por lo menos tan precisos como este modelo; la prueba del repo está armada para agregarlos como dos columnas más.

---
*Emerson Jimenez · Emerson Performance · https://ejimenezperformance.github.io*
