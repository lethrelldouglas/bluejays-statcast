# Blue Jays 2026: Who Hit Better (or Worse) Than Their Contact Deserved?

An expected-outcome model for batted balls, built from scratch on every ball put in play in the 2026 MLB regular season (Statcast, 124,611 batted balls), and used to separate the Blue Jays hitters' quality of contact from their luck.

Slides (4 pages): [Blue-Jays-2026-Contact-Analysis.pdf](Blue-Jays-2026-Contact-Analysis.pdf)

![Blue Jays hitters, actual vs expected](figures/3_jays_hitters.png)

## The question

A hitter's results on contact mix two things: how well he hit the ball, and what happened after it left the bat (defence, positioning, the park, luck). The first tends to carry forward to next season. The second mostly doesn't. Separating them tells a front office which hot and cold seasons are likely to last.

## Method

1. **Data.** Every batted ball from the 2026 regular season, downloaded week by week from Baseball Savant's public Statcast export (`fetch_data.py`). Sacrifice bunts (682) and balls with missing tracking data (560) are removed, leaving 123,369.
2. **Target.** Each ball is an out, single, double, triple or home run. Errors and fielder's choices count as outs. Each outcome is weighted by its average 2026 wOBA value, taken from the same data (out 0.015, single 0.90, double 1.25, triple 1.60, home run 2.00). The out weight isn't exactly zero because Statcast credits reaching on an error or a fielder's choice with 0.90.
3. **Model.** A gradient-boosted classifier predicts the probability of each outcome from exit velocity, launch angle and the ball's direction (pulled, centre or opposite field). Expected wOBA on contact is the sum of those probabilities times their weights.
4. **Honest evaluation.** Every prediction is out-of-fold: 5-fold cross-validation grouped by game, so no ball is scored by a model that saw it, or saw another ball from the same game.

| Model | Log loss | Hit AUC |
|---|---|---|
| Logistic regression, exit velocity + launch angle | 0.708 | 0.776 |
| Gradient boosting, exit velocity + launch angle | 0.560 | 0.871 |
| **Gradient boosting + pulled / centre / opposite field (final)** | **0.526** | **0.888** |
| ~~Gradient boosting + exact spray angle~~ (rejected) | 0.447 | 0.913 |

**Why boosting wins here.** In my [soccer xG model](https://github.com/lethrelldouglas/soccer-xg-model) a logistic regression beat gradient boosting. Here it loses badly, because the link between exit velocity, launch angle and hits isn't smooth: weak bloopers at 65–70 mph fall in, 95 mph fly balls are caught, and 105 mph fly balls leave the park (see the chart below).

**Why the best-scoring model was rejected.** Statcast records a batted ball's position where it was *fielded*. A ball logged exactly where the centre fielder stands was almost always caught, so the exact angle partly gives away the answer. That model scores best (AUC 0.913) but is leaking the outcome. The final model only uses the broad direction (pulled, centre, opposite field), which carries real information (pulled fly balls become home runs more often) without revealing where the fielders were.

![Hit probability by exit velocity and launch angle](figures/1_hit_probability.png)

## Checking it against Statcast

- Per batted ball, my expected wOBA correlates with Statcast's own `estimated_woba_using_speedangle` at **r = 0.92**.
- Per hitter (405 hitters with 100+ batted balls), the correlation is **r = 0.965**.
- Against what hitters actually did, my numbers track slightly closer than Statcast's (**r = 0.832 vs 0.818**), probably because Statcast's version doesn't use direction.
- Calibration is close to perfect across the whole range:

![Calibration](figures/2_calibration.png)

## Blue Jays findings (2026, wOBA on contact, hitters with 100+ batted balls)

| Hitter | Batted balls | Actual | Expected | Difference | Hard-hit % |
|---|---|---|---|---|---|
| Vladimir Guerrero Jr. | 467 | .319 | .362 | **−.043** | 44% |
| Jesús Sánchez | 203 | .385 | .415 | −.030 | 46% |
| Alejandro Kirk | 240 | .350 | .373 | −.023 | 39% |
| Brandon Valenzuela | 171 | .371 | .388 | −.017 | 39% |
| Kazuma Okamoto | 387 | .433 | .434 | −.001 | 44% |
| George Springer | 369 | .365 | .344 | +.021 | 39% |
| Ernie Clement | 538 | .309 | .285 | +.024 | 21% |
| Brett Bateman | 123 | .424 | .342 | **+.082** | 20% |

(Full table in `results/jays_hitters.csv`.)

- **Vladimir Guerrero Jr. was the unluckiest regular on the team.** He hit the ball hard (44% of batted balls at 95+ mph) but got 43 points of wOBA less on contact than that contact usually earns. Statcast's own numbers agree he under-performed. This is the profile of a hitter whose 2026 results understate his true level.
- **Kazuma Okamoto earned his results.** The best contact on the team (.434 expected) and results that matched it exactly.
- **Brett Bateman's season is the one to be careful with.** The biggest over-performance (+82 points) came on weak contact (82.6 mph average, 20% hard-hit) and only 123 batted balls. Expect regression.
- **Ernie Clement** also out-hit soft contact (21% hard-hit), over a full season, so his number is more trustworthy than Bateman's, but still above what his contact supports.
- **As a team, the Jays got exactly what their contact deserved:** .349 actual and .349 expected, 12th of 30 teams in "luck".
- **Colorado tops the league in out-hitting its contact.** That's the Coors Field effect, which this model doesn't account for, and a good sign that adding park factors is the right next step.

![Every team, actual minus expected](figures/4_teams.png)

## Limitations

- **wOBA on contact only.** Strikeouts and walks aren't batted balls, so this says nothing about plate discipline.
- **No sprint speed or park.** Fast runners beat out more grounders, and some parks turn fly balls into home runs. Both would improve the model; neither is in this version.
- **Small samples.** 100–200 batted balls is a noisy sample. Treat the differences as a starting point for video and scouting, not a conclusion.
- **One season.** The model is trained and evaluated within 2026. The natural next test is whether expected wOBA predicts 2027 results better than actual wOBA does.

## Run it

```bash
pip install -r requirements.txt
python fetch_data.py   # downloads ~125k batted balls from Baseball Savant (about 3 minutes)
python analysis.py     # trains the models, writes figures/ and results/
```

Data: [Baseball Savant](https://baseballsavant.mlb.com/) Statcast search export (public). Built by Lethrell Douglas.
