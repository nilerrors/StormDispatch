# Emergency Response Decision-Support System

A decision-support system that assigns emergency responders to incidents and plans their routes through a city
graph after a severe storm. Road conditions are uncertain and incidents become known only when they are released.
Incidents can need several skills (served by a team), and responders work in shifts.
Practicum project for Artificial Intelligence (University of Antwerp).

## Requirements and installation

Python 3.9 or newer (tested with 3.12). The planner uses only the standard library; the demand predictor (the
learning component) uses numpy. pytest 7 or newer is needed to run the tests.

```
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The supplied incident generator (`incident_generator.py`, `demand_process.py`, see `GENERATOR_README.md`) and the
fixed city (`city/`) are in the repository root. Generated days are not committed: the same seed, split and day
always reproduce the same incidents.

```
python incident_generator.py --seed 42 --training 96 --validation 24 --output Generated
python incident_generator.py --seed 73 --evaluation 8 --output Evaluation
python incident_generator.py --seed 2027 --evaluation 8 --output Evaluation2
```

### Reproducing every result in one command

```
python -m experiments.reproduce              # or: --jobs 8, --steps validation evaluation2, --retrain
```

This makes everything in `results/` and `models/` again, also from a checkout without `Generated/`, `Evaluation/`,
`Evaluation2/`, `results/` or `models/`. In order: generate the missing day sets (seeds 42, 73 and 2027); train the
predictor if `models/demand_mlp.npz` is missing (or with `--retrain`); the predictor errors on both evaluation sets
(`results/predictor/`); teams versus single responders (`results/teams_on`, `teams_off`, `teams_comparison.md`); the
critical_weight validation (`results/validation/`); the first evaluation with critical_weight 3, as it was run
(`results/evaluation1/`); the final evaluation (`results/evaluation2/`); and the analyses (`results/analysis/`). Every
step logs to `results/logs/<step>.log`. Each step is one of the commands in the sections below.

The planner is deterministic: from a clean checkout with `results/` and `models/` deleted, all plans, statistics,
move files, comparisons and analyses came out byte for byte the same; only runtimes and the recorded git commit differ.
Retraining on another machine changes the weights only in the last digits (about 1e-15, a different floating-point
library), and gave the same plans on every day.

`tests/data/` holds the three small Assignment 1 scenarios used by the tests (another folder can be given with the
environment variable `ERS_SCENARIOS_DIR`).

## Running a scenario

```
python run.py Scenarios/Scenario1
```

By default the system repositions idle responders with the trained demand predictor (see Demand predictor below).
That model belongs to the Assignment 2 city: for a scenario of another city, such as the Assignment 1 scenarios in
`tests/data/`, run without repositioning:

```
python run.py tests/data/Scenario1 --config configs/no_reposition.json
```

A generated day can also run without writing a folder: the incidents then come straight from the supplied
`IncidentGenerator` (scenario_dir is the city folder; `--generator-dir` defaults to its parent, the repository root):

```
python run.py city --day 0 --split training --seed 42
```

A scenario folder contains `city_graph.json`, `responders.csv`, `incidents.csv`, `road_reports.csv`,
`observed_traffic.csv`, `road_probabilities.json` and `traffic_probabilities.json`, and optionally `shifts.csv`
(`responder_id,shift_start,shift_end`, on-duty intervals [start, end) in seconds; without it every responder is
always on duty). Running `run.py` writes
`plan.json`, `statistics.txt` and, with repositioning, `repositions.json` (to the current folder, or to
`--output-dir`), prints the statistics, and then checks the plan with an independent validator.

| Option | Meaning |
|---|---|
| `--output-dir DIR` | where `plan.json` and `statistics.txt` are written |
| `--config FILE` | JSON file with parameter values (see Configuration) |
| `--set KEY=VALUE` | override one parameter, for example `--set deadline_mode=soft`; repeatable |
| `--day N` | run generated day N (zero-based) from the generator instead of an `incidents.csv` |
| `--split`, `--seed`, `--demand-scale` | which generated day: `training`, `validation` or `evaluation`; master seed (42); demand scale (1.0) |
| `--generator-dir DIR` | folder with `incident_generator.py` (default: the parent of scenario_dir) |

Exit code 0: success. 1: bad configuration or scenario files. 2: the validator found errors (the output files are kept).

## Output files

`plan.json` is a list of assignments, sorted by start time:

```
[ {"responder_id": "R1", "incident_id": "I2", "path": ["N1", "H1", "N2"], "time": 0.0}, ... ]
```

- `time` is the departure time in seconds: the moment the responder starts moving. It is never before the incident
  appears or before the responder is free.
- `path` starts at the responder's position at that time and ends at the incident's node. A responder that is already
  at the incident has a path of one node.

`statistics.txt` contains the required lines (incidents handled, responders used, average response time, deadlines met)
and extra lines (incidents unhandled, handled late, assignments on relaxed routes, incidents served by a team, total
wait for teammates on scene, average release delay, unhandled reasons) followed by the parameters the estimates depend
on. Definitions:

- Time unit: seconds. Team arrival = arrival of the last member (work starts then). Response time = team arrival minus
  incident timestamp, averaged over handled incidents only.
- Deadlines met (%) = handled incidents whose team arrives within the deadline, divided by ALL incidents. An unhandled
  incident counts as missed. Arriving exactly on the deadline counts as met (tolerance `deadline_tolerance`).
- In hard deadline mode "handled late" is zero by construction, and the file says so.
- Wait for teammates = per member, team arrival minus its own arrival (idle time on scene), summed.
- Release delay = release time minus incident timestamp, averaged over all incidents (at most `release_step`).
- Unhandled reasons: `NO_CAPABLE` (the responders together lack a skill), `NO_ROUTE`, `DEADLINE` (hard mode: every team
  arrives late), `OFF_DUTY` (no team can finish the job inside its shifts that day).
- All values are estimates under the planner's belief model, not predictions of reality.

## Configuration

Every parameter lives in `ers/config.py`. Values come from the defaults, then from a JSON file (`--config`), then from
`--set` overrides (later wins). Invalid values stop the run with a message. Examples are in `configs/`:
`default.json` (all defaults), `soft_deadlines.json`, `no_traffic_effect.json`, `no_relaxation_on_late_routes.json`,
`priority_major.json`, `pricing_free_flow.json`, `pricing_expected_all.json`, `single_responder_only.json`
(no teams: the single-responder baseline for multi-skill incidents), `no_reposition.json` (the baseline: no
repositioning; also needed for scenarios of another city) and `reposition_historical.json` (repositioning with the
historical lookup table, the ablation).

| Parameter | Default | Meaning |
|---|---|---|
| `deadline_mode` | `hard` | `hard`: a responder is eligible only if its estimated arrival is within the deadline. `soft`: late service is allowed |
| `deadline_tolerance` | `1e-9` | seconds; the one tolerance used by planner, validator and statistics |
| `threshold_levels` | `[0.3, 0.6, 0.9]` | a road is excluded at a level if its P(Blocked) is at least the level; levels are tried in order |
| `relax_on_deadline` | `true` | try the next level also when routes exist but all arrive late (false: only when no route exists) |
| `pricing_mode` | `expected_evidence_only` | `expected_evidence_only`, `expected_all` or `free_flow` (see below) |
| `status_multipliers` | Open 1.0, Congested 1.5 | travel time factor per road status |
| `traffic_multipliers` | Low 1.0, Medium 1.1, High 1.25 | assumed travel time factor per traffic level |
| `unreported_weather_mode` | `prior` | weather of roads without reports (only `prior` is implemented) |
| `enumeration_cap` | `1000000` | most consistent complete assignments (counted, not all tried) a decision moment may have for the exact allocation |
| `allocation_mode` | `auto` | `auto`, `exact_only` (error above the cap) or `staged_only` |
| `objective_order` | `metric_major` | `metric_major`: waits of all classes first. `priority_major`: class by class, Critical first |
| `wait_tiebreak_latest_deadline` | `true` | among equal waits, the incidents with the latest deadlines wait |
| `compare_decimals` | `9` | rounding of response time totals before they are compared |
| `allow_teams` | `true` | an incident may be served by a team whose skills together cover it. `false`: only a responder with every required skill |
| `max_team_options` | `5` | multi-member teams kept per incident after ranking (single responders are always kept) |
| `release_step` | `60` | seconds between release checks: an incident is seen at most this long after its timestamp |
| `day_end` | `43200` | last release check (12 hours); a run stops after it once nothing is open. A later incident is an error |
| `reposition` | `mlp` | move idle responders towards predicted demand: `mlp` (the trained predictor), `historical` (its lookup table, the ablation) or `off` (the baseline) |
| `demand_model` | `models/demand_mlp.npz` | the trained predictor, written by `experiments/train_demand.py` |
| `critical_weight` | `10.0` | zone pressure = predicted incidents + this weight times predicted Critical incidents (see Choosing critical_weight) |
| `min_move_gain` | `2.0` | a responder moves only if the predicted incidents per responder gain at least this much |
| `max_move_time` | `600` | seconds: the longest trip a move may take |
| `risk_flag_threshold` | `0.2` | validator risk summary: roads with reports above this P(Blocked) are flagged |
| `validate_after_run` | `true` | run the validator after `run.py` |
| `output_dir` | `.` | where the output files go |

Pricing modes: `free_flow` prices every road at distance / speed. `expected_evidence_only` multiplies by the expected
status multiplier only for roads with reports, and by the expected traffic multiplier only for roads with a traffic
sequence; other roads stay at free flow. `expected_all` applies expected multipliers to every road (weather prior and
initial traffic distribution as fallback). In every mode the exclusion of roads uses P(Blocked), which comes from the
reports, or from the weather prior for roads without reports.

## How it works

`run.py` loads the scenario and gives the planner a copy WITHOUT incidents. The event loop then asks the incident
source (a replayed `incidents.csv` or the live generator) for released incidents with `release_until(t)`.

1. Beliefs (built once): P(Status) of every directed road by Bayesian inference, and the traffic belief by filtering.
2. Costs and exclusion: road time = free-flow time * status multiplier * traffic multiplier; a road is excluded by P(Blocked).
3. Routing: cheapest route from a responder's position to an incident at an exclusion level.
4. Decision moments: every `release_step` seconds up to `day_end`, and, while incidents are open, when a responder
   becomes free or starts a shift. New incidents are released at every moment.
5. Eligibility: for every open incident, the minimal teams whose skills cover it, with a route at an exclusion level,
   scheduled so the job fits inside every member's shift, and (hard mode) arriving before the deadline.
6. Allocation: a CSP chooses one team or WAIT per incident, with no responder in two teams.
7. Only teams that have started (first member left) are frozen and written to `plan.json`, one entry per member; the
   others are decided again at the next moment.
8. An incident with no eligible team at any exclusion level is unhandled, permanently. Responders stay at the
   incident after serving it and are free again when the work is done (team arrival + handling time).

| Module | Role |
|---|---|
| `ers/config.py`, `models.py`, `loading.py` | parameters, data classes, reading scenario folders (including shifts) |
| `ers/shifts.py` | on-duty intervals: on duty, next shift, does a job fit in one shift |
| `ers/releases.py` | incident sources with `release_until`: CSV replay and the live generator |
| `ers/status_belief.py` | road status belief (inference by enumeration) |
| `ers/traffic_belief.py` | traffic belief (forward algorithm) |
| `ers/belief_model.py` | per-road costs, exclusion and pricing |
| `ers/routing.py` | uniform cost search with graph search, cached |
| `ers/eligibility.py` | minimal covering teams, routes, shift scheduling and deadline checks with relaxation |
| `ers/allocation.py` | constraint satisfaction problem solved by backtracking search |
| `ers/planner.py`, `simulation.py`, `pipeline.py` | one decision moment, the event loop, the full pipeline |
| `ers/plan_io.py`, `stats.py` | `plan.json` and `statistics.txt` |
| `ers/validator.py` | independent plan validator (plan.json, and repositions.json when given) |
| `ers/zones.py`, `demand.py`, `mlp.py` | zones, demand features and targets, the neural network (numpy) |
| `ers/reposition.py` | moving idle responders towards predicted demand |

## Course algorithms used

| Component | Algorithm | Considered and rejected |
|---|---|---|
| Route search | uniform cost search with graph search | DFS, BFS, iterative deepening, greedy (not cost optimal); A* (needs a consistent heuristic, no gain at this size) |
| Road status | inference by enumeration over the Bayes net Weather, Status, Reports | variable elimination (no gain), all sampling methods (approximate), backdoor adjustment |
| Traffic level | forward algorithm (elapse and observation update) | Viterbi, particle filtering, Kalman filter |
| Allocation | backtracking search over a CSP, with branch and bound (a subtree is skipped only if a lower bound on its objective is already worse than the best assignment found, so the result is the same as trying every assignment); staged solving above the cap; skills and shifts are unary constraints, pruned from the domains before search (node consistency) | forward checking, MRV, LCV, arc consistency (speed-ups), min-conflicts, tree-structured CSP, cutset conditioning |
| Risk evaluation | none in the planner (closed-form product) | expectimax, minimax and the other adversarial methods |

## Key assumptions

- Units: metres, metres per second, seconds. Roads are directed and each has its own status.
- Reports are independent given the true status; roads are independent of each other; the weather of a road is the weather in its reports.
- Roads without reports use the weather prior (P(Blocked) = 0.135 with the given tables) for exclusion but are priced at free flow in the default pricing mode.
- The traffic multipliers are assumptions of this project, not given data. The traffic belief is the filtered belief after the last observation and does not evolve during a run.
- An incident may need several skills. It is served by a minimal team whose skills together cover it; work starts when
  the last member arrives and every member is free at team arrival + duration. One incident at a time per responder.
  A responder that is busy or off duty can be assigned in advance and starts when it is free and on duty.
- Incident releases: the simulation never knows when the next incident comes. At every decision moment, and at least
  every `release_step` seconds (default 60), it asks the incident source for new incidents with `release_until(t)`
  (the generator's interface; a CSV is replayed with the same rule). An incident is seen at most `release_step`
  seconds after its timestamp; statistics.txt reports the average delay. The validator checks starts against the
  timestamps, not against the release moments.
- Shifts: a job must fit inside one shift of every member, from its departure until the work is done (no overtime).
  A responder going off duty stays where it last was. Incidents that no team can finish on duty today are unhandled
  with reason `OFF_DUTY`.
- Priority is strictly lexicographic (Critical first); there are no numeric weights. With equal response times fewer
  team members win; exact ties go to the lowest member ids.
- Incidents are unknown until released. The planner receives no incident list, and a test deletes later incidents to prove that earlier decisions do not change.

## Demand predictor (learning component)

A small neural network (`ers/mlp.py`, one hidden layer, written in numpy) predicts for every zone how many incidents,
and how many Critical incidents, will appear in the next hour (`ers/demand.py`). Zones are a 4 x 4 grid over the node
coordinates (`ers/zones.py`). The inputs use only incidents released up to that moment: hour of the day, and per zone
the counts of the last 30 and 60 minutes, today's rate and the Critical counts.

```
python -m experiments.train_demand train Generated --out models/demand_mlp.npz
python -m experiments.train_demand report models/demand_mlp.npz Evaluation --split evaluation
```

`train` builds samples every 10 minutes of the 96 training days, normalises the inputs with the training mean and
standard deviation, trains with mini-batch gradient descent on the quadratic loss, and keeps the epoch with the lowest
loss on the 24 validation days (early stopping). It writes `models/demand_mlp.npz` (weights, normalisation, settings,
and the historical lookup table) and `models/demand_mlp.json` (command, git commit, hyperparameters, training history
and validation errors). `report` gives the errors of the frozen model on other days. Both compare the network with three
simple predictors: the zone's count in the last hour, its rate so far today, and its mean at that hour over the
training days. `report` also prints the mean target per zone output: the generator draws arrivals with exponential
gaps at a rate that is constant within a phase, so a count is close to Poisson given its rate, and then no predictor
can have a lower mean squared error than the mean count (the variance of a Poisson count equals its mean).

The prediction drives one decision: repositioning (`ers/reposition.py`, on by default).
After every decision moment, a responder that is free, on duty and not chosen for an incident may move to the anchor
node of another zone (the node nearest the zone's centre). Each zone has a pressure: predicted incidents plus
`critical_weight` times predicted Critical incidents in the next hour. A responder moves when the pressure per on-duty
responder in the other zone, counting itself, exceeds that of its own zone by at least `min_move_gain`, the trip takes
at most `max_move_time` and fits in its shift. A move is a trip like any other: the responder is busy until it arrives.
Moves are written to `repositions.json` (`responder_id`, `path`, `time`), because `plan.json` holds responder-incident
assignments only; the validator replays both files together (`python -m ers.validator DAY plan.json --moves
repositions.json`). With `reposition` off (`configs/no_reposition.json`) the system is the baseline: no file, and the
same plan as the `baseline` tag.

The model file stores a fingerprint of the city it was trained on (node ids and coordinates). Loading it for another
city stops with an error, because its zones and demand patterns would not apply there.

### Choosing critical_weight

`critical_weight` decides how strongly predicted Critical incidents steer the moves. It was first 3.0 and is now 10.0.
The history, in order:

1. `critical_weight` 3 and `min_move_gain` 2 were set by hand and only looked at on the first 6 validation days
   (Scenario97 to 102); no other values were run there. `min_move_gain` has not been tuned since.
2. The first evaluation (8 evaluation days, seed 73, in `results/evaluation1/`) showed that repositioning with these
   settings hurt Critical incidents: 41.8 % met without repositioning, 35.1 % with it, worse on 7 of the 8 days, while
   High and Medium improved slightly.
3. The settings were then compared again on 12 validation days that had not been used for tuning (Scenario103 to 114),
   and checked on the last 6 (Scenario115 to 120). The evaluation days were not used for this choice.
4. Because the first evaluation days have been seen, the final evaluation uses new held-out days (seed 2027).

The comparison (all runs validated; differences are paired per day, so day-to-day variation in demand cancels out)
runs with one command:

```
python -m experiments.validate_critical_weight
```

It starts the six runs below in parallel, each as its own process (`--jobs` at a time, default one per CPU core),
writes each run's output to `results/validation/<label>.log`, and then prints both comparisons and saves them as
`results/validation/comparison_tuning.md` and `comparison_confirmation.md`. Running in parallel gives the same plans
and statistics as running one after another; only the `runtime_s` column is affected. The individual commands:

```
python -m experiments.evaluate_days Generated --split validation --skip 6 --limit 12 --label val_base --config configs/no_reposition.json --results-dir results/validation
python -m experiments.evaluate_days Generated --split validation --skip 6 --limit 12 --label val_cw3 --set critical_weight=3 --results-dir results/validation
python -m experiments.evaluate_days Generated --split validation --skip 6 --limit 12 --label val_cw10 --results-dir results/validation
python -m experiments.evaluate_days Generated --split validation --skip 6 --limit 12 --label val_cw20 --set critical_weight=20 --results-dir results/validation
python -m experiments.evaluate_days Generated --split validation --skip 18 --limit 6 --label confirm_base --config configs/no_reposition.json --results-dir results/validation
python -m experiments.evaluate_days Generated --split validation --skip 18 --limit 6 --label confirm_cw10 --results-dir results/validation
python -m experiments.compare_runs results/validation/val_base results/validation/val_cw3 results/validation/val_cw10 results/validation/val_cw20
python -m experiments.compare_runs results/validation/confirm_base results/validation/confirm_cw10
```

Differences with repositioning off, in percentage points (± standard error over the days; days better / worse):

| Days | critical_weight | Deadlines met | Critical met | Medium met | Moves per day |
|---|---|---|---|---|---|
| Scenario103 to 114 (12) | 3 | +0.68 ± 0.24 (8 / 3) | +3.40 ± 1.64 (7 / 3) | -0.10 | 146 |
| Scenario103 to 114 (12) | **10** | **+1.19 ± 0.24 (11 / 1)** | **+5.62 ± 1.75 (11 / 1)** | +0.23 | 224 |
| Scenario103 to 114 (12) | 20 | +0.88 ± 0.37 (10 / 2) | +2.98 ± 2.14 (6 / 4) | +1.16 | 286 |
| Scenario115 to 120 (6) | 10 | -0.22 ± 0.29 (1 / 3) | +1.07 ± 3.78 (4 / 2) | -0.54 | 215 |

Weight 10 was best for Critical and overall on the 12 days and was chosen; 20 moves more and helps Critical less. The
6 confirmation days show a much smaller effect, within the noise. With about 55 Critical incidents a day, one incident
is almost 2 percentage points, and every move changes the rest of the day, so the Critical effect varies strongly from
day to day; the validation days and the first evaluation days even disagree on its sign for weight 3. The effect of
repositioning on Critical incidents is therefore uncertain, and the final evaluation is reported with that caveat.

The final evaluation, on new held-out days, runs with one command (from the repository root, with no uncommitted
changes, so that every `summary.txt` records the committed code):

```
python -m experiments.evaluate_final
```

It generates the 8 held-out days if `Evaluation2/` does not exist yet, runs the baseline, repositioning with the MLP
and the historical ablation one after another, each with its days spread over `--jobs` processes (default one per
CPU core), writes each run's output to `results/evaluation2/<label>.log`, and saves the day-by-day comparison as
`results/evaluation2/comparison.md`. The individual commands:

```
python incident_generator.py --seed 2027 --evaluation 8 --output Evaluation2
python -m experiments.evaluate_days Evaluation2 --split evaluation --label baseline --config configs/no_reposition.json --results-dir results/evaluation2 --jobs 8
python -m experiments.evaluate_days Evaluation2 --split evaluation --label reposition_mlp --results-dir results/evaluation2 --jobs 8
python -m experiments.evaluate_days Evaluation2 --split evaluation --label reposition_historical --config configs/reposition_historical.json --results-dir results/evaluation2 --jobs 8
python -m experiments.compare_runs results/evaluation2/baseline results/evaluation2/reposition_mlp results/evaluation2/reposition_historical --output results/evaluation2/comparison.md
```

### What repositioning does

Two analyses explain the evaluation results; they only observe the system and read results:

```
python -m experiments.analyse misses Evaluation2 --split evaluation
python -m experiments.analyse moves results/evaluation2/reposition_mlp results/evaluation2/baseline Evaluation2
```

`misses` re-runs every day without and with repositioning (days in parallel, `--jobs`) and puts every incident that no
team can reach in time into one category, at the moment it becomes unhandled: free responders with the needed skills
were too far (`free_but_far`); the skilled responders were busy, at least one driving a move (`busy_moving`); busy, at
least one on a lower-priority incident (`busy_lower`); or all busy on incidents of the same or higher priority
(`busy_same_or_higher`). Other reasons are counted as they are. The analysis wraps the eligibility check, the decision
step and the move step to observe them; a test checks that the plan stays the same. It writes
`results/analysis/misses.csv` (per day) and `misses.txt` (totals per priority).

`moves` reads `plan.json` and `repositions.json` of a repositioning run: moves per day and per hour, trip times, the
zones moved to, what follows each move (an assignment from the anchor, another move, or nothing), the waiting time
before that assignment and its priority, and the driving time per assignment compared with a reference run. It writes
`results/analysis/moves.txt`.

## Tests, validation and evaluation

```
pytest                                                   # unit, integration, property and no-future tests
python -m ers.validator Scenarios/Scenario1 plan.json --stats statistics.txt
python -m experiments.evaluate_days Evaluation --split evaluation --label reposition_mlp
```

`experiments/evaluate_days.py` runs the days of one split (all, or a window with `--skip` and `--limit`) exactly like
`run.py` (same planner, files and validator), with `--jobs N` up to N days at the same time in separate processes (the
results are the same as one after another; only `runtime_s` is affected)
and keeps the outputs: `results/<label>/<ScenarioN>/plan.json` and `statistics.txt`, `results/<label>/days.csv` (one
row per day: every statistic, deadlines met and response time per priority, runtime) and `results/<label>/summary.txt`
(mean, standard deviation, min and max over the days, with the command, configuration and git commit). Use `--config`
or `--set` for other settings, for example on validation days:

```
python -m experiments.evaluate_days Generated --split validation --label teams_off --config configs/single_responder_only.json
python -m experiments.evaluate_days Generated --split validation --label step15 --set release_step=15
```

- The validator recomputes every travel time edge by edge from the road costs and does not call the route search or the
  allocation. It checks the plan structure, team skills, timing, shifts, roads and the statistics file, and reports a risk summary
  (passable probability of each path, evidence-based and prior-based roads separately).
- The tests include hand-derived expected values (each test says how to derive its result), an independent brute-force
  reference for the allocation, a brute-force reference for the forward algorithm, and a truncation test for the
  no-future-knowledge guarantee. They use the Assignment 1 scenarios in `tests/data/`, small hand-made worlds, and one
  generated day (CSV replay and live generator must give the same plan).

## Known limitations

- The estimates in `statistics.txt` are not predictions: with the default pricing they overstate reality, because roads
  without evidence are priced at free flow.
- The allocation is optimal for one decision moment only; it knows nothing about future incidents.
- A path of a single node (responder already at the incident) is produced; the assignment text does not say whether it is accepted.
- Staged solving above the cap loses optimality across priority classes.
- Team scheduling is a simple rule: every member leaves as early as it can, and a member whose shift does not fit moves
  to its next shift. Members can therefore wait on scene for a teammate.
- Incidents are seen up to `release_step` seconds late; tight deadlines suffer from a coarse step.
- Repositioning only moves idle responders; it cannot help when every responder with the needed skills is busy.
  Moves are not interrupted: a responder on its way to an anchor is unavailable until it arrives.

## Repository layout

```
run.py                 entry point
ers/                   the system
configs/               example configuration files
experiments/           evaluate_days.py: run many generated days; compare_runs.py: compare runs day by day;
                       validate_critical_weight.py: the critical_weight comparison in parallel;
                       evaluate_final.py: the final evaluation on new held-out days;
                       analyse.py: why deadlines are missed, and what the moves do;
                       train_demand.py: train and check the predictor;
                       reproduce.py: every step above in one command
models/                the trained demand predictor (demand_mlp.npz) and its training record (demand_mlp.json)
city/                  the fixed Assignment 2 city (graph, responders, shifts, road inputs)
incident_generator.py  supplied incident generator (with demand_process.py; see GENERATOR_README.md)
tests/                 tests (baselines.py holds the greedy baseline used for comparison)
tests/data/            the Assignment 1 scenarios used by the tests
requirements.txt       numpy, pytest
```

