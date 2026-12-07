# Emergency Response Decision-Support System

A decision-support system that assigns emergency responders to incidents and plans their routes through a city
graph after a severe storm. Road conditions are uncertain and incidents become known only when they appear.
Practicum project for Artificial Intelligence (University of Antwerp).

## Requirements and installation

Python 3.9 or newer (tested with 3.12). The system itself uses only the standard library. pytest 7 or newer is
needed to run the tests.

```
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The scenario data is not part of this repository. Put the `Scenarios` folder (with `Scenario1`, `Scenario2`, ...)
in the repository root, or point the tests to it with the environment variable `ERS_SCENARIOS_DIR`.

## Running a scenario

```
python run.py Scenarios/Scenario1
```

A generated day can also run without writing a folder: the incidents then come straight from the supplied
`IncidentGenerator` (scenario_dir is the city folder; `--generator-dir` defaults to its parent):

```
python run.py generator/city --day 0 --split training --seed 42
```

A scenario folder contains `city_graph.json`, `responders.csv`, `incidents.csv`, `road_reports.csv`,
`observed_traffic.csv`, `road_probabilities.json` and `traffic_probabilities.json`, and optionally `shifts.csv`
(`responder_id,shift_start,shift_end`, on-duty intervals [start, end) in seconds; without it every responder is
always on duty). Running `run.py` writes
`plan.json` and `statistics.txt` (to the current folder, or to `--output-dir`), prints the statistics, and then
checks the plan with an independent validator.

| Option | Meaning |
|---|---|
| `--output-dir DIR` | where `plan.json` and `statistics.txt` are written |
| `--config FILE` | JSON file with parameter values (see Configuration) |
| `--set KEY=VALUE` | override one parameter, for example `--set deadline_mode=soft`; repeatable |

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
and extra lines (incidents unhandled, handled late, assignments on relaxed routes, unhandled reasons) followed by the
parameters the estimates depend on. Definitions:

- Time unit: seconds. Response time = arrival time minus incident timestamp, averaged over handled incidents only.
- Deadlines met (%) = handled incidents that arrive within the deadline, divided by ALL incidents. An unhandled incident
  counts as missed. Arriving exactly on the deadline counts as met (tolerance `deadline_tolerance`).
- In hard deadline mode "handled late" is zero by construction, and the file says so.
- All values are estimates under the planner's belief model. They are not predictions of reality: see the sampled-truth tool.

## Configuration

Every parameter lives in `ers/config.py`. Values come from the defaults, then from a JSON file (`--config`), then from
`--set` overrides (later wins). Invalid values stop the run with a message. Examples are in `configs/`:
`default.json` (all defaults), `soft_deadlines.json`, `no_traffic_effect.json`, `no_relaxation_on_late_routes.json`,
`priority_major.json`, `pricing_free_flow.json`, `pricing_expected_all.json` and `single_responder_only.json`
(no teams: the single-responder baseline for multi-skill incidents).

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
| `enumeration_cap` | `1000000` | most complete assignments the exact allocation may try per decision moment |
| `allocation_mode` | `auto` | `auto`, `exact_only` (error above the cap) or `staged_only` |
| `objective_order` | `metric_major` | `metric_major`: waits of all classes first. `priority_major`: class by class, Critical first |
| `wait_tiebreak_latest_deadline` | `true` | among equal waits, the incidents with the latest deadlines wait |
| `compare_decimals` | `9` | rounding of response time totals before they are compared |
| `allow_teams` | `true` | an incident may be served by a team whose skills together cover it. `false`: only a responder with every required skill |
| `max_team_options` | `5` | multi-member teams kept per incident after ranking (single responders are always kept) |
| `release_step` | `60` | seconds between release checks: an incident is seen at most this long after its timestamp |
| `day_end` | `43200` | last release check (12 hours); a run stops after it once nothing is open. A later incident is an error |
| `risk_flag_threshold` | `0.2` | validator risk summary: roads with reports above this P(Blocked) are flagged |
| `validate_after_run` | `true` | run the validator after `run.py` |
| `output_dir` | `.` | where the output files go |
| `n_worlds`, `seed`, `sample_traffic` | `1000`, `12345`, `false` | sampled-truth tools only; never used by `run.py` |

Pricing modes: `free_flow` prices every road at distance / speed. `expected_evidence_only` multiplies by the expected
status multiplier only for roads with reports, and by the expected traffic multiplier only for roads with a traffic
sequence; other roads stay at free flow. `expected_all` applies expected multipliers to every road (weather prior and
initial traffic distribution as fallback). In every mode the exclusion of roads uses P(Blocked), which comes from the
reports, or from the weather prior for roads without reports.

## How it works

`run.py` loads the scenario and gives the planner a copy WITHOUT incidents. The event loop then reveals incidents
only when their timestamp is reached.

1. Beliefs (built once): P(Status) of every directed road by Bayesian inference, and the traffic belief by filtering.
2. Costs and exclusion: road time = free-flow time * status multiplier * traffic multiplier; a road is excluded by P(Blocked).
3. Routing: cheapest route from a responder's position to an incident at an exclusion level.
4. Decision moments: when an incident appears, and when a responder becomes free while incidents are open. At each
   moment every open incident gets its eligible options (capability, route, deadline), then the allocation chooses.
5. Only assignments that have started are frozen and written to `plan.json`; the others are decided again at the next moment.
6. An incident with no eligible responder at any exclusion level is unhandled, permanently. Responders stay at the
   incident after serving it and are free again after the handling time.

| Module | Role |
|---|---|
| `ers/config.py`, `models.py`, `loading.py` | parameters, data classes, reading scenario folders |
| `ers/status_belief.py` | road status belief (inference by enumeration) |
| `ers/traffic_belief.py` | traffic belief (forward algorithm) |
| `ers/belief_model.py` | per-road costs, exclusion and pricing |
| `ers/routing.py` | uniform cost search with graph search, cached |
| `ers/eligibility.py` | capability, route and deadline checks with relaxation |
| `ers/allocation.py` | constraint satisfaction problem solved by backtracking search |
| `ers/planner.py`, `simulation.py`, `pipeline.py` | one decision moment, the event loop, the full pipeline |
| `ers/plan_io.py`, `stats.py` | `plan.json` and `statistics.txt` |
| `ers/validator.py` | independent plan validator |
| `evaluation/` | sampled truth, sensitivity sweeps, report numbers (never imported by the system) |

## Course algorithms used

| Component | Algorithm | Considered and rejected |
|---|---|---|
| Route search | uniform cost search with graph search | DFS, BFS, iterative deepening, greedy (not cost optimal); A* (needs a consistent heuristic, no gain at this size) |
| Road status | inference by enumeration over the Bayes net Weather, Status, Reports | variable elimination (no gain), all sampling methods (approximate), backdoor adjustment |
| Traffic level | forward algorithm (elapse and observation update) | Viterbi, particle filtering, Kalman filter |
| Allocation | backtracking search over a CSP; staged solving above the cap | forward checking, MRV, LCV, arc consistency (speed-ups), min-conflicts, tree-structured CSP, cutset conditioning |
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
- Priority is strictly lexicographic (Critical first); there are no numeric weights. Exact ties go to the lowest responder id.
- Incidents are unknown until their timestamp. The planner receives no incident list, and a test deletes later incidents to prove that earlier decisions do not change.

## Tests, validation and evaluation

```
pytest                                                   # unit, integration, property and no-future tests
python -m ers.validator Scenarios/Scenario1 plan.json --stats statistics.txt
python -m evaluation.sampled_truth Scenarios/Scenario1   # estimate against sampled true road states
python -m evaluation.sensitivity Scenarios/Scenario1 Scenarios/Scenario3 --worlds 1000
python -m evaluation.report_numbers Scenarios/Scenario1 Scenarios/Scenario2 Scenarios/Scenario3 --output report_numbers.md
python -m evaluation.reduced_variants Scenarios/Scenario3   # CSP against greedy on 176 reduced variants
```

- The validator recomputes every travel time edge by edge from the road costs and does not call the route search or the
  allocation. It checks the plan structure, team skills, timing, shifts, roads and the statistics file, and reports a risk summary
  (passable probability of each path, evidence-based and prior-based roads separately).
- The tests include hand-derived expected values (each test says how to derive its result), an independent brute-force
  reference for the allocation, a brute-force reference for the forward algorithm, and a truncation test for the
  no-future-knowledge guarantee. Tests that need the scenarios are skipped if the folder is missing.
- The sampled-truth tool draws true road states from the posteriors (fixed seed), replays each plan entry, and reports how
  often the planned routes would really be passable and on time. The report numbers script collects all of this.

## Known limitations

- The estimates in `statistics.txt` are not predictions: with the default pricing they overstate reality, because roads
  without evidence are priced at free flow. The sampled-truth tool quantifies the gap.
- The sampled truth is drawn from the planner's own beliefs and multipliers, so it is a consistency check, not an independent test.
- The allocation is optimal for one decision moment only; it knows nothing about future incidents. On the given scenarios
  it produces the same plans as a greedy baseline.
- Outcomes can depend on a small margin and an assumed multiplier (for example Scenario 1, incident I7).
- A path of a single node (responder already at the incident) is produced; the assignment text does not say whether it is accepted.
- Staged solving above the cap loses optimality across priority classes.
- The sampled-truth replay treats plan entries independently: a late arrival does not delay the same responder's next entry.

## Repository layout

```
run.py            entry point
ers/              the system
evaluation/       sampled truth, sensitivity sweeps, report numbers (not used by run.py)
configs/          example configuration files
tests/            tests (baselines.py holds the greedy baseline used for comparison)
requirements.txt  pytest
```

