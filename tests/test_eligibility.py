import pytest

from ers.config import Config
from ers.eligibility import DEADLINE, NO_CAPABLE, NO_ROUTE, build_options
from ers.models import Incident
from ers.state import ResponderState
from tests.builders import LINE, make_world

REPORTS_A_TO_B = ["A,B,Rain,Citizen,Blocked", "A,B,Rain,Police,Blocked", "A,B,Rain,Sensor,Congested"]  # P(Blocked) 0.527


def responder(responder_id="R1", position="A", free_at=0.0, capabilities=("X",)):
    return ResponderState(responder_id, frozenset(capabilities), position, free_at)


def incident(location, deadline, capability="X", timestamp=0.0):
    return Incident("I1", location, "High", 1, frozenset(capability.split(";")), timestamp, 5.0, deadline)


def test_capable_responder_with_time_is_eligible(tmp_path):
    # What: capability, route and deadline are all fine, so there is one option.
    # By hand: A to C is two roads of 10 s = 20 s; the responder is free at once, so start 0, arrival 20 <= deadline 100.
    world = make_world(tmp_path, LINE)
    options, reason = build_options(0.0, incident("C", 100), [responder()], world.oracle, world.config)
    assert reason is None and len(options) == 1
    assert (options[0].start, options[0].arrival, options[0].legs[0].path) == (0.0, 20.0, ("A", "B", "C"))


def test_busy_responder_starts_when_it_becomes_free(tmp_path):
    # What: a responder that is busy until 12 gets start 12, not the current time.
    # Why: this is how busy responders can be assigned in advance.
    # By hand: start = max(now 0, free_at 12) = 12; A to B is 10 s, so arrival 22.
    world = make_world(tmp_path, LINE)
    options, _ = build_options(0.0, incident("B", 100), [responder(free_at=12.0)], world.oracle, world.config)
    assert (options[0].start, options[0].arrival) == (12.0, 22.0)


def test_responder_already_at_the_incident(tmp_path):
    # What: a responder at the incident node has a one-node path and arrives at its start time.
    # Why: this happens in the real data (Scenario 2, incident I12).
    world = make_world(tmp_path, LINE)
    options, _ = build_options(7.0, incident("A", 100), [responder()], world.oracle, world.config)
    assert (options[0].legs[0].path, options[0].start, options[0].arrival) == (("A",), 7.0, 7.0)


def test_reasons_for_no_option(tmp_path):
    # What: the three reasons. NO_CAPABLE: nobody has capability Y. NO_ROUTE: node Z is not connected.
    #   DEADLINE: the route exists but arrival 20 is after the deadline 15.
    world = make_world(tmp_path, LINE, nodes=["A", "B", "C", "Z"])
    config = world.config
    assert build_options(0.0, incident("B", 100, capability="Y"), [responder()], world.oracle, config) == ([], NO_CAPABLE)
    assert build_options(0.0, incident("Z", 100), [responder()], world.oracle, config) == ([], NO_ROUTE)
    assert build_options(0.0, incident("C", 15), [responder()], world.oracle, config) == ([], DEADLINE)


def test_deadline_boundary_and_soft_mode(tmp_path):
    # What: arriving exactly on the deadline is eligible; in soft mode a late arrival is eligible too.
    # By hand: arrival at C is exactly 20. Deadline 20 is met. Deadline 19.9 is missed in hard mode, kept in soft mode.
    world = make_world(tmp_path, LINE)
    assert build_options(0.0, incident("C", 20), [responder()], world.oracle, world.config)[0]
    assert build_options(0.0, incident("C", 19.9), [responder()], world.oracle, world.config)[0] == []
    soft = Config(deadline_mode="soft")
    options, reason = build_options(0.0, incident("C", 19.9), [responder()], world.oracle, soft)
    assert reason is None and options[0].arrival == 20.0


RELAX_ROADS = [("A", "B", 300, 30), ("B", "A", 300, 30), ("B", "D", 300, 30), ("D", "B", 300, 30),
               ("A", "C", 600, 30), ("C", "A", 600, 30), ("C", "D", 600, 30), ("D", "C", 600, 30)]


@pytest.mark.parametrize("relax, expected_level, expected_arrival", [(True, 0.6, 20.0), (False, None, None)])
def test_relaxation_on_a_late_route(tmp_path, relax, expected_level, expected_arrival):
    # What: when the only on-time route uses a road that level 0.3 excludes, relax_on_deadline decides.
    # Why: this is the rule you accepted: relax on any empty eligible set, or only when no route exists.
    # By hand: road A to B has three reports (Blocked, Blocked, Congested in Rain) so P(Blocked) = 0.527: excluded at 0.3,
    #   allowed at 0.6. Short route A, B, D = 10 + 10 = 20 s. Long route A, C, D = 20 + 20 = 40 s. Deadline 30.
    #   Level 0.3: only the long route, arrival 40, late. relax true: level 0.6 gives the short route (arrival 20).
    #   relax false: a route exists at 0.3 (just late), so there is no relaxation: no option, reason DEADLINE.
    config = Config(pricing_mode="free_flow", relax_on_deadline=relax)
    world = make_world(tmp_path, RELAX_ROADS, config=config, report_lines=REPORTS_A_TO_B)
    options, reason = build_options(0.0, incident("D", 30), [responder()], world.oracle, config)
    if expected_level is None:
        assert options == [] and reason == DEADLINE
    else:
        assert (options[0].level, options[0].arrival, options[0].legs[0].path) == (expected_level, expected_arrival, ("A", "B", "D"))


@pytest.mark.parametrize("relax", [True, False])
def test_relaxation_when_no_route_exists(tmp_path, relax):
    # What: with no route at all at level 0.3, the next level is tried in both settings.
    # By hand: the only road A to B has P(Blocked) 0.527, so level 0.3 has no route; level 0.6 does (10 s).
    config = Config(pricing_mode="free_flow", relax_on_deadline=relax)
    world = make_world(tmp_path, [("A", "B", 300, 30), ("B", "A", 300, 30)], config=config, report_lines=REPORTS_A_TO_B)
    options, reason = build_options(0.0, incident("B", 100), [responder()], world.oracle, config)
    assert reason is None and options[0].level == 0.6 and options[0].arrival == 10.0


def test_scenario1_incident_i4_has_only_r2(scenario1):
    # What: on the real Scenario 1 at time 0, I4 (First aid at N2, deadline 60) has exactly one eligible responder.
    # By hand: R2 (ambulance at H1) drives H1 to N2: 721 m / 15 = 48.067 s, times the traffic multiplier of that road (1.0041)
    #   = 48.265 s <= 60. R4 is also an ambulance but busy until 10 and at N3:
    #   10 + N3 to N4 (51.6) + N4 to N2 (41) = 102.6 > 60 even at free flow, so it is not eligible.
    from ers.belief_model import BeliefModel
    from ers.routing import RouteOracle
    from ers.simulation import initial_responder_states
    planning = scenario1.without_incidents()
    config = Config()
    beliefs = BeliefModel(planning, config)
    states = list(initial_responder_states(planning).values())
    i4 = next(i for i in scenario1.incidents if i.id == "I4")
    options, reason = build_options(0.0, i4, states, RouteOracle(planning, beliefs), config)
    assert reason is None and [o.label for o in options] == ["R2"]
    assert options[0].arrival == pytest.approx(721 / 15 * 1.00412, abs=1e-3)



def test_hard_mode_shortcut_gives_the_same_teams_and_reasons(tmp_path):
    # What: in hard mode, options_at_level first builds teams only from legs that are on time by themselves (a speed-up).
    #   On random cases (skills, positions, busy responders, shifts, deadlines) the result and the reason must equal
    #   teams_from_legs on all legs, which is the computation without the shortcut.
    import random

    from ers.eligibility import options_at_level, teams_from_legs, useful_responders
    from ers.state import Leg

    world = make_world(tmp_path, LINE)
    rng = random.Random(3)
    for _ in range(400):
        responders = []
        for k in range(rng.randint(1, 6)):
            shifts = rng.choice([((0.0, float("inf")),), ((0.0, 25.0), (40.0, 200.0)), ((30.0, 60.0),)])
            responders.append(ResponderState(f"R{k}", frozenset(rng.sample("XYZ", rng.randint(1, 2))),
                                             rng.choice("ABC"), rng.choice([0.0, 0.0, 15.0]), shifts))
        need = ";".join(rng.sample("XYZ", rng.randint(1, 3)))
        case = Incident("I1", rng.choice("ABC"), "High", 1, frozenset(need.split(";")), 0.0,
                        rng.choice([0.0, 5.0]), rng.choice([10.0, 20.0, 35.0, 60.0, 500.0]))
        useful = useful_responders(case, responders, world.config)
        level = world.config.threshold_levels[0]
        legs = []
        for state in useful:
            route = world.oracle.route(state.position, case.location, level)
            if route is not None:
                start = max(0.0, state.free_at)
                legs.append(Leg(state.id, start, start + route.time, route.path, level))
        full = teams_from_legs(case, legs, {r.id: r.capabilities for r in useful}, {r.id: r.shifts for r in useful},
                               world.config)
        assert options_at_level(0.0, case, useful, level, world.oracle, world.config) == full
