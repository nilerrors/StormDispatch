from ers.loading import load_scenario
from ers.models import PRIORITY_RANK, Road, meets_deadline
from tests.builders import write_scenario


def test_deadline_rule_uses_the_tolerance():
    # What: arriving on the deadline counts as met, and so does arriving a hair after it (within tolerance).
    # Why: travel times are fractional (for example 458 / 15), so an arrival that is exactly the deadline
    #      on paper can come out a few billionths of a second late in floating point.
    # By hand: with tolerance 1e-9 the limit is 90.000000001. 90.0000000005 is below it, so met.
    #          90.000000002 is above it, so missed.
    assert meets_deadline(90.0, 90.0, 1e-9)
    assert meets_deadline(90.0 + 5e-10, 90.0, 1e-9)
    assert not meets_deadline(90.0 + 2e-9, 90.0, 1e-9)
    assert not meets_deadline(90.0 + 1e-6, 90.0, 0.0)


def test_free_flow_time_is_distance_over_speed():
    # What: free flow time of a road. Why: every cost is built on it.
    # By hand: 300 metres at 15 metres per second take 20 seconds.
    assert Road("A", "B", 300.0, 15.0, "secondary").free_flow_time == 20.0
    assert Road("A", "B", 300.0, 15.0, "secondary").key == ("A", "B")


def test_priority_ranks_are_ordered():
    # What: Critical sorts before High before Medium before Low.
    # Why: the allocation objective compares priority classes from Critical down.
    assert PRIORITY_RANK["Critical"] < PRIORITY_RANK["High"] < PRIORITY_RANK["Medium"] < PRIORITY_RANK["Low"]


def test_scenario_without_incidents(tmp_path):
    # What: without_incidents() returns a copy with no incidents and everything else unchanged.
    # Why: the planner receives this copy, so it cannot read any incident (no-future-knowledge guarantee).
    # By hand: the synthetic scenario has exactly one incident, so before it is 1 and after it is 0.
    scenario = load_scenario(write_scenario(tmp_path, [("A", "B", 100, 10), ("B", "A", 100, 10)]))
    stripped = scenario.without_incidents()
    assert len(scenario.incidents) == 1
    assert stripped.incidents == ()
    assert stripped.roads is scenario.roads
    assert stripped.responders == scenario.responders

