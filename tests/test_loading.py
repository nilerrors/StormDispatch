import pytest

from ers.loading import load_scenario, read_rows
from tests.builders import (INCIDENT_HEADER, REPORT_HEADER, TRAFFIC_HEADER, write_scenario)

SQUARE = [("A", "B", 100, 10), ("B", "A", 100, 10), ("A", "C", 100, 10), ("C", "A", 100, 10), ("B", "C", 100, 10)]
# Note: B to C has no reverse road. That is deliberate: roads are not assumed to be symmetric.


@pytest.mark.parametrize("number, expected", [
    # nodes, directed roads, responders, incidents, roads with reports, roads with sequences, sequence length
    (1, (5, 14, 4, 7, 6, 14, 10)),
    (2, (12, 30, 10, 12, 14, 3, 5)),
    (3, (26, 60, 10, 20, 14, 10, 10)),
])
def test_given_scenarios_have_the_expected_counts(number, expected, scenario1, scenario2, scenario3):
    # What: the loader finds every row of every file in the three given scenarios.
    # Why: a wrong count would silently drop roads, incidents or evidence.
    # By hand: count the rows of the files (a road is one entry of "roads" in city_graph.json; reports come
    #   in groups of three rows per road, so 6 roads is 18 report rows in Scenario 1; traffic sequences are
    #   the distinct (from, to) pairs in observed_traffic.csv).
    scenario = {1: scenario1, 2: scenario2, 3: scenario3}[number]
    nodes, roads, responders, incidents, reported, observed, length = expected
    assert len(scenario.nodes) == nodes
    assert len(scenario.roads) == roads
    assert len(scenario.responders) == responders
    assert len(scenario.incidents) == incidents
    assert len(scenario.reports) == reported
    assert len(scenario.traffic) == observed
    assert {len(sequence) for sequence in scenario.traffic.values()} == {length}


def test_given_scenarios_load_without_warnings(scenario1, scenario2, scenario3):
    # What: the given files are clean, so no warnings are produced.
    # Why: a warning here would point at a loader bug, since nothing in these files should be skipped.
    # By hand: nothing to derive; the inspection script showed no unknown roads, sources or labels.
    assert scenario1.warnings == () and scenario2.warnings == () and scenario3.warnings == ()


def test_scenario1_details(scenario1):
    # What: field-level check of Scenario 1 (responders, an incident, reports, one road).
    # Why: confirms that columns are matched by name and values are converted correctly.
    # By hand: open Scenario1: R4 is the Busy ambulance at N3 with 10 s; I4 is Critical at N2, appears at 0,
    #   deadline 60, handling 10; road N1 to N2 is 775 m at 15 m/s; the reports for N1 to N2 are Rain with
    #   Citizen Blocked, Police Blocked, Sensor Congested; H1 to N3 is Storm.
    responders = {responder.id: responder for responder in scenario1.responders}
    assert (responders["R4"].availability, responders["R4"].start_location, responders["R4"].time_until_available) == ("Busy", "N3", 10.0)
    incidents = {incident.id: incident for incident in scenario1.incidents}
    i4 = incidents["I4"]
    assert (i4.priority, i4.rank, i4.location, i4.timestamp, i4.deadline, i4.duration) == ("Critical", 0, "N2", 0.0, 60.0, 10.0)
    assert i4.capabilities <= responders["R2"].capabilities and not i4.capabilities <= responders["R3"].capabilities
    assert scenario1.roads[("N1", "N2")].distance == 775.0 and scenario1.roads[("N1", "N2")].speed == 15.0
    reports = scenario1.reports[("N1", "N2")]
    assert reports.weather == "Rain"
    assert sorted(reports.reports) == [("Citizen", "Blocked"), ("Police", "Blocked"), ("Sensor", "Congested")]
    assert scenario1.reports[("H1", "N3")].weather == "Storm"


def test_incidents_are_sorted_by_timestamp_then_id(scenario1, scenario2, scenario3):
    # What: incidents come out ordered by (timestamp, id).
    # Why: the later event loop reveals incidents in this order.
    # By hand: Scenario 1 timestamps are 0, 0, 0, 0, 50, 50, 60.
    for scenario in (scenario1, scenario2, scenario3):
        keys = [(incident.timestamp, incident.id) for incident in scenario.incidents]
        assert keys == sorted(keys)


def test_scenario_without_incidents_for_real_data(scenario1):
    # What: the stripped copy of a real scenario has no incidents but keeps the rest.
    # Why: see test_models; this is the object the planner will receive.
    # By hand: Scenario 1 has 7 incidents.
    stripped = scenario1.without_incidents()
    assert len(scenario1.incidents) == 7 and stripped.incidents == ()
    assert len(stripped.roads) == 14 and len(stripped.responders) == 4


def test_blank_lines_and_column_order_do_not_matter(tmp_path):
    # What: blank lines are skipped and columns are found by name, not by position.
    # Why: the real report and traffic files have blank separator lines; column order could differ elsewhere.
    # By hand: the file below has the columns in a different order and a blank line in the middle; the two
    #   data rows must still be read as two responders.
    folder = write_scenario(tmp_path, SQUARE)
    (folder / "responders.csv").write_text(
        "capabilities,start_location,responder_id,type,availability,time_until_available\n"
        "First aid,A,R1,Ambulance,Available,0\n\n   \nCPR; Life support ,B,R2,Ambulance,Busy,12.5\n",
        encoding="utf-8")
    scenario = load_scenario(folder)
    assert [responder.id for responder in scenario.responders] == ["R1", "R2"]
    assert scenario.responders[1].capabilities == frozenset({"CPR", "Life support"})
    assert scenario.responders[1].time_until_available == 12.5
    assert len(read_rows(folder / "responders.csv")) == 2


def test_messy_reports_are_handled(tmp_path):
    # What: reports with a single source, a repeated source, conflicting weather, an unknown source, an
    #   unknown road, and blank lines around them.
    # Why: the loader must not assume exactly three reports per road, and must not crash on odd evidence.
    # By hand: read the lines below one by one against the asserts.
    lines = [
        "", "A,B,Rain,Police,Blocked", "",                                   # one report only
        "B,A,Rain,Police,Blocked", "B,A,Rain,Police,Blocked", "B,A,Rain,Sensor,Open",   # repeated source
        "A,C,Rain,Citizen,Open", "A,C,Storm,Police,Open",                    # conflicting weather
        "C,A,Rain,Drone,Open",                                               # unknown source
        "X,Y,Rain,Police,Open",                                              # road not in the graph
    ]
    scenario = load_scenario(write_scenario(tmp_path, SQUARE, report_lines=lines))
    assert len(scenario.reports[("A", "B")].reports) == 1
    assert len(scenario.reports[("B", "A")].reports) == 3
    assert scenario.reports[("A", "C")].weather is None
    assert ("C", "A") not in scenario.reports and ("X", "Y") not in scenario.reports
    text = " | ".join(scenario.warnings)
    assert "conflicting weather" in text and "unknown source" in text and "not a road" in text
    assert ("C", "B") not in scenario.roads   # one-way road stays one-way


def test_traffic_is_ordered_by_observation_number(tmp_path):
    # What: a sequence is ordered by observation_nr, not by file order; unknown labels are skipped.
    # Why: observation_nr defines the order inside one road's sequence.
    # By hand: numbers 2, 1, 3 carry High, Low, Medium, so the sequence must be Low, High, Medium.
    lines = ["2,A,B,High", "1,A,B,Low", "", "3,A,B,Medium", "4,A,B,Gridlock"]
    scenario = load_scenario(write_scenario(tmp_path, SQUARE, traffic_lines=lines))
    assert scenario.traffic[("A", "B")] == ("Low", "High", "Medium")
    assert any("unknown traffic label" in text for text in scenario.warnings)


def test_missing_optional_files_mean_no_evidence(tmp_path):
    # What: without road_reports.csv and observed_traffic.csv the scenario still loads, with warnings.
    # Why: full coverage must not be assumed; zero evidence is a legal situation.
    # By hand: both dictionaries must be empty and two warnings present.
    folder = write_scenario(tmp_path, SQUARE, skip_files=("road_reports.csv", "observed_traffic.csv"))
    scenario = load_scenario(folder)
    assert scenario.reports == {} and scenario.traffic == {} and len(scenario.warnings) == 2


def test_missing_required_file_is_an_error(tmp_path):
    # What: a missing incidents.csv stops the load with a clear error.
    # Why: planning without incidents or a graph makes no sense.
    folder = write_scenario(tmp_path, SQUARE, skip_files=("incidents.csv",))
    with pytest.raises(FileNotFoundError):
        load_scenario(folder)


@pytest.mark.parametrize("line", [
    "I1,Z9,High,First aid,0,100,10",          # unknown location
    "I1,B,Urgent,First aid,0,100,10",         # unknown priority
    "I1,B,High,First aid,zero,100,10",        # not a number
    "I1,B,High,First aid,0,100,-5",           # negative handling time
])
def test_bad_incident_rows_are_errors(tmp_path, line):
    # What: an incident that cannot be planned for stops the load.
    # Why: skipping it would hide an incident from the system, which is worse than stopping.
    with pytest.raises(ValueError):
        load_scenario(write_scenario(tmp_path, SQUARE, incident_lines=[line]))


def test_duplicate_incident_ids_are_an_error(tmp_path):
    # What: two incidents with the same id are rejected. Why: plan entries are keyed by incident id.
    lines = ["I1,B,High,First aid,0,100,10", "I1,C,High,First aid,5,100,10"]
    with pytest.raises(ValueError):
        load_scenario(write_scenario(tmp_path, SQUARE, incident_lines=lines))


def test_road_with_zero_speed_is_an_error(tmp_path):
    # What: speed 0 would divide by zero when computing travel time. Why: fail early with a clear message.
    with pytest.raises(ValueError):
        load_scenario(write_scenario(tmp_path, [("A", "B", 100, 0), ("B", "A", 100, 10)]))


def hmm_with(**changes):
    import copy
    from tests.builders import DEFAULT_HMM
    model = copy.deepcopy(DEFAULT_HMM)
    model.update(changes)
    return model


def cpt_with(edit):
    import copy
    from tests.builders import DEFAULT_CPT
    table = copy.deepcopy(DEFAULT_CPT)
    edit(table)
    return table


@pytest.mark.parametrize("name, model", [
    # What: each traffic table that breaks a rule stops the load with a ValueError.
    # Why: a wrong table would otherwise fail much later, or silently give wrong beliefs.
    # By hand: each case breaks exactly one rule written in load_hmm.
    ("emission rows with different labels", hmm_with(emission={
        "Low": {"Low": 0.9, "Medium": 0.1}, "Medium": {"Low": 0.1, "Medium": 0.8, "High": 0.1}, "High": {"Low": 0.1, "Medium": 0.1, "High": 0.8}})),
    ("transition row missing a state", hmm_with(transition={
        "Low": {"Low": 1.0}, "Medium": {"Low": 0.15, "Medium": 0.7, "High": 0.15}, "High": {"Low": 0.05, "Medium": 0.2, "High": 0.75}})),
    ("initial does not sum to 1", hmm_with(initial={"Low": 0.6, "Medium": 0.3, "High": 0.3})),
    ("states differ between tables", hmm_with(initial={"Low": 0.5, "Medium": 0.5})),
    ("negative probability", hmm_with(initial={"Low": 1.2, "Medium": -0.1, "High": -0.1})),
])
def test_bad_traffic_tables_are_errors(tmp_path, name, model):
    with pytest.raises(ValueError):
        load_scenario(write_scenario(tmp_path, SQUARE, hmm=model))


@pytest.mark.parametrize("edit", [
    lambda table: table["road_status_given_weather"]["Rain"].update(Open=0.9),           # row sums to 1.3
    lambda table: table["police_report"]["Open"].update(Open=0.5),                       # row sums to 0.58
    lambda table: table["citizen_report"].pop("Blocked"),                                # a status row is missing
    lambda table: table["road_status_given_weather"].pop("Storm"),                       # a weather in the prior has no row
])
def test_bad_road_tables_are_errors(tmp_path, edit):
    # What: road probability tables that break a rule stop the load. Why: same as for the traffic tables.
    with pytest.raises(ValueError):
        load_scenario(write_scenario(tmp_path, SQUARE, cpt=cpt_with(edit)))

