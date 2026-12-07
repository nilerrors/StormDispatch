import itertools

import pytest

from ers.models import STATUSES, RoadCPT
from ers.status_belief import status_posterior


def test_three_disagreeing_reports_in_rain(cpt):
    # What: posterior when Citizen says Blocked, Police says Blocked, Sensor says Congested, weather Rain.
    # Why: this is the Scenario 1 road N1 to N2; the answer shows that the evidence is genuinely split.
    # By hand (Rain row of P(Status|Weather): Open 0.6, Congested 0.3, Blocked 0.1), multiply for each status
    #   P(Status|Rain) * P(Citizen says Blocked | status) * P(Police says Blocked | status) * P(Sensor says Congested | status):
    #   Open      0.6 * 0.1 * 0.02 * 0.1  = 0.00012
    #   Congested 0.3 * 0.2 * 0.08 * 0.8  = 0.00384
    #   Blocked   0.1 * 0.7 * 0.9  * 0.07 = 0.00441
    #   The sum is 0.00837, so the posterior is 0.00012/0.00837, 0.00384/0.00837, 0.00441/0.00837.
    posterior = status_posterior("Rain", [("Citizen", "Blocked"), ("Police", "Blocked"), ("Sensor", "Congested")], cpt)
    assert posterior["Open"] == pytest.approx(0.00012 / 0.00837, abs=1e-9)
    assert posterior["Congested"] == pytest.approx(0.00384 / 0.00837, abs=1e-9)
    assert posterior["Blocked"] == pytest.approx(0.00441 / 0.00837, abs=1e-9)


def test_three_blocked_reports_in_storm(cpt):
    # What: three Blocked reports in a storm. Why: Scenario 1 roads H1 to N3 and N3 to H1; very strong evidence.
    # By hand (Storm row: Open 0.15, Congested 0.35, Blocked 0.5):
    #   Open      0.15 * 0.1 * 0.02 * 0.02 = 0.000006
    #   Congested 0.35 * 0.2 * 0.08 * 0.1  = 0.00056
    #   Blocked   0.5  * 0.7 * 0.9  * 0.9  = 0.2835
    #   Sum 0.284066, so P(Blocked) = 0.2835 / 0.284066 = 0.99801.
    posterior = status_posterior("Storm", [("Citizen", "Blocked"), ("Police", "Blocked"), ("Sensor", "Blocked")], cpt)
    assert posterior["Blocked"] == pytest.approx(0.2835 / 0.284066, abs=1e-9)


def test_no_evidence_gives_the_weather_marginal(cpt):
    # What: unknown weather and no reports gives P(Status) = sum over weather of P(weather) * P(Status | weather).
    # Why: this is the belief for every road that has no report.
    # By hand: Open      0.5*0.95 + 0.3*0.6 + 0.2*0.15 = 0.475 + 0.18 + 0.03 = 0.685
    #          Congested 0.5*0.04 + 0.3*0.3 + 0.2*0.35 = 0.02 + 0.09 + 0.07   = 0.18
    #          Blocked   0.5*0.01 + 0.3*0.1 + 0.2*0.5  = 0.005 + 0.03 + 0.1   = 0.135
    posterior = status_posterior(None, [], cpt)
    assert posterior == pytest.approx({"Open": 0.685, "Congested": 0.18, "Blocked": 0.135})


def test_one_and_two_repeated_reports(cpt):
    # What: the number of reports is not fixed; repeated reports from one source each count as evidence.
    # Why: hidden scenarios may have one report or several from the same source.
    # By hand, weather Rain, Police says Blocked:
    #   one report : Open 0.6*0.02 = 0.012, Congested 0.3*0.08 = 0.024, Blocked 0.1*0.9 = 0.09; sum 0.126; Blocked 0.714286
    #   two reports: Open 0.6*0.02^2 = 0.00024, Congested 0.3*0.08^2 = 0.00192, Blocked 0.1*0.9^2 = 0.081;
    #                sum 0.08316; Blocked 0.974026 (0.081 / 0.08316)
    one = status_posterior("Rain", [("Police", "Blocked")], cpt)
    two = status_posterior("Rain", [("Police", "Blocked"), ("Police", "Blocked")], cpt)
    assert one["Blocked"] == pytest.approx(0.09 / 0.126, abs=1e-9)
    assert two["Blocked"] == pytest.approx(0.081 / 0.08316, abs=1e-9)


def test_report_order_does_not_matter(cpt):
    # What: any order of the same reports gives the same posterior.
    # Why: the order of source rows in the files varies between road groups.
    # By hand: the joint probability is a product, and a product does not depend on the order of its factors.
    reports = [("Citizen", "Open"), ("Police", "Congested"), ("Sensor", "Blocked")]
    reference = status_posterior("Rain", reports, cpt)
    for order in itertools.permutations(reports):
        assert status_posterior("Rain", list(order), cpt) == pytest.approx(reference, abs=1e-12)


def test_every_posterior_is_a_distribution(cpt):
    # What: for every weather (and unknown) and every combination of three reports the result is >= 0 and sums to 1.
    # Why: normalisation is the last step of enumeration; a bug there would show up everywhere.
    # By hand: the final division by the total makes the three numbers add up to 1.
    for weather in (None, "Clear", "Rain", "Storm"):
        for combo in itertools.product(STATUSES, repeat=3):
            reports = list(zip(("Citizen", "Police", "Sensor"), combo))
            posterior = status_posterior(weather, reports, cpt)
            assert sum(posterior.values()) == pytest.approx(1.0, abs=1e-12)
            assert all(value >= 0 for value in posterior.values())


def tiny_cpt(report_table: dict) -> RoadCPT:
    same_row = {"Open": 0.7, "Congested": 0.2, "Blocked": 0.1}
    return RoadCPT(
        weather_prior={"W1": 0.4, "W2": 0.6},
        status_given_weather={"W1": dict(same_row), "W2": dict(same_row)},
        report_given_status={"citizen": report_table},
    )


def test_unknown_weather_is_summed_out(cpt):
    # What: if every weather has the same P(Status | Weather), then knowing the weather changes nothing.
    # Why: checks that summing over an unknown weather is done correctly, with a case where the answer is known.
    # By hand: the posterior is  sum_w P(w) * X(status)  normalised, with X the same for every w. The factor
    #   sum_w P(w) = 1 cancels in the normalisation, so None, "W1" and "W2" must all agree.
    table = {s: {"Open": 0.5, "Congested": 0.3, "Blocked": 0.2} for s in STATUSES}
    table["Blocked"] = {"Open": 0.1, "Congested": 0.1, "Blocked": 0.8}
    model = tiny_cpt(table)
    reports = [("Citizen", "Blocked")]
    assert status_posterior(None, reports, model) == pytest.approx(status_posterior("W1", reports, model))
    assert status_posterior("W2", reports, model) == pytest.approx(status_posterior("W1", reports, model))


def test_impossible_evidence_is_an_error():
    # What: evidence with probability zero under the model raises ValueError instead of dividing by zero.
    # Why: a model with a zero in a table must fail loudly.
    # By hand: the table below says a Citizen never reports Blocked, whatever the status.
    table = {s: {"Open": 0.5, "Congested": 0.5, "Blocked": 0.0} for s in STATUSES}
    with pytest.raises(ValueError):
        status_posterior("W1", [("Citizen", "Blocked")], tiny_cpt(table))


def test_unknown_weather_label_is_an_error(cpt):
    # What: a weather label that is not in the prior is rejected. Why: it cannot be looked up in the tables.
    with pytest.raises(ValueError):
        status_posterior("Fog", [], cpt)

