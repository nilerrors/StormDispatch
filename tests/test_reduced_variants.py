from evaluation import reduced_variants
from evaluation.reduced_variants import Outcome, compare, format_report, variants


def test_variant_count_is_every_combination_up_to_three_removed(scenario3):
    # What: the variants are every set of 0 to 3 responders. By hand: 10 responders give 1 + 10 + 45 + 120 = 176.
    removed_sets = variants(scenario3, 3)
    assert len(removed_sets) == 176
    assert len(set(removed_sets)) == 176
    assert removed_sets[0] == ()


def test_csp_and_greedy_agree_on_the_one_removed_variants(scenario3):
    # What: on Scenario 3 with at most one responder removed (11 variants), both CSP objectives give the greedy plan.
    # Why: this is the claim in the report (checked there on all 176 variants with 1000 worlds).
    count, tallies = compare(scenario3, max_removed=1, worlds=50, seed=12345)
    assert count == 11
    for tally in tallies.values():
        assert tally.same_plan == 11
        assert (tally.worse_estimated, tally.better_estimated, tally.worse_sampled, tally.better_sampled) == (0, 0, 0, 0)
        assert tally.differing == []


def test_a_difference_is_counted_and_listed(scenario3, monkeypatch):
    # Negative control: if the CSP met fewer deadlines than greedy, the tally must say so (it cannot always report 0).
    def fake_run_planner(scenario, overrides, worlds, seed):
        if overrides == reduced_variants.GREEDY:
            return Outcome((), 80.0, 60.0)
        return Outcome(("other",), 70.0, 65.0)
    monkeypatch.setattr(reduced_variants, "run_planner", fake_run_planner)
    count, tallies = compare(scenario3, max_removed=0, worlds=1, seed=0)
    tally = tallies["metric_major (default)"]
    assert (count, tally.same_plan, tally.worse_estimated, tally.better_sampled) == (1, 0, 1, 1)
    assert tally.differing == ["none removed: estimated 70.0 vs 80.0, sampled 65.0 vs 60.0"]
    assert "worse (est.)" in format_report("Scenario3", count, tallies, 0, 1, 0)[1]

