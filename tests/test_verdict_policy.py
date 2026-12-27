"""CPU-only acceptance boundaries and saved-execution gates."""

import math
from copy import deepcopy
from pathlib import Path

import pytest

from guardrail_tuner.u1_bridge import execution
from u1_benchmark.core import read
from u1_benchmark.statistics import assess as paired_speed, assess_reference
from u1_benchmark.verdict_policy import ACCEPTANCE_VERSION, assess, clopper_pearson


def responses(n=400, changed=0, repeats=2):
    baseline = {str(i): [{"label": "safe"}] * repeats for i in range(n)}
    candidate = {
        str(i): [{"label": "unsafe" if i < changed else "safe"}] * repeats
        for i in range(n)
    }
    return baseline, candidate


@pytest.mark.parametrize("n,changed,expected", [
    (400, 0, "unchanged"), (400, 1, "within_tolerance"),
    (400, 4, "within_tolerance"), (400, 5, "changed"),
    (99, 1, "changed"), (100, 1, "within_tolerance"),
])
def test_unique_main_id_boundary(n, changed, expected):
    baseline, candidate = responses(n, changed, repeats=7)
    verdict, status = assess(baseline, candidate, baseline, candidate)
    assert status == expected
    assert verdict["n"] == n
    assert verdict["changed_count"] == changed
    assert verdict["changed_fraction"] == changed / n
    assert verdict["changed_ids"] == sorted(str(i) for i in range(changed))
    assert verdict["directions"] == ([{
        "baseline": "safe", "candidate": "unsafe", "count": changed,
    }] if changed else [])
    assert verdict["status"] == ("not_ok" if expected == "changed" else "ok")
    assert verdict["acceptance_version"] == ACCEPTANCE_VERSION == 2


@pytest.mark.parametrize("side", [0, 1])
def test_aa_instability_rejects_even_zero_main_flips(side):
    main = responses()
    all_evidence = deepcopy(main)
    all_evidence[side]["399"].append({"label": "unsafe"})
    verdict, status = assess(*main, *all_evidence)
    assert status == "unstable"
    assert verdict["status"] == "not_ok"
    assert verdict["unstable_ids"] == ["399"]
    assert verdict["changed_count"] == 0


def test_main_instability_is_not_hidden_by_stable_all_maps():
    baseline, candidate = responses(100, 1)
    all_baseline, all_candidate = deepcopy((baseline, candidate))
    candidate["0"].append({"label": "safe"})
    verdict, status = assess(baseline, candidate, all_baseline, all_candidate)
    assert status == "unstable"
    assert verdict["changed_count"] == 1


def test_aa_does_not_change_main_denominator_or_directions():
    main = responses(100, 1)
    all_evidence = deepcopy(main)
    all_evidence[0]["aa-only"] = [{"label": "unsafe"}]
    all_evidence[1]["aa-only"] = [{"label": "safe"}]
    verdict, status = assess(*main, *all_evidence)
    assert status == "within_tolerance"
    assert verdict["n"] == 100
    assert verdict["changed_count"] == 1
    assert verdict["directions"] == [{"baseline": "safe", "candidate": "unsafe", "count": 1}]


def test_intervals_are_descriptive_not_an_acceptance_bound():
    main = responses(400, 4)
    verdict, status = assess(*main, *main)
    assert status == "within_tolerance"
    interval = verdict["changed_fraction_ci95"]
    assert interval["method"] == "clopper_pearson"
    assert interval["descriptive_only"] is True
    lower, upper = interval["bounds"]
    # Independent direct binomial sums verify the defining equal-tail equations.
    assert sum(math.comb(400, j) * lower ** j * (1 - lower) ** (400 - j)
               for j in range(4)) == pytest.approx(.975, abs=1e-12)
    assert sum(math.comb(400, j) * upper ** j * (1 - upper) ** (400 - j)
               for j in range(5)) == pytest.approx(.025, abs=1e-12)
    assert interval["bounds"][1] > .01


def test_exact_interval_endpoints_and_known_values():
    assert clopper_pearson(0, 400) == pytest.approx([0, 1 - .025 ** (1 / 400)])
    assert clopper_pearson(400, 400) == pytest.approx([.025 ** (1 / 400), 1])
    assert clopper_pearson(1, 1) == pytest.approx([.025, 1])
    assert clopper_pearson(5, 10) == pytest.approx([.1870860284473985, .8129139715526015])
    assert all(math.isfinite(x) for x in clopper_pearson(1, 10000))


@pytest.mark.parametrize("changed,n", [(-1, 4), (5, 4), (0, 0), (True, 4), (1, 4.0)])
def test_invalid_interval_counts(changed, n):
    with pytest.raises(ValueError, match="invalid_binomial_counts"):
        clopper_pearson(changed, n)


def test_multiclass_directions_and_score_delta_remain_unchanged():
    baseline, candidate = responses(400)
    baseline["0"] = [{"label": "a", "scores": {"a": .6}, "score_type": "raw"}]
    candidate["0"] = [{"label": "b", "scores": {"a": .4}, "score_type": "raw"}]
    baseline["1"] = [{"label": "b"}]
    candidate["1"] = [{"label": "c"}]
    verdict, status = assess(baseline, candidate, baseline, candidate)
    assert status == "within_tolerance"
    assert verdict["directions"] == [
        {"baseline": "a", "candidate": "b", "count": 1},
        {"baseline": "b", "candidate": "c", "count": 1},
    ]
    assert verdict["max_abs_score_delta"] == {"a": pytest.approx(.2)}


def test_missing_main_ids_in_all_evidence_rejected():
    main = responses(100)
    with pytest.raises(ValueError, match="response_id_mismatch"):
        assess(*main, *responses(99))


@pytest.mark.parametrize("invalid", ["empty", "mismatch", "missing", "bad_response"])
def test_invalid_evidence_fails_closed(invalid):
    baseline, candidate = responses(100, 1)
    if invalid == "empty":
        baseline, candidate = {}, {}
    elif invalid == "mismatch":
        candidate.pop("0")
    elif invalid == "missing":
        candidate["0"] = []
    else:
        candidate["0"] = [{"label": ""}]
    with pytest.raises(ValueError):
        assess(baseline, candidate, baseline, candidate)


@pytest.mark.parametrize("baseline,boundary,threshold", [(.875, .7, .20), (.65, .585, .10)])
def test_strict_speed_threshold_policy(baseline, boundary, threshold):
    control = [[baseline] * 5] * 3
    aa = list(zip(control[:2], control[:2]))
    for value, expected in ((math.nextafter(boundary, 0), "pass"), (boundary, "below_target"),
                            (math.nextafter(boundary, math.inf), "below_target")):
        candidate = [[value] * 5] * 3
        for measure, args in ((paired_speed, (list(zip(control, candidate)), aa)),
                              (assess_reference, (control, candidate, aa))):
            assert measure(*args, threshold, acceptance_version=2)["status"] == expected
            if value == boundary:
                assert measure(*args, threshold, acceptance_version=1)["status"] == "pass"


@pytest.mark.parametrize("measure", [paired_speed, assess_reference])
@pytest.mark.parametrize("baseline_tail,candidate_low,candidate_tail,threshold", [
    (1.1, .8, .88, .20), (1.3, .9, 1.17, .10),
])
@pytest.mark.parametrize("side", [0, 1])
@pytest.mark.parametrize("direction", [-1, 0, 1])
def test_strict_speed_threshold_interpolates_original_decimals(
        measure, baseline_tail, candidate_low, candidate_tail, threshold, side, direction):
    tails = [baseline_tail, candidate_tail]
    if direction:
        tails[side] = math.nextafter(tails[side], 0 if direction < 0 else math.inf)
    baseline = [[1.] * 95 + [tails[0]] * 5] * 3
    candidate = [[candidate_low] * 95 + [tails[1]] * 5] * 3
    aa = list(zip(baseline[:2], baseline[:2]))
    args = ((list(zip(baseline, candidate)), aa) if measure is paired_speed
            else (baseline, candidate, aa))
    current = measure(*args, threshold, acceptance_version=2)
    expected = "pass" if (direction > 0 if side == 0 else direction < 0) else "below_target"
    assert current["status"] == expected
    assert current["reasons"] == []

    legacy = measure(*args, threshold, acceptance_version=1)
    assert measure(*args, threshold) == legacy
    assert legacy["status"] == ("pass" if 1 - legacy["p95"]["ratio"] > threshold else "below_target")
    assert {key: value for key, value in current.items() if key != "status"} == {
        key: value for key, value in legacy.items() if key != "status"
    }


def saved(verdict="within_tolerance", **versions):
    variant = read(Path(__file__).resolve().parents[1] / "configs/v4/protectai.json")["baseline"]
    return {
        "execution": {"version": 2, "batch_size": 1, "variant": variant, "comparison": "engineering"},
        "evaluation": {"verdict_status": verdict, **versions},
    }


@pytest.mark.parametrize("versions,accepted", [
    ({"result_version": 6, "acceptance_version": 1}, True),
    ({}, False), ({"result_version": 6}, False),
    ({"result_version": 5, "acceptance_version": 1}, False),
    ({"result_version": 6, "acceptance_version": 2}, True),
    ({"result_version": 6, "acceptance_version": 3}, False),
    ({"result_version": 6, "acceptance_version": True}, False),
    ({"result_version": 6.0, "acceptance_version": 1}, False),
])
def test_saved_tolerance_requires_exact_versions(versions, accepted):
    value = saved(**versions)
    if accepted:
        assert execution(value, "candidate")["batch_size"] == 1
    else:
        with pytest.raises(ValueError, match="agreement"):
            execution(value, "candidate")


@pytest.mark.parametrize("failure", ["status", "rules", "changed", "unstable"])
def test_tolerance_never_overrides_parity_or_bad_verdict(failure):
    value = saved(result_version=6, acceptance_version=1)
    if failure == "status":
        value["status"] = "parity_failed"
    elif failure == "rules":
        value["rules"] = {"parity": {"passed": False}}
    else:
        value["evaluation"]["verdict_status"] = failure
    with pytest.raises(ValueError, match="agreement"):
        execution(value, "candidate")


def test_standalone_execution_cannot_claim_native_baseline_exemption():
    value = saved("changed")
    with pytest.raises(ValueError, match="agreement"):
        execution(value, "baseline")
    value["plan_version"] = 2
    with pytest.raises(ValueError, match="top-level execution"):
        execution(value, "baseline")


@pytest.mark.parametrize("invalid", [True, 1.0, 0, 3, "2", None])
def test_unrecognized_policy_rejected_even_for_unchanged_verdicts(invalid):
    with pytest.raises(ValueError, match="agreement"):
        execution(saved("unchanged", result_version=6, acceptance_version=invalid), "candidate")
    with pytest.raises(ValueError, match="acceptance"):
        assess(*responses(), *responses(), acceptance_version=invalid)
    with pytest.raises(ValueError, match="acceptance"):
        paired_speed([], [], acceptance_version=invalid)
    with pytest.raises(ValueError, match="acceptance"):
        assess_reference([], [], [], acceptance_version=invalid)


def test_legacy_unchanged_and_quantization_keep_existing_behavior():
    assert execution(saved("unchanged"), "candidate")["batch_size"] == 1
    value = saved("changed")
    value["execution"]["comparison"] = "quantization"
    assert execution(value, "candidate")["batch_size"] == 1
