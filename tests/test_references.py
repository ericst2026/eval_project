"""Published-score references: files are complete, map to their suites, verdicts are computed correctly."""

import pytest

from evalkit.config import load_suite
from evalkit.reports.reference_report import REFERENCES_DIR, compare_benchmark, load_reference

REFS = sorted(p.stem for p in REFERENCES_DIR.glob("*.yaml"))


@pytest.mark.parametrize("ref_id", REFS)
def test_reference_maps_to_its_suite(ref_id):
    ref = load_reference(ref_id)
    suite_entries = {e.name for e in load_suite(ref["suite"]).entries}
    for name, bench in ref["benchmarks"].items():
        assert bench.get("setting"), name
        if bench.get("evalkit"):
            for spec in bench["evalkit"]:
                assert spec["entry"] in suite_entries, (ref_id, name, spec["entry"])
                assert {"metric", "filter"} <= set(spec), (ref_id, name)
        else:
            assert bench.get("why"), f"{ref_id}/{name}: say why it is not reproducible"
    for model, values in ref["models"].items():
        unknown = set(values) - set(ref["benchmarks"])
        assert not unknown, (ref_id, model, unknown)
        assert all(0 <= v <= 100 for v in values.values()), (ref_id, model)


class FakeJob:
    """Just enough of JobData for compare_benchmark."""

    def __init__(self, rows):
        self.tasks = [r["task"] for r in rows]
        self.manifest = {"tasks": {r["task"]: {"suite_entry": r["entry"]} for r in rows}}
        self._rows = {r["task"]: [r] for r in rows}

    def rows(self, task):
        return self._rows[task]


def _row(task, entry, value, n, metric="pass@1", filter_name="none"):
    se = (value * (1 - value) / n) ** 0.5
    return {"task": task, "entry": entry, "metric": metric, "filter": filter_name, "value": value, "stderr": se,
            "n_evaluated": n}


def test_verdicts_and_evalplus_style_mean():
    job = FakeJob([_row("humaneval", "humaneval", 0.60, 164), _row("mbpp", "mbpp", 0.70, 500)])
    bench = {"setting": "0-shot", "combine": "mean",
             "evalkit": [{"entry": "humaneval", "metric": "pass@1", "filter": "none"},
                         {"entry": "mbpp", "metric": "pass@1", "filter": "none"}]}
    row = compare_benchmark(job, "EvalPlus", bench, 65.0)
    assert row["measured"] == pytest.approx(65.0) and row["verdict"] == "consistent"
    assert compare_benchmark(job, "EvalPlus", bench, 80.0)["verdict"] == "differs"
    small = FakeJob([_row("humaneval", "humaneval", 0.5, 4)])
    one = {"setting": "0-shot", "evalkit": [{"entry": "humaneval", "metric": "pass@1", "filter": "none"}]}
    assert compare_benchmark(small, "HumanEval", one, 90.0)["verdict"].startswith("too few samples")
    assert compare_benchmark(job, "X", {"setting": "-", "evalkit": None, "why": "gated"}, 50.0)["verdict"] == \
        "not reproducible"
