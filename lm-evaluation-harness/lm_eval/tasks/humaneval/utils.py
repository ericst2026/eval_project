import evaluate as hf_evaluate


# evalkit: load code_eval lazily (on first scoring call) instead of at import.
# The import-time self-test executed code while merely BUILDING the task, which
# fails on Windows and runs code outside the sandbox. evalkit runs the same
# self-test inside the sandbox before scoring. See docs/development/LM_EVAL_CHANGES.md.
compute_ = None


def pass_at_k(references: list[str], predictions: list[list[str]], k: list[int] = None):
    global compute_
    assert k is not None
    if isinstance(k, int):
        k = [k]
    if compute_ is None:
        compute_ = hf_evaluate.load("code_eval")
    res = compute_.compute(
        references=references,
        predictions=predictions,
        k=k,
    )
    return res[0]


def build_predictions(resps: list[list[str]], docs: list[dict]) -> list[list[str]]:
    return [[doc["prompt"] + r for r in resp] for resp, doc in zip(resps, docs)]


def build_predictions_instruct(
    resps: list[list[str]], docs: list[dict]
) -> list[list[str]]:
    return [
        [
            doc["prompt"] + (r if r.find("```") == -1 else r[: r.find("```")])
            for r in resp
        ]
        for resp, doc in zip(resps, docs)
    ]
