"""Command line interface (``python main.py <command>`` or ``evalkit <command>``).

Commands:
    run --model M --suite S    run (or --resume) an evaluation job
    jobs                       list jobs
    jobs --rename [--apply]    rename old <time>_<model>_<suite> jobs to <model>_<suite>_<time>
    mock-server                fake vLLM server for tests
    check-data [--load]        audit local data against every lm-eval task
    check-env                  compare installed packages with requirements/base.txt
    catalog [--suite NAME]     build outputs/catalog/BENCHMARK_CATALOG.md
    params --model M [--suite S]  per-task decoding parameters -> outputs/catalog/GENERATION_PARAMETERS.md
    dev registry               regenerate configs/datasets.yaml (needs internet)
    dev tokenizers             download Qwen (>= 3) tokenizers into data/tokenizers/ (needs internet)
    lm-eval <args...>          raw lm-eval CLI with the offline loader installed

Each command is a small ``_cmd_*`` function; add a new one by writing the
function and one ``add_parser`` block in ``build_parser``.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

from evalkit import paths
from evalkit.errors import EvalkitError

log = logging.getLogger("evalkit")


def _cmd_check_env(args: argparse.Namespace) -> int:
    from evalkit import env_check

    findings = env_check.run_checks()
    marks = {"ok": "ok   ", "warn": "WARN ", "error": "ERROR"}
    for f in findings:
        print(f"{marks[f.level]} {f.topic:18s} {f.message}")
    errors = [f for f in findings if f.level == "error"]
    if any(f.topic in ("packages", "typing_extensions", "imports") and f.level != "ok" for f in findings):
        print("\nInstall the tested versions (from the project folder):\n  " + env_check.fix_command())
    print(f"\n{len(errors)} error(s), {sum(f.level == 'warn' for f in findings)} warning(s)")
    return 1 if errors else 0


def _cmd_check_data(args: argparse.Namespace) -> int:
    from evalkit import datacheck

    results = datacheck.audit(load=args.load, families=set(args.family) if args.family else None)
    datacheck.write_report(results, args.out)
    summary = datacheck.summarize(results)
    print(f"tasks scanned : {summary['tasks_total']}")
    print(f"tasks runnable: {summary['tasks_ok']}")
    print(f"complete families ({len(summary['families_complete'])}): {', '.join(summary['families_complete'])}")
    print(f"partial families ({len(summary['families_partial'])}):")
    for family, counts in summary["families_partial"].items():
        print(f"  {family:30s} {counts}")
    bad = [r for r in results if r.status in ("missing", "broken")]
    for r in bad:
        print(f"  [{r.status}] {r.task}: {r.detail}")
    print(f"\nfull report: {args.out}")
    return 1 if bad else 0


def _cmd_catalog(args: argparse.Namespace) -> int:
    from evalkit.catalog.build import build_catalog, write_catalog

    md_path = write_catalog(build_catalog(args.suite), paths.CATALOG_DIR)
    print(f"catalog written: {md_path}")
    return 0


def _cmd_check_sampling(args: argparse.Namespace) -> int:
    from evalkit.sampling_check import check_sampling

    results = check_sampling(args.model)
    for r in results:
        print(f"  [{'OK  ' if r.ok else 'FAIL'}] {r.name}: {r.distinct} distinct of {r.total} (expected {r.expected})")
    ok = all(r.ok for r in results)
    print("sampling behaves as pass@k needs" if ok else
          "PROBLEM: sampled multi-answer results (code_sampled, pass@k) from this server are not trustworthy")
    return 0 if ok else 1


def _cmd_check_thinking(args: argparse.Namespace) -> int:
    from evalkit.sampling_check import check_thinking

    results = check_thinking(args.model)
    for r in results:
        print(f"  [{'OK  ' if r.ok else 'FAIL'}] {r.name}")
    ok = all(r.ok for r in results)
    print("the server answers in the profile's mode" if ok else
          "PROBLEM: the server does not answer in the profile's thinking mode; results would be in the wrong mode")
    return 0 if ok else 1


def _cmd_params(args: argparse.Namespace) -> int:
    from evalkit.catalog.gen_params import collect, default_out, write_markdown

    out = write_markdown(collect(args.model, args.suite), args.out or default_out())
    print(f"generation parameters written: {out}")
    return 0


def _cmd_bundle(args: argparse.Namespace) -> int:
    from evalkit.bundle import build_bundle, verify_bundle

    if args.bundle_cmd == "build":
        print(f"bundle manifest: {build_bundle(args.out)}")
        return 0
    result = verify_bundle(args.root)
    print(f"files checked: {result.checked}, missing: {len(result.missing)}, changed: {len(result.changed)}")
    for name in (result.missing + result.changed)[:50]:
        print(f"  problem: {name}")
    print("bundle OK" if result.ok else "bundle DAMAGED: copy it again")
    return 0 if result.ok else 1


def _cmd_dev_docs(args: argparse.Namespace) -> int:
    from evalkit import docs_tools

    print(f"CLI reference written: {docs_tools.write_cli_reference(build_parser())}")
    if not args.no_build:
        print(f"HTML site not rebuilt: {docs_tools.SOURCES_REMOVED}")
    return 0


def _cmd_dev_registry(args: argparse.Namespace) -> int:
    from evalkit.catalog.dataset_registry import build_registry, write_registry

    registry = build_registry()
    print(f"{len(registry)} datasets written to {write_registry(registry)}")
    return 0


def _cmd_dev_tokenizers(args: argparse.Namespace) -> int:
    from evalkit.tokenizers import download_tokenizers

    for name in ("httpx", "httpx2", "huggingface_hub"):  # one line per request otherwise
        logging.getLogger(name).setLevel(logging.WARNING)
    print(f"tokenizer index written: {download_tokenizers(args.repo or None)}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    from evalkit.runner import RunRequest, SubsetSpec, run_job

    subset = SubsetSpec(mode=args.sample if args.limit else "full", size=args.limit, seed=args.seed)
    request = RunRequest(
        model=args.model, suite=args.suite,
        tasks=[t.strip() for t in args.tasks.split(",")] if args.tasks else [],
        exclude=[t.strip() for t in args.exclude.split(",")] if args.exclude else [],
        subset=subset, bootstrap_iters=args.bootstrap_iters, resume=args.resume, storage=args.storage,
        ruler_lengths=[int(x) for x in args.ruler_lengths.split(",") if x.strip()], judge=args.judge,
        sampling_seed=args.sampling_seed,
    )
    server = None
    if args.start_mock:
        from evalkit.mock_server import MockServer

        server = MockServer(port=args.mock_port).start()
    try:
        job_id = run_job(request)
    finally:
        if server:
            server.stop()
    print(f"job finished: {job_id}")
    return 0


def _cmd_jobs(args: argparse.Namespace) -> int:
    from evalkit.reports.job_data import describe_subset
    from evalkit.storage import get_storage

    storage = get_storage(args.storage)
    if args.rename is not None:
        return _rename_jobs(args, storage)
    if args.regroup:
        if not hasattr(storage, "regroup"):
            raise SystemExit(f"storage '{args.storage}' has no folder layout to regroup")
        ids = [j["job_id"] for j in storage.list_jobs()] if args.regroup == ["all"] else args.regroup
        for job_id in ids:
            print(f"{job_id}: {storage.regroup(job_id)} subtask folders moved, benchmark summaries written")
        return 0
    jobs = storage.list_jobs()
    if not jobs:
        print("no jobs yet")
    for job in jobs[: args.limit]:
        states = [t["status"] for t in job["tasks"].values()]
        done = sum(s in ("done", "awaiting_sandbox") for s in states)
        part = describe_subset(job["subset"])
        print(f"{job['job_id']:50s} {job['status']:9s} tasks {done}/{len(states)}  subset: {part}")
    return 0


def _rename_jobs(args: argparse.Namespace, storage) -> int:
    """``jobs --rename [JOB ...] [--apply]``: old <time>_<model>_<suite> ids -> <model>_<suite>_<time>."""
    from evalkit.storage import rename

    root = getattr(storage, "root", None)
    if root is None:
        raise SystemExit(f"storage '{args.storage}' has no job folders to rename")
    reports_dir = paths.OUTPUT_DIR / "reports"
    plan = rename.plan_rename(root, reports_dir, args.rename or None, args.include_running)
    for old, new in plan.mapping.items():
        print(f"{old}  ->  {new}")
    for job_id, reason in plan.skipped:
        print(f"skipped {job_id}: {reason}")
    if not plan.mapping:
        print("nothing to rename" if plan.skipped else
              "no job to rename (every job already has the <model>_<suite>_<time> form)")
        return 1 if plan.skipped and args.rename else 0
    print(f"{plan.occurrences} reference(s) in {len(plan.files)} text file(s) (jobs and {reports_dir}); "
          f"{len(plan.report_renames)} report file(s) renamed")
    if not args.apply:
        print("dry run: nothing changed. Run again with --apply to rename.")
        return 0
    mapping_file = rename.mapping_path(paths.OUTPUT_DIR)
    renamed, problems = rename.apply_rename(plan, root, mapping_file)
    for problem in problems:
        print(f"problem: {problem}")
    print(f"renamed {renamed} of {len(plan.mapping)} job(s); old -> new list: {mapping_file}")
    return 1 if problems else 0


def _cmd_report(args: argparse.Namespace) -> int:
    from evalkit import reports
    from evalkit.storage import get_storage

    storage = get_storage(args.storage)
    out_dir = args.out or paths.OUTPUT_DIR / "reports"
    if args.report_type == "run":
        path = reports.build_run_report(reports.JobData(storage, args.job), out_dir)
    elif args.report_type == "compare":
        path = reports.build_compare_report([reports.JobData(storage, j) for j in args.jobs], out_dir)
    elif args.report_type == "history":
        path = reports.build_history_report(storage, args.model, args.suite, out_dir, args.min_drop / 100)
    elif args.report_type == "reference":
        from evalkit.reports.reference_report import build_reference_report

        path = build_reference_report(reports.JobData(storage, args.job), args.reference, args.as_model, out_dir)
    elif args.report_type == "runs":
        from evalkit.reports.runs_report import build_runs_report

        path = build_runs_report([reports.JobData(storage, j) for j in args.jobs], out_dir)
    else:
        path = reports.build_error_report(reports.JobData(storage, args.job), args.task, out_dir)
    print(f"report written: {path} (and .html)")
    return 0


def _cmd_sandbox(args: argparse.Namespace) -> int:
    import tempfile

    from evalkit.sandbox import docker_sandbox, load_sandbox_settings, scoring
    from evalkit.storage import get_storage

    settings = load_sandbox_settings()
    if args.sandbox_cmd == "build":
        docker_sandbox.build_image(settings.docker.image)
        print(f"built {settings.docker.image}")
    elif args.sandbox_cmd == "check":
        print(f"code execution enabled : {settings.enabled}")
        print(f"backend                : {settings.backend}")
        if settings.backend == "docker":
            print(f"docker responding      : {docker_sandbox.docker_available()}")
            print(f"image {settings.docker.image:17s}: {docker_sandbox.image_exists(settings.docker.image)}")
        # The self-test runs only our own trusted test programs, so it is
        # allowed even while execution of MODEL code is disabled.
        print(f"interpreter            : {scoring.interpreter_note(settings)}")
        # ignore_cleanup_errors: a virus scanner may still hold a just-written file (WinError 32)
        with tempfile.TemporaryDirectory(prefix="evalkit-sandbox-", ignore_cleanup_errors=True) as scratch:
            scoring.run_self_test(settings, Path(scratch))
        print("self-test              : passed (pass/fail, network, writes, processes, exit, timeout)")
    else:
        storage = get_storage(args.storage)
        job = storage.load_job(args.job)
        pending = [t for t, v in job["tasks"].items() if v["status"] == "awaiting_sandbox"]
        if not pending:
            print("no tasks are waiting for the sandbox in this job")
        for task in pending:
            scoring.score_task(storage, job, task, settings)
            print(f"scored {task}")
    return 0


def _cmd_judge(args: argparse.Namespace) -> int:
    from evalkit.judges import make_judge

    out_dir = args.out or paths.OUTPUT_DIR / "judge_validation"
    if args.task == "simpleqa":
        from evalkit.judges.simpleqa_check import check_simpleqa_judge

        path = check_simpleqa_judge(make_judge(args.judge), args.limit, args.seed, out_dir)
    else:
        from evalkit.judges.validation import validate_judge

        path = validate_judge(make_judge(args.judge), args.limit, args.seed, out_dir)
    print(f"judge validation report: {path} (and .html)")
    return 0


def _cmd_mock_server(args: argparse.Namespace) -> int:
    from evalkit.mock_server import serve

    serve(port=args.port)
    return 0


def _cmd_lm_eval(argv: list[str]) -> int:
    from evalkit import offline

    offline.install()
    from lm_eval.__main__ import cli_evaluate

    sys.argv = ["lm_eval", *argv]
    cli_evaluate()
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser with every sub-command."""
    parser = argparse.ArgumentParser(prog="evalkit", description="Offline LLM evaluation on lm-eval.")
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("check-data", help="audit local datasets against lm-eval tasks")
    p.add_argument("--load", action="store_true", help="actually load every split (slower)")
    p.add_argument("--family", action="append", help="limit to a task family folder (repeatable)")
    p.add_argument("--out", type=Path, default=paths.OUTPUT_DIR / "data_check.json")
    p.set_defaults(func=_cmd_check_data)

    p = sub.add_parser("check-env", help="compare this Python environment with requirements/base.txt")
    p.set_defaults(func=_cmd_check_env)

    p = sub.add_parser("run", help="run (or resume) an evaluation job")
    p.add_argument("--model", required=True, help="model profile name (configs/models/<name>.yaml)")
    p.add_argument("--suite", required=True, help="suite name (configs/suites/<name>.yaml)")
    p.add_argument("--tasks", help="comma-separated subset of the suite's tasks or entries")
    p.add_argument("--exclude", help="comma-separated task/entry names or globs to leave out, e.g. '*gpqa*'")
    p.add_argument("--limit", type=float, help="partial run: a count (200) or a fraction (0.1)")
    p.add_argument("--sample", choices=["first", "random"], default="first",
                   help="with --limit: take the first documents or a seeded random sample")
    p.add_argument("--seed", type=int, default=1234, help="seed for --sample random")
    p.add_argument("--sampling-seed", type=int, default=1234,
                   help="base seed of sampled generation (temperature > 0); use a different value for each "
                        "repeated run, or the samples are identical")
    p.add_argument("--resume", metavar="JOB_ID", help="continue an interrupted job")
    p.add_argument("--bootstrap-iters", type=int, default=1000,
                   help="bootstrap resamples for stderr of non-mean metrics (0 = skip)")
    p.add_argument("--judge", help="judge model profile for judged evaluations (mt_bench)")
    p.add_argument("--ruler-lengths", default="4096,8192,16384,32768",
                   help="RULER context lengths in tokens, comma-separated (capped at the profile's max_length)")
    p.add_argument("--storage", default="files", help="storage backend")
    p.add_argument("--start-mock", action="store_true", help="start the mock vLLM server for this run")
    p.add_argument("--mock-port", type=int, default=8765)
    p.set_defaults(func=_cmd_run)

    p = sub.add_parser("jobs", help="list evaluation jobs")
    p.add_argument("--limit", type=int, default=30)
    p.add_argument("--storage", default="files")
    p.add_argument("--regroup", nargs="+", metavar="JOB",
                   help="move the subtasks of jobs stored in the old flat layout into their benchmark folders "
                        "and write each benchmark's summary ('all' = every job)")
    p.add_argument("--rename", nargs="*", metavar="JOB",
                   help="rename jobs with old ids (<time>_<model>_<suite>) to <model>_<suite>_<time>, with every "
                        "reference in the jobs and outputs/reports/; no JOB = all such jobs. Dry run unless --apply")
    p.add_argument("--apply", action="store_true", help="with --rename: really rename (default: only show what would change)")
    p.add_argument("--include-running", action="store_true",
                   help="with --rename: also jobs whose status is 'running' (only if no evaluation is using them)")
    p.set_defaults(func=_cmd_jobs)

    report = sub.add_parser("report", help="analysis reports (Markdown + HTML in outputs/reports/)")
    report.add_argument("--storage", default="files")
    report.add_argument("--out", type=Path, help="output folder (default outputs/reports)")
    rsub = report.add_subparsers(dest="report_type", required=True)
    p = rsub.add_parser("run", help="one job: results, reliability, limitations")
    p.add_argument("job")
    p = rsub.add_parser("compare", help="2+ jobs against the first (baseline)")
    p.add_argument("jobs", nargs="+")
    p = rsub.add_parser("history", help="one model (or glob for a family) over time, regression alerts")
    p.add_argument("--model", required=True, help="profile name or glob, e.g. 'qwen2.5-*'")
    p.add_argument("--suite", help="restrict to one suite")
    p.add_argument("--min-drop", type=float, default=1.0, help="alert threshold in points (default 1.0)")
    p = rsub.add_parser("reference", help="one job vs PUBLISHED scores (configs/references/<id>.yaml)")
    p.add_argument("job")
    p.add_argument("--reference", required=True, help="reference id, e.g. qwen3_base, qwen25_base, qwen25_instruct")
    p.add_argument("--as", dest="as_model", help="model name in the reference, e.g. Qwen3-4B-Base "
                                                  "(default: matched from the served model name)")
    p = rsub.add_parser("runs", help="repeated runs of one configuration: mean +- SD per benchmark")
    p.add_argument("jobs", nargs="+")
    p = rsub.add_parser("errors", help="error analysis of one task in one job")
    p.add_argument("job")
    p.add_argument("task")
    report.set_defaults(func=_cmd_report)

    sandbox = sub.add_parser("sandbox", help="execute and score EXEC tasks (HumanEval, MBPP)")
    ssub = sandbox.add_subparsers(dest="sandbox_cmd", required=True)
    ssub.add_parser("build", help="build the image for the optional docker backend (online)")
    ssub.add_parser("check", help="run the isolation self-test of the configured backend")
    p = ssub.add_parser("score", help="execute and score the EXEC tasks of a job")
    p.add_argument("job")
    p.add_argument("--storage", default="files")
    sandbox.set_defaults(func=_cmd_sandbox)

    judge = sub.add_parser("judge", help="judge models: validate against human labels")
    jsub = judge.add_subparsers(dest="judge_cmd", required=True)
    p = jsub.add_parser("validate", help="check a judge: MT-Bench human agreement or SimpleQA grader probes")
    p.add_argument("--judge", required=True, help="judge model profile")
    p.add_argument("--task", choices=["mt_bench", "simpleqa"], default="mt_bench",
                   help="mt_bench: agreement with 3,355 human judgments; simpleqa: grader probes with known grades")
    p.add_argument("--limit", type=int, default=300, help="items to sample (mt_bench: judgments; simpleqa: questions)")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--out", type=Path, help="output folder (default outputs/judge_validation)")
    judge.set_defaults(func=_cmd_judge)

    p = sub.add_parser("mock-server", help="run the fake vLLM server (tests/demos)")
    p.add_argument("--port", type=int, default=8765)
    p.set_defaults(func=_cmd_mock_server)

    p = sub.add_parser("check-sampling", help="check the server: greedy is deterministic, seeds give different "
                                              "samples (needed for pass@k); 12 short requests")
    p.add_argument("--model", required=True, help="vllm model profile name")
    p.set_defaults(func=_cmd_check_sampling)
    p = sub.add_parser("check-thinking", help="check the server answers in the profile's thinking / "
                                              "non-thinking mode (2 short requests)")
    p.add_argument("--model", required=True, help="vllm model profile name (with thinking: true/false)")
    p.set_defaults(func=_cmd_check_thinking)
    p = sub.add_parser("params", help="per-task decoding parameters of a model on a suite (no model call)")
    p.add_argument("--model", required=True, help="model profile name")
    p.add_argument("--suite", default="all", help="suite name (default: all)")
    p.add_argument("--out", type=Path, help="Markdown file (default: outputs/catalog/GENERATION_PARAMETERS.md)")
    p.set_defaults(func=_cmd_params)
    p = sub.add_parser("catalog", help="build the benchmark catalog (outputs/catalog/)")
    p.add_argument("--suite", action="append", help="only these suites (repeatable)")
    p.set_defaults(func=_cmd_catalog)

    bundle = sub.add_parser("bundle", help="build or verify the offline bundle")
    bsub = bundle.add_subparsers(dest="bundle_cmd", required=True)
    p = bsub.add_parser("build", help="copy everything for the offline machine + checksum manifest")
    p.add_argument("--out", type=Path, required=True, help="new folder OUTSIDE the project")
    p = bsub.add_parser("verify", help="check a copied bundle against its manifest")
    p.add_argument("--root", type=Path, default=paths.PROJECT_ROOT, help="bundle folder (default: this project)")
    bundle.set_defaults(func=_cmd_bundle)

    dev = sub.add_parser("dev", help="maintenance tools (registry needs internet)")
    dev_sub = dev.add_subparsers(dest="dev_cmd", required=True)
    p = dev_sub.add_parser("registry", help="regenerate configs/datasets.yaml (needs internet)")
    p.set_defaults(func=_cmd_dev_registry)
    p = dev_sub.add_parser("tokenizers", help="download tokenizer files (no weights) into data/tokenizers/ "
                                              "(needs internet; default: all Qwen >= 3 models)")
    p.add_argument("--repo", action="append", help="Hugging Face repo id, e.g. Qwen/Qwen3-8B (repeatable)")
    p.set_defaults(func=_cmd_dev_tokenizers)
    p = dev_sub.add_parser("docs", help="regenerate the CLI reference and build the HTML docs into doc/")
    p.add_argument("--no-build", action="store_true", help="only regenerate doc/reference/cli.html")
    p.set_defaults(func=_cmd_dev_docs)

    sub.add_parser("lm-eval", help="raw lm-eval CLI with the offline loader (args passed through)")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the CLI and return the process exit code."""
    argv = sys.argv[1:] if argv is None else argv
    # Windows consoles default to cp1252; lm-eval tables and non-English text need UTF-8.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    # Every command runs offline, except `dev registry` and `dev tokenizers`,
    # which use the Hub (development machine only). huggingface_hub reads the
    # offline switch at import time, so this must happen before anything imports it.
    if argv[:2] not in (["dev", "registry"], ["dev", "tokenizers"]):
        paths.apply_offline_env()
    else:
        os.environ.setdefault("HF_HOME", str(paths.process_scratch_dir() / "hf"))  # online; temporary, removed at exit
    if argv and argv[0] == "lm-eval":
        return _cmd_lm_eval(argv[1:])

    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(levelname)s %(name)s: %(message)s")
    try:
        return args.func(args)
    except EvalkitError as exc:
        # Expected problems: show the actionable message; the traceback only with -v.
        if args.verbose:
            import traceback

            traceback.print_exc()
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
