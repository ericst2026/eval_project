"""Run (or resume) an evaluation job.

Flow (doc/user-guide/running.html):

1. Load the model profile and suite; expand the suite into leaf tasks
   (lm-eval tasks and evalkit's own evaluations such as mt_bench).
2. Check the capability matrix (and that a judge is given when needed)
   BEFORE sending any request.
3. Create the job (or reopen it with ``--resume``) and check the server.
4. For each task not yet done: choose/reuse its subset, evaluate exactly
   those documents, then store the per-sample records and the metric rows.
   The metric rows are written last, so a task only counts as done when
   everything is stored.

Resume works on two levels: finished tasks are skipped, and inside an
interrupted task the request cache (lm-eval tasks) or the answer cache
(custom evaluations) supplies what was already produced.
"""

from __future__ import annotations

import logging
from typing import Any

from evalkit import capabilities
from evalkit.backends import get_backend
from evalkit.catalog.dataset_registry import load_registry
from evalkit.config import ModelProfile, Suite, load_model_profile, load_suite
from evalkit.errors import CapabilityError, ConfigError, RunError
from evalkit.evaluations import get_evaluation
from evalkit.generation import check_repeats_sample, effective_generation, ignored_settings, is_greedy, task_overrides
from evalkit.lm_eval_bridge import TaskManagers
from evalkit.long_context import is_ruler_task, ruler_lengths, ruler_metadata
from evalkit.runner import progress
from evalkit.runner.custom_tasks import run_custom_task
from evalkit.runner.job import SEEDS, RunRequest, new_job_id, new_manifest, now_iso
from evalkit.runner.lm_factory import build_lm, request_cache_path
from evalkit.runner.plan import PlannedTask, plan_tasks
from evalkit.runner.records import build_records, load_request_log
from evalkit.runner.results import metric_rows
from evalkit.runner.subset import count_for, task_subset_spec
from evalkit.runner.task_state import ensure_subset, row_context, set_task_status
from evalkit.storage import StorageBackend, get_storage

log = logging.getLogger(__name__)


def run_job(request: RunRequest) -> str:
    """Run or resume a job and return its id.

    Raises:
        EvalkitError subclasses with actionable messages (config, capability,
        backend, run or storage problems).
    """
    storage = get_storage(request.storage)
    profile = load_model_profile(request.model)
    suite = load_suite(request.suite)
    managers = TaskManagers(ruler_metadata=lambda: ruler_metadata(profile.tokenizer, _ruler_lengths(request, profile)))
    plan = plan_tasks(suite, managers, request.tasks or None, request.exclude or None)
    capabilities.check_tasks(profile, {t.name: t.request_type for t in plan})
    _check_decoding(plan, profile)
    _check_images(plan, profile)
    _check_judge(request, plan)
    uses_ruler = any(is_ruler_task(t.name) for t in plan)

    job = _open_job(storage, request, profile, suite, plan, _ruler_lengths(request, profile) if uses_ruler else None)
    progress.emit_plan(job, resumed=bool(request.resume), n_docs={
        t.name: count_for(task_subset_spec(request.subset, t.limit, t.n_total), t.n_total) for t in plan})
    try:
        get_backend(profile.backend).preflight(profile)
        _run_plan(plan, job, request, profile, managers, storage)
    except BaseException:  # a failed task, a server error or Ctrl+C: tell a watching program the job stopped
        progress.emit("job_done", job, status="failed")
        raise
    failed = [n for n, t in job["tasks"].items() if t["status"] == "failed"]
    job["status"] = "failed" if failed else "finished"
    job["finished_at"] = now_iso()
    storage.save_job(job)
    progress.emit("job_done", job, status=job["status"])
    return job["job_id"]


def _run_plan(plan: list[PlannedTask], job: dict, request: RunRequest, profile: ModelProfile,
              managers: TaskManagers, storage: StorageBackend) -> None:
    """Run every task of the plan that is not finished yet."""
    lm = None  # the lm-eval model is created on the first lm-eval task
    count_tokens = _token_counter(profile)
    revisions = {name: entry.get("revision") for name, entry in load_registry().items()}

    for task in plan:
        if job["tasks"][task.name]["status"] in ("done", "awaiting_sandbox"):
            log.info("skip %s (already %s)", task.name, job["tasks"][task.name]["status"])
            progress.emit("task_skip", job, **progress.task_fields(job, task.name),
                          status=job["tasks"][task.name]["status"])
            continue
        if get_evaluation(task.name):
            run_custom_task(task, job, request, profile, storage, revisions)
            continue
        if lm is None:
            lm = build_lm(profile, storage.work_dir(job["job_id"]), request.sampling_seed)
        _run_task(task, job, request, profile, lm, managers.for_task(task.name), storage, count_tokens, revisions)


# Profile fields that change what the model is asked or how it decodes: a job must not mix them.
GENERATION_SETTINGS = ("served_model_name", "model_path", "endpoint", "gen_kwargs", "task_gen_kwargs",
                       "max_gen_toks", "max_length",
                       "apply_chat_template", "chat_template_args", "system_instruction", "chat_extra_body",
                       "thinking", "think_end_token")


def profile_gen_kwargs_for(task: PlannedTask, profile: ModelProfile) -> dict[str, Any]:
    """Generation settings passed to lm-eval for one task (see evalkit.generation.task_overrides).

    Profile gen_kwargs < suite entry gen_kwargs < profile task_gen_kwargs; lm-eval then
    applies the result over the task YAML's generation_kwargs (step 3 of evalkit.generation).
    The same function feeds runs, `params`, the decoding checks and the resume check."""
    return task_overrides(task.name, task.suite_entry, task.sampling, task.task_gen_keys, task.entry_gen_kwargs,
                          profile.gen_kwargs, profile.task_gen_kwargs)


def _check_images(plan: list[PlannedTask], profile) -> None:
    """Image tasks need a profile that sends images (max_images > 0, vLLM chat endpoint)."""
    image_tasks = [t.name for t in plan if t.images]
    if image_tasks and not profile.max_images:
        listing = ", ".join(image_tasks[:5]) + (f" and {len(image_tasks) - 5} more" if len(image_tasks) > 5 else "")
        raise ConfigError(
            f"{listing}: image task(s), but model profile '{profile.name}' sends no images (max_images: 0). "
            "Use a vision-language profile (backend vllm, endpoint chat, max_images >= 1), e.g. "
            "qwen3.5-4b-vl-thinking; a text-only model cannot answer them.")


def _check_decoding(plan: list[PlannedTask], profile: ModelProfile) -> None:
    """Before anything runs: several answers per problem require sampling (see evalkit.generation)."""
    problems = [p for t in plan if (p := check_repeats_sample(
        t.name, t.repeats, t.task_decoding or {}, profile_gen_kwargs_for(t, profile)))]
    if problems:
        raise ConfigError(" ; ".join(problems))
    if profile.thinking:
        # chat_code tasks (metadata.chat_code: true) extract the code from a chat answer, e.g. LiveCodeBench
        code = [t.name for t in plan if t.request_type == "EXEC" and not t.prefills_reply and not t.chat_code]
        if code:
            raise ConfigError(
                f"thinking mode cannot score {', '.join(code)}: these code tasks expect bare code that continues "
                "the prompt, but a thinking model answers with reasoning and then markdown, which their scoring "
                "cannot read. Evaluate code with the non-thinking profile.")
        prefilled = [t.name for t in plan if t.prefills_reply]
        if prefilled:
            raise ConfigError(
                f"thinking mode cannot run {', '.join(prefilled)}: these tasks write the start of the model's reply "
                "(gen_prefix), so the chat template closes the thinking block before it and the task would run in "
                "NON-thinking mode. Run them with the non-thinking profile, or leave them out (--exclude).")
    single_sampled = [t.name for t in plan if t.repeats == 1 and t.request_type in ("GEN", "EXEC")
                      and not is_greedy({**(t.task_decoding or {}), **profile_gen_kwargs_for(t, profile)})]
    if single_sampled:
        log.warning("%d task(s) take ONE sampled answer per problem (e.g. %s): their scores vary from run to run; "
                    "compare such results over repeated runs", len(single_sampled), ", ".join(single_sampled[:3]))
    for task in plan:
        if get_evaluation(task.name) and (note := ignored_settings(task.name, task.suite_entry, task.entry_gen_kwargs,
                                                                   profile.task_gen_kwargs)):
            log.warning(note)


def _check_judge(request: RunRequest, plan: list[PlannedTask]) -> None:
    custom = [t.name for t in plan if get_evaluation(t.name)]
    profile = load_model_profile(request.model)
    if custom and not get_backend(profile.backend).serves_chat_api:
        raise CapabilityError(f"{', '.join(custom)} talk(s) to the model over a chat API, which backend "
                              f"'{profile.backend}' does not have: serve the model with vLLM for these")
    judged = [t.name for t in plan if (e := get_evaluation(t.name)) and e.needs_judge]
    if judged and not request.judge:
        raise ConfigError(f"{', '.join(judged)} need(s) a judge model: add --judge <profile> "
                          "(a model profile of the judge, e.g. a strong local model on vLLM)")
    if request.judge:
        judge = load_model_profile(request.judge)  # fail now if the judge profile is invalid
        if not get_backend(judge.backend).serves_chat_api:
            raise CapabilityError(f"judge profile '{judge.name}' (backend {judge.backend}) has no chat API; "
                                  "judges must be served with vLLM")


def _ruler_lengths(request: RunRequest, profile: ModelProfile) -> list[int]:
    return ruler_lengths(request.ruler_lengths, profile.max_length)


def _open_job(storage: StorageBackend, request: RunRequest, profile: ModelProfile, suite: Suite,
              plan: list[PlannedTask], ruler: list[int] | None) -> dict[str, Any]:
    if request.resume:
        job = storage.load_job(request.resume)
        if job["model"]["name"] != profile.name or job["suite"]["name"] != suite.name:
            raise RunError(f"job {request.resume} was run with model '{job['model']['name']}' and suite "
                           f"'{job['suite']['name']}'; resume it with the same --model and --suite")
        if {k: v for k, v in job["subset"].items() if k != "entry_limits"} != request.subset.to_record():
            raise RunError(f"job {request.resume} used subset {job['subset']}; resume with the same subset options")
        if job["settings"].get("ruler_lengths") != ruler:
            raise RunError(f"job {request.resume} used RULER lengths {job['settings'].get('ruler_lengths')}; "
                           "resume with the same --ruler-lengths")
        changed = [k for k in GENERATION_SETTINGS if job["model"].get(k) != profile.to_record().get(k)]
        if changed:
            raise RunError(f"job {request.resume} was run with different model settings ({', '.join(changed)}); "
                           "results would mix two configurations. Start a new job instead of --resume.")
        moved = [t.name for t in plan if t.name in job["tasks"]
                 and job["tasks"][t.name].get("gen_overrides", profile_gen_kwargs_for(t, profile))
                 != profile_gen_kwargs_for(t, profile)]
        if moved:
            raise RunError(f"job {request.resume}: the generation settings of {', '.join(moved[:5])} changed "
                           "(suite gen_kwargs or profile task_gen_kwargs); start a new job instead of --resume.")
        relimited = [t.name for t in plan if t.name in job["tasks"] and job["tasks"][t.name].get("limit") != t.limit]
        if relimited:
            raise RunError(f"job {request.resume}: the suite's limit changed for {', '.join(relimited[:5])}; "
                           "start a new job instead of --resume.")
        if job["settings"].get("exclude", []) != request.exclude:
            raise RunError(f"job {request.resume} used --exclude {job['settings'].get('exclude', [])}; "
                           "resume with the same --exclude")
        if job["settings"].get("sampling_seed", 1234) != request.sampling_seed:
            raise RunError(f"job {request.resume} used --sampling-seed {job['settings'].get('sampling_seed', 1234)}; "
                           "resume with the same value")
        if job["settings"].get("judge") != request.judge:
            raise RunError(f"job {request.resume} used judge {job['settings'].get('judge')}; "
                           "resume with the same --judge")
        job["status"] = "running"
        return job
    tasks = [{"name": t.name, "suite_entry": t.suite_entry, "request_type": t.request_type,
              "num_fewshot": t.num_fewshot, "n_total": t.n_total, "dataset": t.dataset,
              "sampling": t.sampling, "repeats": t.repeats, "pass_k": list(t.pass_k),
              "gen_overrides": profile_gen_kwargs_for(t, profile), "limit": t.limit} for t in plan]
    suite_record = {"name": suite.name, "source": suite.source,
                    "entries": [{"name": e.name, "num_fewshot": e.num_fewshot, "limit": e.limit}
                                for e in suite.entries]}
    job = new_manifest(new_job_id(profile.name, suite.name), request, profile.to_record(), suite_record, tasks)
    limits = {e.name: e.limit for e in suite.entries if e.limit is not None}
    if limits:
        job["subset"]["entry_limits"] = limits  # per-entry limits of the suite (shown with the subset)
    job["settings"]["ruler_lengths"] = ruler  # None when the job has no RULER task
    job["settings"]["judge"] = request.judge  # None when the job has no judged task
    job["settings"]["exclude"] = request.exclude  # tasks deliberately left out (shown in reports' settings)
    storage.save_job(job)
    log.info("job %s created with %d tasks", job["job_id"], len(tasks))
    return job


def _answer_budget_error(exc: BaseException | None) -> Any:
    """The AnswerBudgetTooLarge behind ``exc`` (lm-eval may wrap it), or None."""
    from evalkit.backends.lm_models import AnswerBudgetTooLarge

    while exc is not None:
        if isinstance(exc, AnswerBudgetTooLarge):
            return exc
        exc = exc.__cause__ or exc.__context__
    return None


def _run_task(task: PlannedTask, job: dict, request: RunRequest, profile: ModelProfile, lm: Any,
              task_manager: Any, storage: StorageBackend, count_tokens: Any, revisions: dict) -> None:
    from lm_eval import simple_evaluate

    from evalkit.lm_eval_bridge import use_pinned_git_hash

    use_pinned_git_hash()  # no `git describe` ("fatal: not a git repository")
    job_id = job["job_id"]
    subset = ensure_subset(storage, job_id, task.name, task_subset_spec(request.subset, task.limit, task.n_total),
                           task.n_total)
    # EXEC tasks: lm-eval only GENERATES the code (predict_only). Model code is
    # never executed here; it is scored by the code executor below.
    exec_pending = task.request_type == "EXEC"
    started = now_iso()
    set_task_status(storage, job, task.name, "running", n_docs=subset["n_selected"])
    log.info("running %s (%d of %d docs)", task.name, subset["n_selected"], task.n_total)
    # Step 3 of evalkit.generation: evalkit's override for this task. lm-eval applies it with
    # generation_kwargs.update(...) on generate_until tasks only (scored tasks ignore it).
    gen_kwargs = profile_gen_kwargs_for(task, profile)
    answer_budget = None

    def evaluate(gen: dict[str, Any]) -> dict:
        return simple_evaluate(
            model=lm, tasks=[task.name], task_manager=task_manager,
            samples={task.name: subset["indices"]} if subset["indices"] is not None else None,
            num_fewshot=task.num_fewshot,
            apply_chat_template=profile.apply_chat_template,
            system_instruction=profile.system_instruction,
            gen_kwargs=gen or None,
            bootstrap_iters=request.bootstrap_iters,
            use_cache=request_cache_path(storage.work_dir(job_id)),
            log_samples=True, predict_only=exec_pending,
            # lm-eval refuses unsafe tasks without this flag, even when only
            # generating. It is safe ONLY together with predict_only: lm-eval then
            # replaces the metrics with "bypass", so code_eval is never called.
            confirm_run_unsafe_code=exec_pending,
            **{**SEEDS, "torch_random_seed": request.sampling_seed},  # in-process sampling (backend hf)
        )

    try:
        try:
            lm_results = evaluate(gen_kwargs)
        except Exception as exc:
            too_large = _answer_budget_error(exc)
            if too_large is None or too_large.fitting < 1:
                raise
            # Step 4 of evalkit.generation. Nothing was sent yet: run again with the largest
            # answer budget that fits (it overrides every earlier max_gen_toks / max_tokens).
            answer_budget = {"task_limit": too_large.requested, "used": too_large.fitting,
                             "longest_prompt_tokens": too_large.longest_prompt,
                             "max_length": profile.max_length}
            log.warning("%s asks for up to %d new tokens, but its longest prompt (%d tokens) leaves room for only "
                        "%d within max_length %d: generating with max_gen_toks %d (recorded with the results). "
                        "Where the server's max_model_len allows more, raise max_length in the model profile.",
                        task.name, too_large.requested, too_large.longest_prompt, too_large.fitting,
                        profile.max_length, too_large.fitting)
            lm_results = evaluate({**gen_kwargs, too_large.key: too_large.fitting})
    except Exception as exc:
        job["status"] = "failed"
        set_task_status(storage, job, task.name, "failed", error=f"{type(exc).__name__}: {exc}"[:500])
        raise RunError(f"task {task.name} failed: {exc}. Fix the cause and continue with "
                       f"`python main.py run --resume {job_id} ...`") from exc

    request_log = load_request_log(storage.work_dir(job_id) / "requests.jsonl")
    records = build_records(task.name, task.request_type, lm_results["samples"].get(task.name, []),
                            request_log, count_tokens)
    storage.save_samples(job_id, task.name, records)
    unfinished = [r for r in records if r.get("thinking_finished") is False]
    if unfinished:
        # thinking_finished is per question; with repeats (avg@k) count the empty answers too
        n_answers = sum(len(r.get("outputs") or [None]) for r in records)
        repeats = f" ({_empty_answers(unfinished)} of {n_answers} answers)" if n_answers > len(records) else ""
        log.warning("%s: %d of %d questions%s never finished thinking (token limit) and count as wrong; "
                    "raise max_gen_toks if this is frequent", task.name, len(unfinished), len(records), repeats)
    context = row_context(job, task, profile, subset, started, "pending_sandbox" if exec_pending else "done",
                          revisions)
    # The decoding parameters this task's requests really used (task YAML + profile override).
    config = (lm_results.get("configs") or {}).get(task.name, {})
    context["generation"] = effective_generation(config.get("output_type"), config.get("generation_kwargs"),
                                                 None, profile.max_gen_toks)
    if answer_budget:
        context["answer_budget_capped"] = answer_budget
    context["num_fewshot_used"] = (lm_results.get("n-shot") or {}).get(task.name)
    context["thinking"] = profile.thinking
    if profile.thinking:
        context["thinking_unfinished"] = unfinished
    context["sampling"] = task.sampling
    context["repeats"] = task.repeats
    context["pass_k"] = list(task.pass_k)
    context["gen_overrides"] = profile_gen_kwargs_for(task, profile)
    storage.save_task_result(job_id, task.name, {"task": task.name, "rows": metric_rows(task.name, lm_results, context),
                                                 "context": context})
    set_task_status(storage, job, task.name, "awaiting_sandbox" if exec_pending else "done")
    if exec_pending:
        _score_in_sandbox(storage, job, task.name)


def _empty_answers(records: list[dict]) -> int:
    """Empty answers in these records (an unfinished thinking block leaves an empty answer)."""
    return sum(1 for r in records for out in (r.get("outputs") or []) if not str(out or "").strip())


def _score_in_sandbox(storage: StorageBackend, job: dict, task: str) -> None:
    from evalkit.sandbox import load_sandbox_settings, score_task

    settings = load_sandbox_settings()
    if not settings.enabled:
        log.warning("%s: code generated but NOT executed (code execution disabled in configs/sandbox.yaml). "
                    "Score later with `python main.py sandbox score %s`.", task, job["job_id"])
        return
    score_task(storage, job, task, settings)


def _token_counter(profile: ModelProfile) -> Any:
    """Count tokens with the profile's local tokenizer (None if it has none)."""
    if not profile.tokenizer:
        return None
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(profile.tokenizer)
    return lambda text: len(tokenizer.encode(text, add_special_tokens=False))
