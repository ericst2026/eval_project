#!/usr/bin/env python3
"""Download the vision-language benchmarks on a machine WITH internet, for copying into evalkit.

This file is self-contained: copy just this one file to the other computer. It needs
Python 3.9+ and ``huggingface_hub`` (``pip install huggingface_hub``) for downloading;
``--verify`` needs only the standard library, so it also runs on the evaluation machine.

Only the files that are scored are downloaded: each benchmark is pinned to an exact Hub
revision and limited to its evaluation split (no training data, no answer-less test
splits, no image zips the parquet files already contain). None needs a Hugging Face
account. Total at the pinned revisions: 9.66 GB for all 22, 2.60 GB for the 16 under
500 MB (``--list`` shows each).

Usage (on the computer with internet)::

    python download_vision_benchmarks.py --list                  # benchmarks, sizes, no download
    python download_vision_benchmarks.py --out D:/vision_dl      # download all 22
    python download_vision_benchmarks.py --out D:/vision_dl --only mmmu,mathvista
    python download_vision_benchmarks.py --out D:/vision_dl --max-mb 500   # only the small ones

Re-running the same command resumes: finished, verified benchmarks are skipped and
interrupted files continue. Each benchmark is checked after download (size, and SHA-256
for every large file) against the Hub's own metadata for the pinned revision.

The output folder then contains::

    data/hf/<org>/<repo>/...          same layout as evalkit's data/hf/
    vision_manifest.json              every file with size + SHA-256 (for --verify)
    datasets_vision.yaml              registry entries for configs/datasets.yaml

Plugging into evalkit (on the evaluation machine)::

    1. Copy the whole output folder over (USB disk etc.).
    2. python download_vision_benchmarks.py --verify --out <copied folder>
    3. Copy <copied folder>/data/hf/* into <project>/data/hf/ (merging folders).
    4. Add the entries of datasets_vision.yaml to configs/datasets.yaml.
    5. python main.py check-data
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from fnmatch import fnmatch
from pathlib import Path

# name: (Hub repo, pinned revision, files to download (glob), card score, note)
# Revisions are the Hub commits read on 2026-11-27. Do not change one without re-checking
# the files: a new revision may move or rename splits.
BENCHMARKS: dict[str, dict] = {
    # --- STEM and Puzzle ---
    "mmmu": dict(repo="MMMU/MMMU", revision="876ce5cb130f7f7e290ce4d9984357737d4db5cf",
                 files=["*/validation-*.parquet", "README.md"], card="77.6",
                 note="validation split (900 questions, the usual reported split); test has no answers"),
    "mmmu_pro": dict(repo="MMMU/MMMU_Pro", revision="0d7426df4ccb3d8704a992fe6850abee7c262127",
                     files=["standard (10 options)/*.parquet", "vision/*.parquet", "README.md"], card="66.3",
                     note="standard (10 options) + vision settings (the reported MMMU-Pro score averages "
                          "them); the 4-option variant is left out"),
    "mathvision": dict(repo="MathLLMs/MathVision", revision="2837ddb3f13abaf6b3997c12d80753e5470bd46a",
                       files=["data/test-*.parquet", "data/testmini-*.parquet", "README.md"], card="74.6",
                       note="full test (3,040) + testmini; images are inside the parquet (images.zip skipped)"),
    "mathvista": dict(repo="AI4Math/MathVista", revision="2b6ad69445fbb5695c9b165475e8decdbeb97747",
                      files=["data/testmini-*.parquet", "README.md"], card="85.1",
                      note="testmini (1,000); images inside the parquet"),
    # --- General VQA ---
    "mmbench_en_dev": dict(repo="lmms-lab/MMBench", revision="56ba1af8954932c4804bd3f522e05ed96e63b654",
                           files=["en/dev-*.parquet", "README.md"], card="89.4",
                           note="English dev split (the card reports MMBench-EN-DEV v1.1)"),
    "mmstar": dict(repo="Lin-Chen/MMStar", revision="bc98d668301da7b14f648724866e57302778ab27",
                   files=["mmstar.parquet", "README.md"], card="78.3", note="1,500 questions"),
    "realworldqa": dict(repo="xai-org/RealworldQA", revision="17e7f75e092e47169732462ea3cdfebe911105dd",
                        files=["data/*.parquet", "README.md"], card="79.5", note=""),
    "simplevqa": dict(repo="m-a-p/SimpleVQA", revision="037cf89fb6f1212691756b66d1ecde6c2ce89e54",
                      files=["test.parquet", "SimpleVQA_category_of_final.json", "README.md"], card="43.4",
                      note="2,025 questions (Chinese + English); images are base64 inside the parquet. "
                           "Officially scored by an LLM judge"),
    "hallusionbench": dict(repo="lmms-lab/HallusionBench", revision="cd417161857aefb23d878d42cf1bb53aa9dd646f",
                           files=["data/*.parquet", "README.md"], card="65.0", note=""),
    # --- Text recognition and documents ---
    "ocrbench": dict(repo="echo840/OCRBench", revision="92a54bd1384387c178d5a07140a2d85e0a3d12e1",
                     files=["data/*.parquet", "README.md"], card="85.0", note="1,000 questions"),
    "cc_ocr": dict(repo="wulipc/CC-OCR", revision="c64517e92179991d509776064174776700cdd5a2",
                   files=["doc_parsing/**", "kie/**", "multi_lan_ocr/**", "multi_scene_ocr/**",
                          "index.json", "LICENSE", "README.md"], card="76.7",
                   note="all 4 tracks (the card score covers them); multi_lan_ocr (~850 MB) is the "
                        "multilingual track. --only cc_ocr_no_multilingual skips it"),
    "cc_ocr_no_multilingual": dict(repo="wulipc/CC-OCR", revision="c64517e92179991d509776064174776700cdd5a2",
                                   files=["doc_parsing/**", "kie/**", "multi_scene_ocr/**",
                                          "index.json", "LICENSE", "README.md"], card="(part)",
                                   note="CC-OCR without the multilingual track; NOT downloaded by default",
                                   default=False),
    "charxiv": dict(repo="princeton-nlp/CharXiv", revision="f441eb632fc62f6f777830a0f47619e6e86459b0",
                    files=["val.parquet", "README.md"], card="70.8",
                    note="validation (1,000 charts, the reported split; test answers are hidden); "
                         "images inside the parquet. Officially graded by an LLM judge"),
    "ai2d": dict(repo="lmms-lab/ai2d", revision="c83a9b9692933aff8349157c88a413df9d02c4e5",
                 files=["data/*.parquet", "README.md"], card="89.6", note="test (3,088)"),
    "mmlongbench_doc": dict(repo="yubo2333/MMLongBench-Doc", revision="2ff6aa9237fc777b6627dc57a486e9225ac5fb86",
                            files=["data/*.parquet", "documents/*", "README.md"], card="54.2",
                            note="questions + 135 PDF documents (many pages per question)"),
    # --- Spatial intelligence ---
    "countbench": dict(repo="nielsr/countbench", revision="e32ce2541299d12755894e1d487f6dd75bb0176c",
                       files=["data/*.parquet", "README.md"], card="96.3",
                       note="540 images (the split is named 'train' but it is the whole benchmark)"),
    "embspatial_bench": dict(repo="FlagEval/EmbSpatial-Bench", revision="3c0e6b34b632de666a51091727c0128d07a54a6a",
                             files=["data/*.parquet", "README.md"], card="81.3", note=""),
    "refspatial_bench": dict(repo="BAAI/RefSpatial-Bench", revision="5cb4c34a36c09962442fc5b76e2e462b75008329",
                             files=["data/*.parquet", "README.md"], card="54.6",
                             note="location / placement / unseen; images + masks inside the parquet"),
    "erqa": dict(repo="FlagEval/ERQA", revision="6bf393250b0981c3f6dd77eb58b6d6879038633f",
                 files=["data/*.parquet", "README.md"], card="54.0", note=""),
    # --- Visual agent ---
    "screenspot": dict(repo="rootsautomation/ScreenSpot", revision="0be08781e2e188582f6131625ae1598d443b4d5d",
                       files=["data/*.parquet", "README.md"], card="-",
                       note="the card reports ScreenSpot PRO, not this original ScreenSpot"),
    # --- Tool calling ---
    "vstar": dict(repo="craigwu/vstar_bench", revision="d9ae62c903da0c98336e85c5ee89cd863b04b4da",
                  files=["test_questions.jsonl", "direct_attributes/*", "relative_position/*",
                         "GPT4V-hard/*", "OCR/*", "README.md"], card="84.3 / 86.4",
                  note="the card's pair is with / without CI"),
    # --- Medical VQA ---
    "slake": dict(repo="BoKelvin/SLAKE", revision="a9083ce6c34ac3ffb17671a605962924d8a8f9e9",
                  files=["test.json", "validation.json", "imgs.zip", "README.md"], card="76.1",
                  note="test.json (English + Chinese questions) + images (imgs.zip, unzip before use)"),
    "medxpertqa_mm": dict(repo="TsinghuaC3I/MedXpertQA", revision="7e7c465a68eb2b866926bfa59c8c9d17a8daba65",
                          files=["MM/*.jsonl", "images.zip", "README.md"], card="42.9",
                          note="the multimodal (MM) subset only; images.zip must be unzipped before use"),
}

CATEGORY = {
    "STEM and Puzzle": ["mmmu", "mmmu_pro", "mathvision", "mathvista"],
    "General VQA": ["mmbench_en_dev", "mmstar", "realworldqa", "simplevqa", "hallusionbench"],
    "Text Recognition and Documents": ["ocrbench", "cc_ocr", "cc_ocr_no_multilingual", "charxiv", "ai2d",
                                       "mmlongbench_doc"],
    "Spatial Intelligence": ["countbench", "embspatial_bench", "refspatial_bench", "erqa"],
    "Visual Agent": ["screenspot"],
    "Tool Calling": ["vstar"],
    "Medical VQA": ["slake", "medxpertqa_mm"],
}

MANIFEST = "vision_manifest.json"
REGISTRY = "datasets_vision.yaml"
CHUNK = 1 << 20


# --------------------------------------------------------------------------- helpers

def target_dir(out: Path, repo: str) -> Path:
    return out / "data" / "hf" / repo


def matches(path: str, patterns: list[str]) -> bool:
    """Same rule as huggingface_hub's allow_patterns ('dir/**' = everything below dir)."""
    for p in patterns:
        if fnmatch(path, p) or (p.endswith("/**") and path.startswith(p[:-2])):
            return True
    return False


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def mb(n: int) -> str:
    return f"{n / 1e6:,.0f} MB" if n < 1e9 else f"{n / 1e9:.2f} GB"


def remote_files(name: str) -> tuple[list[dict], str | None]:
    """Files of a benchmark at its pinned revision: [{path, size, sha256 (LFS files only)}], license."""
    from huggingface_hub import HfApi

    spec = BENCHMARKS[name]
    info = HfApi().dataset_info(spec["repo"], revision=spec["revision"], files_metadata=True)
    files = []
    for s in info.siblings or []:
        if matches(s.rfilename, spec["files"]):
            lfs = getattr(s, "lfs", None)
            sha = (lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)) if lfs else None
            files.append({"path": s.rfilename, "size": s.size or 0, "sha256": sha})
    license_ = None
    if info.card_data is not None:
        license_ = info.card_data.get("license") if hasattr(info.card_data, "get") else None
    if isinstance(license_, list):
        license_ = ", ".join(license_)
    return sorted(files, key=lambda f: f["path"]), license_


def check_files(folder: Path, files: list[dict], hash_files: bool = True) -> list[str]:
    """Problems found (empty = OK): missing file, wrong size, or (hash_files) a SHA-256
    different from the expected one, for every file that has one."""
    problems = []
    for f in files:
        p = folder / f["path"]
        if not p.is_file():
            problems.append(f"missing: {f['path']}")
            continue
        if p.stat().st_size != f["size"]:
            problems.append(f"size {p.stat().st_size} != {f['size']}: {f['path']}")
            continue
        if hash_files and f.get("sha256") and sha256_of(p) != f["sha256"]:
            problems.append(f"SHA-256 mismatch: {f['path']}")
    return problems


def load_manifest(out: Path) -> dict:
    path = out / MANIFEST
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"benchmarks": {}}


def save_manifest(out: Path, manifest: dict) -> None:
    tmp = out / (MANIFEST + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(out / MANIFEST)


def formats_of(files: list[dict]) -> list[str]:
    exts = {Path(f["path"]).suffix.lower().lstrip(".") for f in files if f["path"] != "README.md"}
    return sorted(e for e in exts if e and e not in {"md", "gitattributes"})


def write_registry(out: Path, manifest: dict) -> None:
    """Registry entries in the format of configs/datasets.yaml (one per Hub repo)."""
    lines = ["# Vision-language benchmarks downloaded by scripts/download_vision_benchmarks.py.",
             "# Add these entries to configs/datasets.yaml (under the top-level datasets: mapping).", ""]
    seen = set()
    for entry in manifest["benchmarks"].values():
        repo = entry["repo"]
        if repo in seen:  # cc_ocr and cc_ocr_no_multilingual share a repo
            continue
        seen.add(repo)
        lines += [f"  {repo}:",
                  "    source: huggingface",
                  f"    path: data/hf/{repo}",
                  "    format:", *[f"    - {fmt}" for fmt in entry["formats"]],
                  f"    revision: {entry['revision']}",
                  f"    license: {entry['license'] or 'unknown (not stated on the dataset card)'}",
                  f"    url: https://huggingface.co/datasets/{repo}"]
    (out / REGISTRY).write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- commands

def selected(only: str | None, max_mb: float | None, sizes: dict[str, int] | None = None) -> list[str]:
    if only:
        names = [n.strip() for n in only.split(",") if n.strip()]
        unknown = [n for n in names if n not in BENCHMARKS]
        if unknown:
            sys.exit(f"unknown benchmark(s): {', '.join(unknown)}. See --list.")
    else:
        names = [n for n, s in BENCHMARKS.items() if s.get("default", True)]
    if max_mb is not None and sizes is not None:
        names = [n for n in names if sizes[n] <= max_mb * 1e6]
    return names


def cmd_list(args) -> None:
    total = 0
    sizes = {}
    for cat, names in CATEGORY.items():
        print(f"\n{cat}")
        for n in names:
            files, _ = remote_files(n)
            size = sum(f["size"] for f in files)
            sizes[n] = size
            default = BENCHMARKS[n].get("default", True)
            if default:
                total += size
            flag = "" if default else "  (not in the default set)"
            print(f"  {n:24s} {mb(size):>10s}  card {BENCHMARKS[n]['card']:>11s}  "
                  f"{BENCHMARKS[n]['repo']}{flag}")
            if BENCHMARKS[n]["note"]:
                print(f"  {'':24s} {BENCHMARKS[n]['note']}")
    print(f"\nDefault set: {sum(s.get('default', True) for s in BENCHMARKS.values())} benchmarks, {mb(total)}")
    if args.max_mb is not None:
        small = selected(None, args.max_mb, sizes)
        print(f"--max-mb {args.max_mb:g}: {len(small)} benchmarks, {mb(sum(sizes[n] for n in small))}")


def cmd_download(args) -> None:
    from huggingface_hub import snapshot_download

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(out)
    plan = {}
    for n in selected(args.only, None):
        plan[n] = remote_files(n)
    if args.max_mb is not None:
        plan = {n: v for n, v in plan.items() if sum(f["size"] for f in v[0]) <= args.max_mb * 1e6}
    total = sum(f["size"] for files, _ in plan.values() for f in files)
    print(f"{len(plan)} benchmarks, {mb(total)} -> {out}")

    failed = []
    for i, (name, (files, license_)) in enumerate(plan.items(), 1):
        spec = BENCHMARKS[name]
        folder = target_dir(out, spec["repo"])
        size = sum(f["size"] for f in files)
        done = manifest["benchmarks"].get(name)
        if done and done["revision"] == spec["revision"] and not check_files(folder, done["files"],
                                                                                hash_files=False):
            print(f"[{i}/{len(plan)}] {name}: already downloaded and verified")
            continue
        print(f"[{i}/{len(plan)}] {name}: {spec['repo']} @ {spec['revision'][:12]}, {len(files)} files, {mb(size)}")
        problems = ["not started"]
        for attempt in range(1, args.retries + 1):
            try:
                snapshot_download(repo_id=spec["repo"], repo_type="dataset", revision=spec["revision"],
                                  allow_patterns=spec["files"], local_dir=str(folder),
                                  max_workers=args.workers)
                problems = check_files(folder, files)
            except Exception as exc:  # network errors: retry; the next attempt resumes
                problems = [f"{type(exc).__name__}: {exc}"]
            if not problems:
                break
            print(f"    attempt {attempt} failed: {problems[0]}" + (f" (+{len(problems) - 1} more)"
                                                                     if len(problems) > 1 else ""))
            if attempt < args.retries:
                time.sleep(min(60, 10 * attempt))
        if problems:
            failed.append(name)
            continue
        # The download bookkeeping folder is not needed on the evaluation machine.
        shutil.rmtree(folder / ".cache", ignore_errors=True)
        # Small (non-LFS) files have no SHA-256 on the Hub: record the local one so that
        # --verify on the evaluation machine checks every file.
        files = [dict(f, sha256=f["sha256"] or sha256_of(folder / f["path"])) for f in files]
        manifest["benchmarks"][name] = {
            "repo": spec["repo"], "revision": spec["revision"], "license": license_,
            "formats": formats_of(files), "card_score": spec["card"], "note": spec["note"],
            "files": files, "bytes": size,
        }
        manifest["written"] = time.strftime("%Y-%m-%d %H:%M:%S")
        save_manifest(out, manifest)
        print("    verified")

    write_registry(out, manifest)
    print(f"\nmanifest: {out / MANIFEST}\nregistry entries: {out / REGISTRY}")
    if failed:
        sys.exit(f"FAILED: {', '.join(failed)}. Run the same command again to resume.")
    print("all done. Next: copy the folder to the evaluation machine and run --verify there.")


def cmd_verify(args) -> None:
    """Offline check of a copied folder against its manifest (standard library only)."""
    out = Path(args.out).resolve()
    manifest = load_manifest(out)
    if not manifest["benchmarks"]:
        sys.exit(f"no {MANIFEST} in {out}")
    bad = 0
    for name, entry in manifest["benchmarks"].items():
        problems = check_files(target_dir(out, entry["repo"]), entry["files"])
        print(f"{'OK  ' if not problems else 'FAIL'} {name:24s} {mb(entry['bytes']):>10s}  {entry['repo']}")
        for p in problems[:5]:
            print(f"       {p}")
        bad += bool(problems)
    if bad:
        sys.exit(f"{bad} benchmark(s) failed verification")
    print(f"all {len(manifest['benchmarks'])} benchmarks verified")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="vision_download", help="output folder (default: ./vision_download)")
    ap.add_argument("--list", action="store_true", help="show the benchmarks and sizes, download nothing")
    ap.add_argument("--verify", action="store_true", help="offline: check --out against its manifest")
    ap.add_argument("--only", help="comma-separated benchmark names (see --list)")
    ap.add_argument("--max-mb", type=float, help="skip benchmarks larger than this many MB")
    ap.add_argument("--retries", type=int, default=3, help="attempts per benchmark (default 3)")
    ap.add_argument("--workers", type=int, default=4, help="parallel file downloads (default 4)")
    args = ap.parse_args()
    if args.verify:
        cmd_verify(args)
    elif args.list:
        cmd_list(args)
    else:
        cmd_download(args)


if __name__ == "__main__":
    main()
