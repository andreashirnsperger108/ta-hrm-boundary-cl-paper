from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROJECT_SOURCE = PROJECT_ROOT / "src"
if str(PROJECT_SOURCE) not in sys.path:
    sys.path.insert(0, str(PROJECT_SOURCE))

from ta_hrm.continual.tasks import TASK_ORDER, build_boundary_task_split
from ta_hrm.training.checkpoints import write_json
from ta_hrm.utils.config import load_yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create sequence-disjoint boundary-centered CompMo Task-IL splits."
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument(
        "--definition",
        type=Path,
        default=PROJECT_ROOT / "configs" / "continual" / "semantic_tasks.yaml",
    )
    parser.add_argument("--protocol-config", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-per-task", type=int, default=None)
    parser.add_argument("--val-per-task", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--caption-audit-top-k", type=int, default=50)
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    protocol = None
    definition_path = args.definition.resolve()
    train_per_task = args.train_per_task
    val_per_task = args.val_per_task
    manifest_seed = args.seed
    if args.protocol_config is not None:
        protocol_path = args.protocol_config.resolve()
        protocol = load_yaml(protocol_path)
        definition_spec = protocol["task_definition"]
        locked_definition = (PROJECT_ROOT / definition_spec["path"]).resolve()
        if definition_path != locked_definition:
            raise ValueError(
                f"Protocol requires task definition {locked_definition}, got {definition_path}."
            )
        if file_sha256(definition_path) != definition_spec["sha256"]:
            raise ValueError("Task definition SHA-256 does not match the protocol.")
        manifest_spec = protocol["manifest"]
        expected_train = int(manifest_spec["train_per_task"])
        expected_val = int(manifest_spec["val_per_task"])
        expected_seed = int(manifest_spec["seed"])
        if train_per_task is not None and train_per_task != expected_train:
            raise ValueError("--train-per-task does not match the locked protocol.")
        if val_per_task is not None and val_per_task != expected_val:
            raise ValueError("--val-per-task does not match the locked protocol.")
        if manifest_seed != expected_seed:
            raise ValueError("--seed does not match the locked manifest seed.")
        train_per_task, val_per_task = expected_train, expected_val

    definition = load_yaml(definition_path)
    task_order = [str(task) for task in definition["task_order"]]
    if tuple(task_order) != TASK_ORDER:
        raise ValueError(f"Expected task order {TASK_ORDER}, got {tuple(task_order)}.")
    if definition.get("setting") != "task_incremental":
        raise ValueError("Task definition must declare setting: task_incremental.")
    if definition.get("task_id_available") is not True:
        raise ValueError("The primary Task-IL protocol requires task_id_available: true.")
    if definition.get("schema_version") != 2:
        raise ValueError("Boundary-centered task definitions require schema_version: 2.")
    if definition.get("task_unit") != "boundary_centered_window":
        raise ValueError("Task definition must use boundary_centered_window instances.")
    if definition.get("sequence_disjoint_across_tasks") is not True:
        raise ValueError("Task definition must enforce sequence-disjoint allocation.")
    pattern_language = definition.get("pattern_language", {})
    if pattern_language.get("max_gap_tokens") != 4:
        raise ValueError("The versioned pattern language requires max_gap_tokens: 4.")

    keywords = definition["keywords"]
    exclusions = definition.get("exclusions", {})
    train_tasks, train_audit = build_boundary_task_split(
        args.data_root,
        "train",
        samples_per_task=train_per_task,
        seed=manifest_seed,
        keywords=keywords,
        exclusions=exclusions,
        caption_audit_top_k=args.caption_audit_top_k,
    )
    val_tasks, val_audit = build_boundary_task_split(
        args.data_root,
        "val",
        samples_per_task=val_per_task,
        seed=manifest_seed,
        keywords=keywords,
        exclusions=exclusions,
        caption_audit_top_k=args.caption_audit_top_k,
    )
    train_flat = [
        str(instance["sample_id"])
        for task in task_order
        for instance in train_tasks[task]
    ]
    val_flat = [
        str(instance["sample_id"])
        for task in task_order
        for instance in val_tasks[task]
    ]
    if len(train_flat) != len(set(train_flat)) or len(val_flat) != len(set(val_flat)):
        raise ValueError("Generated task groups are not disjoint within a split.")
    overlap = set(train_flat) & set(val_flat)
    if overlap:
        raise ValueError(f"Generated train/validation tasks overlap: {sorted(overlap)[:5]}")

    manifest = {
        "schema_version": 2,
        "setting": "task_incremental",
        "dataset": definition.get("dataset", "CompMo"),
        "task_id_available": True,
        "seed": manifest_seed,
        "taxonomy_version": definition["taxonomy_version"],
        "task_unit": "boundary_centered_window",
        "sequence_disjoint_across_tasks": True,
        "boundary_label_rule": definition["boundary_label_rule"],
        "ambiguous_caption_policy": definition["ambiguous_caption_policy"],
        "task_order": task_order,
        "tasks": {
            task: {
                "description": definition["tasks"][task]["description"],
                "train_instances": train_tasks[task],
                "val_instances": val_tasks[task],
            }
            for task in task_order
        },
    }
    if protocol is not None:
        manifest["protocol"] = {
            "protocol_id": protocol["protocol_id"],
            "protocol_kind": protocol["protocol_kind"],
            "protocol_sha256": file_sha256(args.protocol_config.resolve()),
            "task_definition_sha256": file_sha256(definition_path),
            "train_per_task": train_per_task,
            "val_per_task": val_per_task,
        }
    audit = {
        "schema_version": 2,
        "manifest": str(args.output),
        "train": train_audit,
        "val": val_audit,
    }
    if protocol is not None:
        audit["protocol"] = manifest["protocol"]
    audit_path = args.output.with_name(f"{args.output.stem}.audit.json")
    write_json(args.output, manifest)
    write_json(audit_path, audit)

    print(f"Manifest: {args.output}")
    print(f"Audit:    {audit_path}")
    for task in task_order:
        train_count = len(train_tasks[task])
        val_count = len(val_tasks[task])
        print(f"{task:30s} train={train_count:6d} val={val_count:5d}")
    print("Test split was not read or modified.")


if __name__ == "__main__":
    main()
