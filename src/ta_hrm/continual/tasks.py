from __future__ import annotations

import hashlib
import random
import re
from collections import Counter
from pathlib import Path
from typing import Mapping, Sequence

from ta_hrm.data.compmo import Segment, parse_timelines, read_split_ids


TASK_ORDER = (
    "locomotion_navigation",
    "posture_balance",
    "object_interaction",
    "sports_gesture_exercise",
)

TASK_DESCRIPTIONS = {
    "locomotion_navigation": (
        "Boundary before an unambiguous locomotion or navigation action."
    ),
    "posture_balance": (
        "Boundary before an unambiguous posture, level, or balance action."
    ),
    "object_interaction": (
        "Boundary before an unambiguous object or daily-activity interaction."
    ),
    "sports_gesture_exercise": (
        "Boundary before an unambiguous sport, gesture, or exercise action."
    ),
}

MAX_PATTERN_GAP_TOKENS = 4

# Prefix patterns end in '*'. Multi-task matches are excluded instead of resolved by
# an arbitrary priority rule. The versioned YAML definition overrides these defaults.
DEFAULT_KEYWORDS = {
    "locomotion_navigation": (
        "walk*",
        "run*",
        "jog*",
        "sprint*",
        "stroll*",
        "march*",
        "crawl*",
        "step*",
        "sidestep*",
        "side step*",
        "shuffle*",
        "sneak*",
        "climb*",
        "ascend*",
        "descend*",
        "stumble*",
        "catwalk*",
        "mov* ... forward",
        "mov* ... backward",
        "mov* ... left",
        "mov* ... right",
    ),
    "posture_balance": (
        "sit*",
        "stand*",
        "kneel*",
        "crouch*",
        "squat*",
        "bend*",
        "bow",
        "bows",
        "bowed",
        "bowing",
        "lean*",
        "balance*",
        "fall*",
        "lay*",
        "lie*",
        "lying",
        "seated",
        "get* ... up",
        "get* ... down",
        "all four*",
        "rise*",
    ),
    "object_interaction": (
        "pick* ... up",
        "grab*",
        "carry*",
        "put* ... object*",
        "put* ... something",
        "put* ... item*",
        "place* ... object*",
        "place* ... something",
        "place* ... item*",
        "open*",
        "close*",
        "wipe*",
        "clean*",
        "vacuum*",
        "pour*",
        "drink*",
        "eat*",
        "stir*",
        "shovel*",
        "play* ... guitar",
        "play* ... violin",
        "take* ... off",
    ),
    "sports_gesture_exercise": (
        "jump*",
        "hop*",
        "kick*",
        "punch*",
        "box*",
        "wave*",
        "clap*",
        "danc*",
        "throw*",
        "catch*",
        "swing*",
        "swim*",
        "golf*",
        "tennis",
        "basketball",
        "karate",
        "yoga",
        "push up*",
        "pushup*",
        "cartwheel*",
        "cart wheel*",
        "jumping jack*",
        "sit up*",
        "handstand*",
        "forward roll*",
        "spin*",
        "twirl*",
        "jig*",
        "pitch*",
        "leap*",
        "fight*",
        "skip* ... rope",
        "exercise*",
        "stretch*",
        "rais* ... arm*",
        "rais* ... hand*",
        "shrug*",
    ),
}

DEFAULT_EXCLUSIONS = {
    "locomotion_navigation": (),
    "posture_balance": ("sit up*",),
    "object_interaction": (),
    "sports_gesture_exercise": (),
}

AUDIT_STOPWORDS = {
    "a",
    "an",
    "and",
    "at",
    "by",
    "from",
    "he",
    "her",
    "his",
    "in",
    "is",
    "it",
    "of",
    "on",
    "person",
    "she",
    "the",
    "their",
    "then",
    "they",
    "to",
    "with",
}


def normalize_caption(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def _pattern_matches(text: str, pattern: str) -> bool:
    raw_tokens = re.findall(r"\.\.\.|[a-z0-9]+\*?", pattern.lower())
    text_tokens = text.split()
    if not raw_tokens:
        return False

    def matches_from(pattern_index: int, text_index: int) -> bool:
        if pattern_index == len(raw_tokens):
            return True
        raw = raw_tokens[pattern_index]
        if raw == "...":
            max_skip = min(MAX_PATTERN_GAP_TOKENS, len(text_tokens) - text_index)
            return any(
                matches_from(pattern_index + 1, text_index + skip)
                for skip in range(max_skip + 1)
            )
        if text_index >= len(text_tokens):
            return False
        prefix = raw.endswith("*")
        token = raw[:-1] if prefix else raw
        candidate = text_tokens[text_index]
        if candidate.startswith(token) if prefix else candidate == token:
            return matches_from(pattern_index + 1, text_index + 1)
        return False

    for start in range(len(text_tokens)):
        if matches_from(0, start):
            return True
    return False


def matched_caption_tasks(
    caption: str,
    keywords: Mapping[str, Sequence[str]] = DEFAULT_KEYWORDS,
    exclusions: Mapping[str, Sequence[str]] = DEFAULT_EXCLUSIONS,
) -> tuple[str, ...]:
    """Return every semantic task matched by a caption's versioned patterns."""

    text = normalize_caption(caption)
    return tuple(
        task
        for task in TASK_ORDER
        if any(_pattern_matches(text, pattern) for pattern in keywords[task])
        and not any(
            _pattern_matches(text, pattern) for pattern in exclusions.get(task, ())
        )
    )


def caption_task(
    caption: str,
    keywords: Mapping[str, Sequence[str]] = DEFAULT_KEYWORDS,
    exclusions: Mapping[str, Sequence[str]] = DEFAULT_EXCLUSIONS,
) -> str | None:
    """Return a task only for an unambiguous single-family caption."""

    matches = matched_caption_tasks(caption, keywords, exclusions)
    return matches[0] if len(matches) == 1 else None


def boundary_task(
    segments: Sequence[Segment],
    boundary_ordinal: int,
    keywords: Mapping[str, Sequence[str]] = DEFAULT_KEYWORDS,
    exclusions: Mapping[str, Sequence[str]] = DEFAULT_EXCLUSIONS,
) -> str | None:
    """Classify a boundary by the action that starts immediately after it."""

    if not 0 <= boundary_ordinal < len(segments) - 1:
        raise IndexError("boundary_ordinal is outside the segment transition range.")
    return caption_task(
        segments[boundary_ordinal + 1].caption, keywords, exclusions
    )


def _stable_rank(seed: int, split: str, *parts: object) -> int:
    payload = ":".join([str(seed), split, *(str(part) for part in parts)])
    return int.from_bytes(hashlib.sha256(payload.encode("utf-8")).digest()[:8], "big")


def _top(counter: Counter, limit: int) -> list[dict[str, int | str]]:
    return [
        {"value": str(value), "count": count}
        for value, count in counter.most_common(limit)
    ]


def _allocate_sequences(
    candidates: Mapping[str, Mapping[str, Sequence[int]]],
    *,
    split: str,
    seed: int,
) -> dict[str, list[dict[str, int | str]]]:
    """Greedily balance tasks while keeping every source sequence in one task."""

    allocated: dict[str, list[dict[str, int | str]]] = {
        task: [] for task in TASK_ORDER
    }
    ordered_ids = sorted(
        candidates,
        key=lambda sample_id: (
            len(candidates[sample_id]),
            _stable_rank(seed, split, sample_id),
        ),
    )
    for sample_id in ordered_ids:
        eligible = list(candidates[sample_id])
        task = min(
            eligible,
            key=lambda name: (
                len(allocated[name]),
                _stable_rank(seed, split, sample_id, name),
            ),
        )
        ordinals = list(candidates[sample_id][task])
        ordinal = min(
            ordinals,
            key=lambda value: _stable_rank(seed, split, sample_id, task, value),
        )
        allocated[task].append(
            {"sample_id": sample_id, "boundary_ordinal": int(ordinal)}
        )
    return allocated


def _limit_instances(
    instances: Sequence[dict[str, int | str]],
    *,
    limit: int | None,
    split: str,
    task: str,
    seed: int,
) -> list[dict[str, int | str]]:
    selected = sorted(
        instances,
        key=lambda item: _stable_rank(
            seed, split, task, item["sample_id"], item["boundary_ordinal"]
        ),
    )
    if limit is not None:
        if limit < 1:
            raise ValueError("Per-task sample limits must be positive.")
        selected = selected[:limit]
    return [dict(item) for item in selected]


def build_boundary_task_split(
    root: str | Path,
    split: str,
    *,
    samples_per_task: int | None = None,
    seed: int = 42,
    keywords: Mapping[str, Sequence[str]] = DEFAULT_KEYWORDS,
    exclusions: Mapping[str, Sequence[str]] = DEFAULT_EXCLUSIONS,
    caption_audit_top_k: int = 50,
) -> tuple[dict[str, list[dict[str, int | str]]], dict]:
    """Create sequence-disjoint, boundary-centered semantic task instances."""

    root = Path(root)
    ids = read_split_ids(root, split)  # type: ignore[arg-type]
    timelines = parse_timelines(root / "overall_timelines.txt")
    candidates: dict[str, dict[str, list[int]]] = {}
    candidate_boundaries = Counter()
    eligible_sequences = Counter()
    task_captions = {task: Counter() for task in TASK_ORDER}
    unmatched_captions: Counter = Counter()
    ambiguous_captions: Counter = Counter()
    ambiguous_combinations: Counter = Counter()
    unmatched_tokens: Counter = Counter()
    total_boundaries = 0

    for sample_id in ids:
        timeline_index = int(sample_id)
        if not 0 <= timeline_index < len(timelines):
            raise IndexError(f"Timeline index {timeline_index} is out of range.")
        segments = timelines[timeline_index]
        per_task: dict[str, list[int]] = {task: [] for task in TASK_ORDER}
        for ordinal, destination in enumerate(segments[1:]):
            total_boundaries += 1
            caption = normalize_caption(destination.caption)
            matches = matched_caption_tasks(caption, keywords, exclusions)
            if len(matches) == 1:
                task = matches[0]
                per_task[task].append(ordinal)
                candidate_boundaries[task] += 1
                task_captions[task][caption] += 1
            elif not matches:
                unmatched_captions[caption] += 1
                unmatched_tokens.update(
                    token
                    for token in caption.split()
                    if token not in AUDIT_STOPWORDS and len(token) > 1
                )
            else:
                ambiguous_captions[caption] += 1
                ambiguous_combinations[" + ".join(matches)] += 1
        eligible = {task: values for task, values in per_task.items() if values}
        if eligible:
            candidates[sample_id] = eligible
            for task in eligible:
                eligible_sequences[task] += 1

    allocated_all = _allocate_sequences(candidates, split=split, seed=seed)
    selected = {
        task: _limit_instances(
            instances,
            limit=samples_per_task,
            split=split,
            task=task,
            seed=seed,
        )
        for task, instances in allocated_all.items()
    }
    empty = [task for task, values in selected.items() if not values]
    if empty:
        raise ValueError(
            f"Boundary task construction produced empty tasks for split {split!r}: {empty}"
        )

    allocated_ids = [
        str(instance["sample_id"])
        for instances in allocated_all.values()
        for instance in instances
    ]
    if len(allocated_ids) != len(set(allocated_ids)):
        raise RuntimeError("A source sequence was allocated to more than one task.")

    audit = {
        "split": split,
        "source_sequences": len(ids),
        "total_boundaries": total_boundaries,
        "classified_candidate_boundaries": sum(candidate_boundaries.values()),
        "unmatched_boundaries": sum(unmatched_captions.values()),
        "ambiguous_boundaries": sum(ambiguous_captions.values()),
        "eligible_sequences": len(candidates),
        "excluded_sequences": len(ids) - len(candidates),
        "samples_per_task": samples_per_task,
        "candidate_boundaries_by_task": {
            task: candidate_boundaries[task] for task in TASK_ORDER
        },
        "eligible_sequences_by_task": {
            task: eligible_sequences[task] for task in TASK_ORDER
        },
        "allocated_all": {
            task: len(allocated_all[task]) for task in TASK_ORDER
        },
        "selected": {task: len(selected[task]) for task in TASK_ORDER},
        "caption_audit": {
            "top_captions_by_task": {
                task: _top(task_captions[task], caption_audit_top_k)
                for task in TASK_ORDER
            },
            "top_unmatched_captions": _top(
                unmatched_captions, caption_audit_top_k
            ),
            "top_unmatched_tokens": _top(unmatched_tokens, caption_audit_top_k),
            "top_ambiguous_captions": _top(
                ambiguous_captions, caption_audit_top_k
            ),
            "ambiguous_task_combinations": _top(
                ambiguous_combinations, caption_audit_top_k
            ),
        },
    }
    return selected, audit
