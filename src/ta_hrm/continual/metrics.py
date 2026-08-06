from __future__ import annotations


def continual_summary(
    matrix: list[dict], task_order: list[str], tolerance: int
) -> dict[str, float | int]:
    """Compute Task-IL accuracy, forgetting, BWT, and FWT from an F1 matrix."""

    key = f"f1@{tolerance}"
    final_stage = len(task_order)

    def score(stage: int, task: str) -> float:
        return next(
            float(row[key])
            for row in matrix
            if int(row["stage"]) == stage and row["eval_task"] == task
        )

    final_scores = [score(final_stage, task) for task in task_order]
    forgetting: list[float] = []
    backward_transfer: list[float] = []
    for learned_stage, task in enumerate(task_order[:-1], start=1):
        final = score(final_stage, task)
        best = max(score(stage, task) for stage in range(learned_stage, final_stage + 1))
        forgetting.append(max(0.0, best - final))
        backward_transfer.append(final - score(learned_stage, task))

    forward_transfer = [
        score(stage - 1, task) - score(0, task)
        for stage, task in enumerate(task_order[1:], start=2)
    ]
    return {
        "final_average_f1": sum(final_scores) / len(final_scores),
        "average_forgetting_f1": sum(forgetting) / max(len(forgetting), 1),
        "backward_transfer_f1": sum(backward_transfer) / max(len(backward_transfer), 1),
        "forward_transfer_f1": sum(forward_transfer) / max(len(forward_transfer), 1),
        "tolerance_frames": tolerance,
    }
