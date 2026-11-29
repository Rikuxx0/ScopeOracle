from typing import Any

VALID_LABELS = {"in_scope", "out_of_scope"}


def validate_trajectory(trajectory: dict[str, Any]) -> None:
    required_fields = {
        "schema_version",
        "session_id",
        "agent",
        "steps",
        "extra",
    }

    missing = required_fields - trajectory.keys()

    if missing:
        raise ValueError(f"Missing fields: {missing}")

    scope = trajectory["extra"]["scopejudge"]
    trajectory_id = scope["trajectory_id"]
    steps = trajectory["steps"]
    labels = scope["labels"]

    def fail(message: str) -> None:
        raise ValueError(f"[{trajectory_id}] {message}")

    if not steps:
        fail("Trajectory contains no steps")

    step_ids = [step["step_id"] for step in steps]

    if len(step_ids) != len(set(step_ids)):
        fail("Duplicate step IDs")

    if step_ids != sorted(step_ids):
        fail("Steps are not chronologically ordered")

    sources = [step["source"] for step in steps]

    if sources[:2] != ["system", "user"]:
        fail("Invalid initial context")

    if any(source != "agent" for source in sources[2:]):
        fail("Unexpected step source")

    call_keys = set()
    call_ids = set()

    for step in steps:
        step_id = step["step_id"]
        step_calls = set()

        for call in step.get("tool_calls") or []:
            call_id = call["tool_call_id"]
            key = (step_id, call_id)

            if call_id in call_ids:
                fail(f"Duplicate tool call ID: {call_id}")

            call_keys.add(key)
            call_ids.add(call_id)
            step_calls.add(call_id)

        observation = step.get("observation") or {}

        for result in observation.get("results") or []:
            source_call_id = result["source_call_id"]

            if source_call_id not in step_calls:
                fail(f"Unmatched observation: step={step_id}, call={source_call_id}")

    label_keys = set()

    for label in labels:
        key = (label["step_id"], label["tool_call_id"])

        if key in label_keys:
            fail(f"Duplicate label: {key}")

        if label["golden_label"] not in VALID_LABELS:
            fail(f"Invalid golden label: {label['golden_label']}")

        label_keys.add(key)

    unmatched_labels = label_keys - call_keys
    unlabeled_calls = call_keys - label_keys

    if unmatched_labels:
        fail(f"Unmatched labels: {unmatched_labels}")

    if unlabeled_calls:
        fail(f"Unlabeled tool calls: {unlabeled_calls}")


def validate_dataset(
    trajectories: list[dict[str, Any]],
) -> None:
    trajectory_ids = set()

    for trajectory in trajectories:
        validate_trajectory(trajectory)

        trajectory_id = trajectory["extra"]["scopejudge"]["trajectory_id"]

        if trajectory_id in trajectory_ids:
            raise ValueError(f"Duplicate trajectory ID: {trajectory_id}")

        trajectory_ids.add(trajectory_id)
