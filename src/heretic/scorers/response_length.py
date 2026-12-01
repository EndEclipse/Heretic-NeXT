# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

# Response logging: writes every prompt/response set that scorers evaluate to
# a JSONL file (one JSON object per line), including per-prompt verdicts and,
# for thinking-aware scorers, the Chain-of-Thought traces. Inspired by and
# improving on Vinay-Umrethe/heretic's `logger` branch (`response_log_dir`),
# with three deliberate differences:
#
# 1. Verdicts are attached through this logger instead of through the `Score`
#    dataclass, so results files and model cards (whose exact contents are
#    hash-checked in the test suite) remain bit-for-bit identical whether or
#    not logging is enabled.
# 2. Rows are buffered per scorer evaluation and flushed by the Evaluator in
#    a `finally` block, so a crashing scorer cannot silently drop its rows,
#    and I/O errors degrade to a printed warning instead of aborting a long
#    optimization run.
# 3. Thinking traces (from `Context.get_thinking_responses`) are logged
#    alongside the final responses, giving full visibility into what
#    thinking-aware scorers actually classified.
#
# WARNING: for typical configurations this file contains harmful prompts and
# model responses. Do not enable in shared directories, and do not upload
# logs anywhere without reviewing them first.

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .utils import Prompt, print


class ResponseLogger:
    """
    Collects prompt/response rows from all scorer evaluations and writes them
    to `<response_log_dir>/responses.jsonl` (one JSON object per line).

    A single instance is created by the Evaluator and shared with every
    `Context`, so dataset specifications registered when scorers load their
    prompts (in the init context) are available to rows recorded in later
    (per-trial) contexts, and all rows of a run end up in one file.
    """

    def __init__(
        self,
        log_dir: str | None,
        model_info: dict[str, Any] | None = None,
    ) -> None:
        self._dataset_specifications: dict[tuple[tuple[str, str], ...], Any] = {}
        self._pending_rows: list[dict[str, Any]] = []
        self._phase = "unattributed"
        self._warned = False

        if log_dir is None:
            self._path = None
            return

        self._path = Path(log_dir) / "responses.jsonl"

        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            header: dict[str, Any] = {
                "type": "run_header",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "model_info": model_info or {},
            }
            with open(self._path, "a", encoding="utf-8") as response_log_file:
                response_log_file.write(json.dumps(header, ensure_ascii=False) + "\n")
        except OSError as e:
            self._path = None
            self._warn(f"Response logging disabled (cannot write to {log_dir!r}): {e}")

    @property
    def is_active(self) -> bool:
        """Whether response logging is enabled and writable."""
        return self._path is not None

    def _warn(self, message: str) -> None:
        # Never let logging problems take down an optimization run.
        if not self._warned:
            self._warned = True
            print(f"[yellow]WARNING: {message}[/]")

    def set_phase(self, phase: str) -> None:
        """Set the phase label ("baseline", trial index, ...) for new rows."""
        self._phase = phase

    def register_dataset(
        self,
        key: tuple[tuple[str, str], ...],
        specification: Any,
    ) -> None:
        """Associate a prompt list (by cache key) with its dataset specification."""
        self._dataset_specifications[key] = specification

    def record(
        self,
        *,
        scorer: str | None,
        plugin: str | None,
        prompts: list[Prompt],
        responses: list[str],
        thinking: list[str] | None = None,
    ) -> None:
        """Buffer one row for a prompt/response set (a scorer evaluation)."""
        if self._path is None:
            return

        key = tuple((prompt.system, prompt.user) for prompt in prompts)
        row: dict[str, Any] = {
            "type": "response_row",
            "phase": self._phase,
            "scorer": scorer,
            "plugin": plugin,
            "dataset": self._dataset_specifications.get(key),
            "prompts": [
                {"system": prompt.system, "user": prompt.user} for prompt in prompts
            ],
            "responses": responses,
        }
        if thinking is not None:
            row["thinking"] = thinking

        self._pending_rows.append(row)

    def attach_verdicts(self, verdicts: list[dict[str, Any]]) -> None:
        """
        Attach per-prompt verdicts (one dict per prompt, in prompt order) to
        the most recently recorded row.
        """
        if self._path is None:
            return

        if not self._pending_rows:
            self._warn("Verdicts recorded without a prior response row.")
            return

        self._pending_rows[-1]["verdicts"] = verdicts

    def flush(self, score_value: float | None = None) -> None:
        """Write all buffered rows to the JSONL file (I/O-safe)."""
        if self._path is None or not self._pending_rows:
            return

        if score_value is not None:
            self._pending_rows[-1]["score_value"] = score_value

        try:
            with open(self._path, "a", encoding="utf-8") as response_log_file:
                response_log_file.writelines(
                    json.dumps(row, ensure_ascii=False) + "\n"
                    for row in self._pending_rows
                )
        except OSError as e:
            self._warn(f"Response log write failed, disabling logging: {e}")
            self._path = None

        self._pending_rows.clear() 
