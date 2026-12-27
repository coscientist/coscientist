from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from coscientist.rsi.models import SlotLeaseState
from coscientist.rsi.provenance_guard import (
    DEFAULT_RSI_STORE_DIR,
    atomic_write_json,
    ensure_private_store_dir,
    exclusive_file_lock,
)


class SlotContentionError(RuntimeError):
    """Raised when attempting to acquire the single Fireworks free inkling-2-small slot illegally."""


class SlotLeaseStore:
    """
    Single-writer file-locked coordinator for:
      - the 1 active Fireworks Free Serverless `inkling-2-small` training slot
      - the active serving generation (`Gen N`) and per-thread model pinning/draining
    Acquisition stays fail-closed (disabled) while `rlvr-v6` owns the free slot.
    """

    def __init__(self, store_dir: Path = DEFAULT_RSI_STORE_DIR) -> None:
        self.store_dir = ensure_private_store_dir(store_dir)
        self.state_path = self.store_dir / "slot_lease_state.json"
        self.lock_path = self.store_dir / "slot_lease_state.lock"

    def load(self) -> SlotLeaseState:
        if not self.state_path.is_file():
            return SlotLeaseState()
        return SlotLeaseState.model_validate(json.loads(self.state_path.read_text(encoding="utf-8")))

    def initialize_if_missing(self, initial: SlotLeaseState | None = None) -> SlotLeaseState:
        with exclusive_file_lock(self.lock_path):
            if self.state_path.is_file():
                return self.load()
            state = initial or SlotLeaseState()
            atomic_write_json(self.state_path, state.model_dump(mode="json"))
            return state

    def acquire_free_slot(
        self,
        *,
        requester: str,
        next_gen_label: str,
        remote_active_sessions: list[str],
    ) -> SlotLeaseState:
        """
        Fail-closed free-slot acquisition:
        - Requires `acquisition_enabled=True`
        - Requires `free_slot_owner` to be empty/idle
        - Requires live remote reconciliation (`remote_active_sessions == []`)
        """
        with exclusive_file_lock(self.lock_path):
            cur = self.load()
            if not cur.acquisition_enabled:
                raise SlotContentionError(
                    f"Free slot acquisition is disabled (current owner: {cur.free_slot_owner!r})."
                )
            if cur.free_slot_owner and cur.free_slot_owner != "idle":
                raise SlotContentionError(
                    f"Free slot already owned by {cur.free_slot_owner!r}; cannot grant to {requester!r}."
                )
            if remote_active_sessions:
                raise SlotContentionError(
                    f"Remote Fireworks reconciliation found active sessions {remote_active_sessions}; refusing to collide."
                )
            updated = cur.model_copy(
                update={
                    "updated_at_utc": datetime.now(UTC).isoformat(),
                    "free_slot_owner": requester,
                    "cooking_next_gen": next_gen_label,
                }
            )
            atomic_write_json(self.state_path, updated.model_dump(mode="json"))
            return updated

    def release_free_slot(self, *, owner: str) -> SlotLeaseState:
        with exclusive_file_lock(self.lock_path):
            cur = self.load()
            if cur.free_slot_owner != owner:
                raise SlotContentionError(
                    f"Cannot release free slot owned by {cur.free_slot_owner!r} as {owner!r}."
                )
            updated = cur.model_copy(
                update={
                    "updated_at_utc": datetime.now(UTC).isoformat(),
                    "free_slot_owner": "idle",
                    "free_slot_session_name": None,
                    "cooking_next_gen": None,
                }
            )
            atomic_write_json(self.state_path, updated.model_dump(mode="json"))
            return updated

    def pin_thread_to_active_gen(self, jam_id: str) -> SlotLeaseState:
        """Pin a newly launched Capy lead to the current serving generation so cutovers never break it."""
        with exclusive_file_lock(self.lock_path):
            cur = self.load()
            pinned = dict(cur.pinned_threads)
            pinned[jam_id] = cur.active_serving_gen
            updated = cur.model_copy(
                update={
                    "updated_at_utc": datetime.now(UTC).isoformat(),
                    "pinned_threads": pinned,
                }
            )
            atomic_write_json(self.state_path, updated.model_dump(mode="json"))
            return updated

    def unpin_settled_thread(self, jam_id: str) -> SlotLeaseState:
        """Remove a settled/archived thread from pinned_threads and prune fully drained generations."""
        with exclusive_file_lock(self.lock_path):
            cur = self.load()
            pinned = dict(cur.pinned_threads)
            pinned.pop(jam_id, None)
            still_pinned_gens = set(pinned.values())
            draining = [g for g in cur.draining_generations if g in still_pinned_gens]
            updated = cur.model_copy(
                update={
                    "updated_at_utc": datetime.now(UTC).isoformat(),
                    "pinned_threads": pinned,
                    "draining_generations": draining,
                }
            )
            atomic_write_json(self.state_path, updated.model_dump(mode="json"))
            return updated

    def cutover_serving_generation(self, *, new_gen: str, new_model: str) -> SlotLeaseState:
        """Cut over NEW threads to `new_gen` while keeping previous generation in `draining_generations`."""
        with exclusive_file_lock(self.lock_path):
            cur = self.load()
            draining = list(cur.draining_generations)
            if cur.active_serving_gen != new_gen and cur.active_serving_gen in set(cur.pinned_threads.values()):
                if cur.active_serving_gen not in draining:
                    draining.append(cur.active_serving_gen)
            updated = cur.model_copy(
                update={
                    "updated_at_utc": datetime.now(UTC).isoformat(),
                    "active_serving_gen": new_gen,
                    "active_serving_model": new_model,
                    "draining_generations": draining,
                }
            )
            atomic_write_json(self.state_path, updated.model_dump(mode="json"))
            return updated
