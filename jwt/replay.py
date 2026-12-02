"""Stateful one-time-token replay protection for the decode entry points.

A gateway may accept the same kind of short-lived JWT through several entry
points -- tokens verified against a fixed RSA public key, and tokens verified
through :class:`~jwt.TrustedIssuerRegistry` -- and may run several worker
processes (and threads inside each).  A JWT that has already been accepted by
*any* entry point must never be accepted a second time, even after every
process restarts or the system clock is moved backwards.

:class:`ReplayGuard` keeps a small, shared JSON state file on the local disk.
Each consumed token is recorded under its ``(iss, jti)`` pair (the issuer is
part of the key, so equal ``jti`` values from different issuers never collide)
and the record is kept until the token's ``exp``.  The file also stores a
monotonic time lower bound: every time check uses
``max(clock(), last_successful_consumption_time)``, so a clock rollback can
never make an already-seen window look fresh again.

All check-and-write sequences are serialized with a process-local lock plus an
``flock`` on a sidecar lock file, and the consumption record, the reclamation
of expired records and the advanced time bound are committed together with an
atomic temp-file-plus-``os.replace`` transaction.  Claims are only returned to
the caller after that commit succeeds.
"""

from __future__ import annotations

import contextlib
import json
import os
import tempfile
import threading
import time
from datetime import timedelta
from typing import TYPE_CHECKING, Any, Callable

from .exceptions import (
    ExpiredSignatureError,
    InvalidAlgorithmError,
    InvalidTokenError,
    ReplayStoreError,
    ReplayedTokenError,
)

if TYPE_CHECKING:
    from collections.abc import Container

    from typing_extensions import TypeGuard

    from .types import FullOptions, Options

try:  # POSIX platforms provide advisory file locks.
    import fcntl
except ImportError:  # pragma: no cover - exercised only on non-POSIX hosts
    fcntl = None  # type: ignore[assignment]

__all__ = ["ReplayGuard", "validate_replay_claims", "validate_replay_policy"]

_STATE_VERSION = 1
_STATE_FORMAT = "pyjwt-replay-guard"


def _default_clock() -> int:
    """The default clock: current Unix time truncated to whole seconds."""
    return int(time.time())


def _is_strict_int(value: Any) -> TypeGuard[int]:
    """Return True only for real ``int`` values (booleans are excluded)."""
    return isinstance(value, int) and not isinstance(value, bool)


class ReplayGuard:
    """Persistent, cross-process replay guard backed by a local state file.

    :param path: path to the local JSON state file.  Parent directories must
        exist and be writable by the current user.
    :param max_entries: maximum number of *currently valid* records the file
        may hold.  Must be a positive integer (``bool`` values are rejected).
        The cap is persisted in the state file: opening the same file again
        with a different ``max_entries`` raises :class:`ValueError`.
    :param clock: optional zero-argument callable returning the current time
        as a non-negative integer number of Unix seconds.  Defaults to
        ``int(time.time())``.  The returned value is validated on every use and
        booleans are not accepted as integers.

    :raises ValueError: for invalid constructor arguments or a conflicting
        persisted cap.
    :raises ReplayStoreError: if the state file/lock file cannot be opened,
        read or committed.
    """

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        max_entries: int,
        clock: Callable[[], int] | None = None,
    ) -> None:
        if not _is_strict_int(max_entries) or max_entries <= 0:
            raise ValueError("max_entries must be a positive integer")

        if clock is not None and not callable(clock):
            raise ValueError("clock must be a zero-argument callable")

        try:
            path_value = os.fspath(path)
        except TypeError:
            raise ValueError(
                "path must be a filesystem path (str or os.PathLike)"
            ) from None
        if isinstance(path_value, bytes):
            path_value = os.fsdecode(path_value)
        if not isinstance(path_value, str) or not path_value:
            raise ValueError("path must be a non-empty filesystem path")

        self._path: str = path_value
        # A stable lock-file inode is required for flock; the state file itself
        # is replaced atomically on every commit, so locking it directly would
        # not serialize writers that have just renamed a new file into place.
        self._lock_path = f"{self._path}.lock"
        self._max_entries = max_entries
        self._clock: Callable[[], int] = clock if clock is not None else _default_clock
        # Serializes threads sharing this guard instance.  Cross-process and
        # cross-instance serialization is provided by the flock below.
        self._thread_lock = threading.Lock()
        # Parameter/cap errors (ValueError) propagate immediately.  A failure
        # to open or initialize the store is a ReplayStoreError that is
        # reported by the first decode transaction instead, so constructing a
        # guard never has side effects beyond parameter validation... except
        # that a usable store is created eagerly when possible so that the
        # persisted cap can be checked on reopen.
        self._initialization_error: ReplayStoreError | None = None

        try:
            self._initialize_state()
        except ReplayStoreError as exc:
            self._initialization_error = exc

    @property
    def path(self) -> str:
        """The state file path this guard uses."""
        return self._path

    @property
    def max_entries(self) -> int:
        """The fixed capacity cap of this guard (and of its state file)."""
        return self._max_entries

    @property
    def clock(self) -> Callable[[], int]:
        """The clock callable used for time readings."""
        return self._clock

    def __repr__(self) -> str:
        return (
            f"ReplayGuard(path={self._path!r}, max_entries={self._max_entries}, "
            f"clock={self._clock!r})"
        )

    # ------------------------------------------------------------------
    # Clock
    # ------------------------------------------------------------------

    def read_clock(self) -> int:
        """Take and validate one clock reading for this decode invocation."""
        value = self._clock()
        if not _is_strict_int(value) or value < 0:
            raise ValueError(
                "clock must return a non-negative integer of Unix seconds "
                "(booleans are not integers)"
            )
        return value

    # ------------------------------------------------------------------
    # File locking and state I/O
    # ------------------------------------------------------------------

    @contextlib.contextmanager
    def _file_lock(self) -> Any:
        try:
            lock_fd = os.open(self._lock_path, os.O_RDWR | os.O_CREAT, 0o600)
        except OSError as exc:
            raise ReplayStoreError(
                f"cannot open replay guard lock file {self._lock_path!r}: {exc}"
            ) from exc

        if fcntl is not None:
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_EX)
            except OSError as exc:
                os.close(lock_fd)
                raise ReplayStoreError(
                    f"cannot acquire replay guard lock {self._lock_path!r}: {exc}"
                ) from exc
        try:
            yield
        finally:
            if fcntl is not None:
                with contextlib.suppress(OSError):
                    fcntl.flock(lock_fd, fcntl.LOCK_UN)
            with contextlib.suppress(OSError):
                os.close(lock_fd)

    def _read_state(self) -> dict[str, Any]:
        """Read and structurally validate the state file.

        The caller must hold the file lock when a transaction needs a
        consistent read-modify-write cycle.
        """
        try:
            with open(self._path, "r", encoding="utf-8") as state_file:
                state = json.load(state_file)
        except FileNotFoundError as exc:
            raise ReplayStoreError(
                f"replay state file {self._path!r} does not exist"
            ) from exc
        except (OSError, json.JSONDecodeError) as exc:
            raise ReplayStoreError(
                f"cannot read replay state file {self._path!r}: {exc}"
            ) from exc

        if not isinstance(state, dict):
            raise ReplayStoreError("replay state file is not a JSON object")
        cap = state.get("max_entries")
        if not _is_strict_int(cap) or cap <= 0:
            raise ReplayStoreError("replay state file has an invalid 'max_entries' cap")
        if state.get("format", _STATE_FORMAT) != _STATE_FORMAT:
            raise ReplayStoreError("replay state file has an unknown format")
        floor = state.get("time_floor", 0)
        if not _is_strict_int(floor) or floor < 0:
            raise ReplayStoreError("replay state file has an invalid 'time_floor'")
        records = state.get("records")
        if not isinstance(records, list):
            raise ReplayStoreError("replay state file has an invalid 'records' list")
        for record in records:
            if not self._valid_record_shape(record):
                raise ReplayStoreError("replay state file contains an invalid record")
        return state

    @staticmethod
    def _valid_record_shape(record: Any) -> bool:
        if not isinstance(record, dict):
            return False
        issuer = record.get("iss")
        jti = record.get("jti")
        exp = record.get("exp")
        return (
            isinstance(issuer, str)
            and bool(issuer)
            and isinstance(jti, str)
            and bool(jti)
            and _is_strict_int(exp)
            and exp >= 0
        )

    def _write_state(self, state: dict[str, Any]) -> None:
        """Atomically commit *state* via a temp file and ``os.replace``."""
        directory = os.path.dirname(self._path) or "."
        try:
            fd, temporary_name = tempfile.mkstemp(
                prefix=".pyjwt-replay-", suffix=".tmp", dir=directory
            )
        except OSError as exc:
            raise ReplayStoreError(
                f"cannot create temporary replay state file in {directory!r}: {exc}"
            ) from exc

        try:
            with os.fdopen(fd, "w", encoding="utf-8") as state_file:
                json.dump(state, state_file, indent=2, ensure_ascii=False)
                state_file.write("\n")
                state_file.flush()
                os.fsync(state_file.fileno())
            os.replace(temporary_name, self._path)
            # Best-effort directory fsync so the rename is durable.  A failure
            # here does not undo the commit that already happened.
            try:
                directory_fd = os.open(directory, os.O_RDONLY)
            except OSError:
                directory_fd = -1
            if directory_fd >= 0:
                try:
                    os.fsync(directory_fd)
                except OSError:
                    pass
                finally:
                    os.close(directory_fd)
        except (OSError, TypeError, ValueError) as exc:
            with contextlib.suppress(OSError):
                os.unlink(temporary_name)
            raise ReplayStoreError(
                f"cannot commit replay state to {self._path!r}: {exc}"
            ) from exc

    def _initialize_state(self) -> None:
        """Create the state file on first use or verify its persisted cap."""
        with self._thread_lock:
            with self._file_lock():
                if os.path.exists(self._path):
                    state = self._read_state()
                    if state["max_entries"] != self._max_entries:
                        raise ValueError(
                            f"ReplayGuard max_entries={self._max_entries} conflicts "
                            f"with the cap {state['max_entries']} stored in "
                            f"{self._path!r}; the max_entries cap of an existing "
                            "state file cannot be changed"
                        )
                    return

                initial_state: dict[str, Any] = {
                    "format": _STATE_FORMAT,
                    "version": _STATE_VERSION,
                    "max_entries": self._max_entries,
                    "time_floor": 0,
                    "records": [],
                }
                self._write_state(initial_state)

    # ------------------------------------------------------------------
    # Time basis used by the ordinary claim checks
    # ------------------------------------------------------------------

    def time_basis(self, clock_now: int) -> int:
        """Return the effective Unix time for time-based claim checks.

        This is ``max(clock_now, time_floor)`` where *time_floor* is the
        last successfully committed consumption time.  The floor is read
        without taking the write lock; :meth:`consume` performs the
        authoritative locked re-check before committing.
        """
        state = self._read_state()
        floor = state["time_floor"]
        if not _is_strict_int(floor):
            raise ReplayStoreError("replay state file has an invalid 'time_floor'")
        return max(clock_now, floor)

    # ------------------------------------------------------------------
    # The atomic check-and-consume transaction
    # ------------------------------------------------------------------

    def consume(
        self,
        *,
        iss: str,
        jti: str,
        exp: int,
        clock_now: int | None = None,
    ) -> None:
        """Validate, record and commit consumption of ``(iss, jti)``.

        The whole check-and-write sequence runs under the process lock and
        the cross-process file lock, so concurrent calls are serialized into
        one order.  Expired records are reclaimed, the new record is added
        and the monotonic time bound is advanced -- all in one atomic commit.

        :raises ExpiredSignatureError: if the token's ``exp`` is not after
            the effective time at commit order.
        :raises ReplayedTokenError: if a still-valid record for ``(iss, jti)``
            already exists.
        :raises ReplayStoreError: if the store is at capacity with only valid
            records, or the state cannot be read/committed.
        """
        if self._initialization_error is not None:
            raise self._initialization_error

        if clock_now is None:
            clock_now = self.read_clock()
        elif not _is_strict_int(clock_now) or clock_now < 0:
            raise ValueError("clock reading must be a non-negative integer Unix second")

        if not isinstance(iss, str) or not iss:
            raise InvalidTokenError('Replay guard requires a non-empty string "iss"')
        if not isinstance(jti, str) or not jti:
            raise InvalidTokenError('Replay guard requires a non-empty string "jti"')
        if not _is_strict_int(exp) or exp < 0:
            raise InvalidTokenError(
                'Replay guard requires a non-negative integer "exp"'
            )

        with self._thread_lock:
            with self._file_lock():
                state = self._read_state()

                cap = state["max_entries"]
                if not _is_strict_int(cap) or cap <= 0:
                    raise ReplayStoreError(
                        "replay state file has an invalid 'max_entries' cap"
                    )
                if cap != self._max_entries:
                    raise ReplayStoreError(
                        f"stored cap {cap} does not match this guard's "
                        f"max_entries={self._max_entries}"
                    )

                floor = state["time_floor"]
                if not _is_strict_int(floor):
                    raise ReplayStoreError(
                        "replay state file has an invalid 'time_floor'"
                    )
                effective_now = max(clock_now, floor)

                # Reclaim every record whose exp has reached the effective
                # time ("exp 到这个时刻就过期").  Expired records do not
                # occupy capacity and are removed in the same commit as the
                # new consumption.
                live_records: list[dict[str, Any]] = []
                live_keys: set[tuple[str, str]] = set()
                for record in state["records"]:
                    if record["exp"] <= effective_now:
                        continue
                    key = (record["iss"], record["jti"])
                    live_records.append(record)
                    live_keys.add(key)

                # Authoritative expiry gate under the serialized order.  The
                # earlier claim validation used a possibly stale floor
                # snapshot; a concurrent commit may have advanced the bound.
                if exp <= effective_now:
                    raise ExpiredSignatureError("Signature has expired")

                token_key = (iss, jti)
                if token_key in live_keys:
                    raise ReplayedTokenError(
                        f"Token with iss={iss!r} and jti={jti!r} has already "
                        "been consumed by a replay guard"
                    )

                # Only valid records count; they are never evicted to make
                # room.  If the live set is full, reject the new token.
                if len(live_records) >= cap:
                    raise ReplayStoreError(
                        f"replay store at {self._path!r} is full: "
                        f"max_entries={cap} valid record(s) and no expired "
                        "records could be reclaimed"
                    )

                live_records.append({"iss": iss, "jti": jti, "exp": exp})

                new_state: dict[str, Any] = {
                    "format": _STATE_FORMAT,
                    "version": _STATE_VERSION,
                    "max_entries": cap,
                    # Monotonic lower bound: never move it backwards, even when
                    # the injected/system clock has rolled back.
                    "time_floor": effective_now,
                    "records": live_records,
                }
                self._write_state(new_state)


# ---------------------------------------------------------------------------
# Shared validation used by all four decode entry points
# ---------------------------------------------------------------------------


def validate_replay_policy(
    guard: ReplayGuard | None,
    *,
    merged_options: Options | FullOptions | None,
    leeway: float | timedelta,
    issuer: str | Container[str] | None,
    require_issuer_string: bool,
) -> ReplayGuard | None:
    """Validate the invocation configuration for a guard-protected decode.

    Returns the guard unchanged (or ``None`` when no guard was supplied).
    Every condition that would weaken the replay/claim guarantees raises
    :class:`ValueError` before any token processing.
    """
    if guard is None:
        return None
    if not isinstance(guard, ReplayGuard):
        raise TypeError("replay_guard must be a jwt.ReplayGuard instance or None")

    if isinstance(leeway, timedelta):
        leeway_seconds: float = leeway.total_seconds()
    else:
        leeway_seconds = leeway
    if leeway_seconds != 0:
        raise ValueError(
            "replay_guard requires leeway to be zero; clock skew leeway is "
            "incompatible with the monotonic replay time bound"
        )

    if merged_options is not None:
        for option_name in ("verify_signature", "verify_iss", "verify_exp"):
            if not merged_options.get(option_name, True):
                raise ValueError(
                    f"replay_guard requires {option_name!r} to remain enabled; "
                    "it cannot be disabled for a one-time-token entry point"
                )

    if require_issuer_string and (not isinstance(issuer, str) or not issuer):
        raise ValueError(
            "replay_guard requires a non-empty string 'issuer' for the "
            "fixed-key decode entry points"
        )

    return guard


def validate_replay_claims(
    payload: dict[str, Any], header: dict[str, Any]
) -> tuple[str, str, int]:
    """Validate the claim shapes the replay ledger relies on.

    The ordinary PyJWT claim checks still run first/alongside this; these
    additional strict rules guarantee a stable ``(iss, jti)`` key and a
    non-negative integer retention time.  Any violation is an
    :class:`InvalidTokenError` (the ``none`` algorithm is an
    :class:`InvalidAlgorithmError`, which is an ``InvalidTokenError``).
    """
    algorithm = header.get("alg") if isinstance(header, dict) else None
    if isinstance(algorithm, str) and algorithm.lower() == "none":
        raise InvalidAlgorithmError(
            'The "none" algorithm is not accepted with a replay guard'
        )

    issuer = payload.get("iss")
    if not isinstance(issuer, str) or not issuer:
        raise InvalidTokenError(
            'Replay guard requires the token to carry a non-empty string "iss" claim'
        )

    jti = payload.get("jti")
    if not isinstance(jti, str) or not jti:
        raise InvalidTokenError(
            'Replay guard requires the token to carry a non-empty string "jti" claim'
        )

    exp = payload.get("exp")
    if not _is_strict_int(exp) or exp < 0:
        raise InvalidTokenError(
            'Replay guard requires the token to carry a non-negative integer "exp" claim'
        )

    return issuer, jti, exp
