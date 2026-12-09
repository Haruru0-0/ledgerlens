"""Rate limiting, daily and monthly quotas and retries for external API calls."""

import json
import os
import time
from collections import deque
from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

_PACIFIC = ZoneInfo("America/Los_Angeles")


def pacific_today(now: datetime | None = None) -> date:
    """The date in Pacific time, where Gemini's daily quotas reset at midnight."""
    return (now or datetime.now(UTC)).astimezone(_PACIFIC).date()


class DailyQuotaExceeded(Exception):
    """The daily call cap of the named limiter has been reached."""

    _period = "daily"

    def __init__(self, name: str) -> None:
        super().__init__(f"{self._period} quota exceeded for {name!r}")
        self.name = name


class MonthlyQuotaExceeded(DailyQuotaExceeded):
    """The monthly call cap of the named limiter has been reached.

    A subclass of `DailyQuotaExceeded`, so whatever handles a spent quota handles it too.
    """

    _period = "monthly"


class RateLimiter:
    """Sliding-window limiter with optional daily and monthly caps.

    Daily counts are kept in the JSON file at `state_path` as `{name: {date_iso: count}}`,
    so they survive restarts. Without a `state_path` they last only as long as the object.
    The month's count is the sum of the day counts of the current calendar month.
    """

    def __init__(
        self,
        max_calls: int,
        period_s: float,
        daily_cap: int | None = None,
        state_path: Path | None = None,
        name: str = "default",
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        today: Callable[[], date] = date.today,
        monthly_cap: int | None = None,
    ) -> None:
        self.max_calls = max_calls
        self.period_s = period_s
        self.daily_cap = daily_cap
        self.monthly_cap = monthly_cap
        self.state_path = state_path
        self.name = name
        self._clock = clock
        self._sleep = sleep
        self._today = today
        self._calls: deque[float] = deque()
        self._memory_state: dict[str, dict[str, int]] = {}

    def acquire(self) -> None:
        """Wait until a call is allowed and record it.

        Raises `DailyQuotaExceeded` or `MonthlyQuotaExceeded`, without sleeping, once
        the daily or monthly cap is reached.
        """
        self._check_caps(self._load_state())
        self._wait_for_window()
        self._record_daily_call()
        self._calls.append(self._clock())

    def _wait_for_window(self) -> None:
        while True:
            now = self._clock()
            while self._calls and self._calls[0] + self.period_s <= now:
                self._calls.popleft()
            if len(self._calls) < self.max_calls:
                return
            self._sleep(self._calls[0] + self.period_s - now)

    def _check_caps(self, state: dict[str, dict[str, int]]) -> None:
        days = state.get(self.name, {})
        today = self._today()
        if self.daily_cap is not None and days.get(today.isoformat(), 0) >= self.daily_cap:
            raise DailyQuotaExceeded(self.name)
        if self.monthly_cap is not None:
            month = today.isoformat()[:7]  # YYYY-MM
            used = sum(n for day, n in days.items() if day.startswith(month))
            if used >= self.monthly_cap:
                raise MonthlyQuotaExceeded(self.name)

    def _record_daily_call(self) -> None:
        # Re-read: another limiter may have used the quota or the file while we slept.
        state = self._load_state()
        self._check_caps(state)
        days = state.setdefault(self.name, {})
        day = self._today().isoformat()
        days[day] = days.get(day, 0) + 1
        self._save_state(state)

    def _load_state(self) -> dict[str, dict[str, int]]:
        if self.state_path is None:
            return self._memory_state
        if not self.state_path.exists():
            return {}
        state: dict[str, dict[str, int]] = json.loads(self.state_path.read_text(encoding="utf-8"))
        return state

    def _save_state(self, state: dict[str, dict[str, int]]) -> None:
        if self.state_path is None:
            return
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        # Write then rename, so an interrupted run cannot leave a half-written file.
        tmp = self.state_path.with_name(self.state_path.name + ".tmp")
        tmp.write_text(json.dumps(state), encoding="utf-8")
        os.replace(tmp, self.state_path)


class TokenPacer:
    """Sliding-window limiter for the number of tokens sent per period."""

    def __init__(
        self,
        max_tokens: int,
        period_s: float,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.max_tokens = max_tokens
        self.period_s = period_s
        self._clock = clock
        self._sleep = sleep
        self._sent: deque[tuple[float, int]] = deque()  # (time, tokens)

    def acquire(self, tokens: int) -> None:
        """Wait until `tokens` more fit in the window and record them."""
        self.wait(tokens)
        self.record(tokens)

    def wait(self, tokens: int) -> None:
        """Wait until `tokens` more fit in the window, without recording them.

        A request larger than the whole budget waits for an empty window.
        """
        while True:
            now = self._clock()
            while self._sent and self._sent[0][0] + self.period_s <= now:
                self._sent.popleft()
            if not self._sent or sum(n for _, n in self._sent) + tokens <= self.max_tokens:
                return
            self._sleep(self._sent[0][0] + self.period_s - now)

    def record(self, tokens: int) -> None:
        """Count `tokens` as sent now."""
        self._sent.append((self._clock(), tokens))


def with_retry[T](
    fn: Callable[[], T],
    *,
    attempts: int = 5,
    base_delay: float = 2.0,
    is_retryable: Callable[[Exception], bool],
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    """Call `fn`, retrying retryable errors with exponential backoff.

    `DailyQuotaExceeded` (and so `MonthlyQuotaExceeded`) is never retried.
    """
    for i in range(attempts - 1):
        try:
            return fn()
        except DailyQuotaExceeded:
            raise
        except Exception as e:
            if not is_retryable(e):
                raise
            sleep(base_delay * 2**i)
    return fn()
