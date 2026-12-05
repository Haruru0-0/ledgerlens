import json
from datetime import date
from pathlib import Path

import pytest

from ledgerlens.ratelimit import DailyQuotaExceeded, RateLimiter, TokenPacer, with_retry


class FakeTime:
    def __init__(self) -> None:
        self.now = 0.0
        self.slept: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


def test_limiter_sleeps_when_window_full() -> None:
    t = FakeTime()
    rl = RateLimiter(2, 60, clock=t.clock, sleep=t.sleep)
    rl.acquire()
    rl.acquire()
    rl.acquire()
    assert t.slept == [pytest.approx(60.0)]


def test_limiter_window_slides() -> None:
    t = FakeTime()
    rl = RateLimiter(2, 60, clock=t.clock, sleep=t.sleep)
    rl.acquire()
    t.now = 40.0
    rl.acquire()
    t.now = 50.0
    rl.acquire()  # waits only for the call at t=0 to leave
    rl.acquire()  # then for the call at t=40
    assert t.slept == [pytest.approx(10.0), pytest.approx(40.0)]


def test_daily_cap_persists_and_raises(tmp_path: Path) -> None:
    st = tmp_path / "rl.json"
    RateLimiter(100, 60, daily_cap=2, state_path=st, name="gemini").acquire()
    rl2 = RateLimiter(100, 60, daily_cap=2, state_path=st, name="gemini")
    rl2.acquire()
    with pytest.raises(DailyQuotaExceeded):
        rl2.acquire()


def test_daily_cap_raises_without_sleeping() -> None:
    t = FakeTime()
    rl = RateLimiter(1, 60, daily_cap=1, clock=t.clock, sleep=t.sleep)
    rl.acquire()
    with pytest.raises(DailyQuotaExceeded):
        rl.acquire()
    assert t.slept == []


def test_daily_count_is_per_name_and_per_day(tmp_path: Path) -> None:
    st = tmp_path / "state" / "rl.json"
    day = [date(2026, 1, 1)]
    gemini = RateLimiter(100, 60, daily_cap=1, state_path=st, name="gemini", today=lambda: day[0])
    cohere = RateLimiter(100, 60, daily_cap=1, state_path=st, name="cohere", today=lambda: day[0])
    gemini.acquire()
    cohere.acquire()
    day[0] = date(2026, 1, 2)
    gemini.acquire()
    assert json.loads(st.read_text(encoding="utf-8")) == {
        "gemini": {"2026-01-01": 1, "2026-01-02": 1},
        "cohere": {"2026-01-01": 1},
    }


def make_pacer(t: FakeTime, max_tokens: int = 100) -> TokenPacer:
    return TokenPacer(max_tokens, 60, clock=t.clock, sleep=t.sleep)


def test_pacer_lets_requests_through_while_they_fit_the_budget() -> None:
    t = FakeTime()
    pacer = make_pacer(t)
    for tokens in (60, 30, 10):
        pacer.acquire(tokens)
    assert t.slept == []


def test_pacer_window_slides() -> None:
    t = FakeTime()
    pacer = make_pacer(t)
    pacer.acquire(60)
    t.now = 40.0
    pacer.acquire(30)
    t.now = 50.0
    pacer.acquire(50)  # waits only for the 60 tokens sent at t=0 to leave
    pacer.acquire(40)  # then for the 30 sent at t=40
    assert t.slept == [pytest.approx(10.0), pytest.approx(40.0)]


def test_pacer_waits_for_as_many_requests_as_it_takes() -> None:
    t = FakeTime()
    pacer = make_pacer(t)
    pacer.acquire(40)
    t.now = 10.0
    pacer.acquire(40)
    t.now = 20.0
    pacer.acquire(90)
    assert t.slept == [pytest.approx(40.0), pytest.approx(10.0)]


def test_pacer_sends_an_oversized_request_alone() -> None:
    t = FakeTime()
    pacer = make_pacer(t)
    pacer.acquire(250)  # nothing in the window: waiting would not help
    assert t.slept == []
    pacer.acquire(1)
    pacer.acquire(250)
    assert t.slept == [pytest.approx(60.0), pytest.approx(60.0)]


def test_pacer_wait_does_not_record() -> None:
    t = FakeTime()
    pacer = make_pacer(t)
    pacer.wait(80)
    pacer.wait(80)
    assert t.slept == []
    pacer.record(80)
    pacer.wait(80)
    assert t.slept == [pytest.approx(60.0)]


def test_pacer_window_starts_when_the_tokens_are_recorded() -> None:
    t = FakeTime()
    pacer = make_pacer(t)
    pacer.wait(80)
    t.now = 30.0
    pacer.record(80)
    pacer.acquire(80)
    assert t.now == pytest.approx(90.0)


def test_with_retry_backs_off_then_succeeds() -> None:
    calls: list[int] = []
    slept: list[float] = []

    def fn() -> str:
        calls.append(1)
        if len(calls) < 3:
            raise RuntimeError("429")
        return "ok"

    assert with_retry(fn, is_retryable=lambda e: "429" in str(e), sleep=slept.append) == "ok"
    assert slept == [2.0, 4.0]


def test_with_retry_reraises_last_error_after_all_attempts() -> None:
    calls: list[int] = []
    slept: list[float] = []

    def fn() -> None:
        calls.append(1)
        raise RuntimeError(f"429 #{len(calls)}")

    with pytest.raises(RuntimeError, match="#3"):
        with_retry(fn, attempts=3, base_delay=1.0, is_retryable=lambda e: True, sleep=slept.append)
    assert slept == [1.0, 2.0]


def test_with_retry_reraises_non_retryable_immediately() -> None:
    calls: list[int] = []

    def fn() -> None:
        calls.append(1)
        raise ValueError("400")

    with pytest.raises(ValueError):
        with_retry(fn, is_retryable=lambda e: False, sleep=lambda s: pytest.fail("slept"))
    assert len(calls) == 1


def test_with_retry_does_not_retry_quota() -> None:
    def fn() -> None:
        raise DailyQuotaExceeded("gemini")

    with pytest.raises(DailyQuotaExceeded):
        with_retry(fn, is_retryable=lambda e: True, sleep=lambda s: pytest.fail("slept"))
