from datetime import UTC, datetime, timedelta

import pytest


class FakeClock:
    """Deterministic clock: each call advances by `step` seconds."""

    def __init__(self, start: datetime | None = None, step: float = 1.0) -> None:
        self.t = start or datetime(2026, 1, 1, tzinfo=UTC)
        self.step = timedelta(seconds=step)

    def __call__(self) -> datetime:
        now = self.t
        self.t = self.t + self.step
        return now


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()
