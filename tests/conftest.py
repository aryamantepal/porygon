"""Hypothesis profiles for the property tests in tests/properties/.

`fast` (the default) keeps the whole suite quick. `thorough` is opt-in:

    uv run pytest tests/properties --hypothesis-profile=thorough
"""

from __future__ import annotations

from hypothesis import HealthCheck, settings

_QUIET = [HealthCheck.too_slow, HealthCheck.function_scoped_fixture]
settings.register_profile("fast", max_examples=60, deadline=None, suppress_health_check=_QUIET)
settings.register_profile("thorough", max_examples=3000, deadline=None, suppress_health_check=_QUIET)
settings.load_profile("fast")
