"""Pure-python tests for eval/schema.py (§12: test_metric_schema) -- no isaaclab needed."""

from __future__ import annotations

import pytest

from go2_paradigms.eval.schema import METRIC_SCHEMA, MetricSchemaError, validate


def test_schema_has_twenty_frozen_keys():
    assert len(METRIC_SCHEMA) == 20


def test_validate_accepts_exact_key_set():
    validate({k: 0.0 for k in METRIC_SCHEMA})


def test_validate_rejects_missing_key():
    incomplete = {k: 0.0 for k in list(METRIC_SCHEMA)[:-1]}
    with pytest.raises(MetricSchemaError):
        validate(incomplete)


def test_validate_rejects_unexpected_extra_key():
    extra = {k: 0.0 for k in METRIC_SCHEMA}
    extra["not_a_real_metric"] = 1.0
    with pytest.raises(MetricSchemaError):
        validate(extra)
