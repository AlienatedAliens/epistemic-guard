"""0.6.9: GenAI semantic-convention and idempotency attributes on exported OTel data."""

from __future__ import annotations

import pytest

from epistemic_guard import ToolReceipt, attach_otel_evidence, receipt_to_otel_attributes


class _FakeSpan:
    def __init__(self) -> None:
        self.attributes: dict[str, object] = {}
        self.events: list[tuple[str, dict[str, object]]] = []

    def set_attribute(self, key: str, value: object) -> None:
        self.attributes[key] = value

    def add_event(self, name: str, attributes: dict[str, object]) -> None:
        self.events.append((name, attributes))


def _receipt() -> ToolReceipt:
    return ToolReceipt(tool="write_file", ok=True, executed=True, call_id="c-1")


def test_receipt_attributes_carry_genai_keys_and_keep_existing() -> None:
    attrs = receipt_to_otel_attributes(_receipt(), idempotency_status="hit")
    assert attrs["gen_ai.operation.name"] == "execute_tool"
    assert attrs["gen_ai.tool.name"] == "write_file"
    assert attrs["epistemic_guard.idempotency.status"] == "hit"
    assert attrs["epistemic_guard.receipt.call_id"] == "c-1"
    assert attrs["epistemic_guard.receipt.tool"] == "write_file"
    # Unknown values collapse to "none"; default is "none".
    assert receipt_to_otel_attributes(_receipt())["epistemic_guard.idempotency.status"] == "none"
    bad = receipt_to_otel_attributes(_receipt(), idempotency_status="weird")
    assert bad["epistemic_guard.idempotency.status"] == "none"


@pytest.mark.parametrize("status", ["hit", "miss", "conflict", "none"])
def test_attach_otel_evidence_stamps_span_and_events(status: str) -> None:
    span = _FakeSpan()
    attach_otel_evidence(span, receipts=[_receipt()], idempotency_status=status)
    assert span.attributes["gen_ai.operation.name"] == "execute_tool"
    assert span.attributes["gen_ai.tool.name"] == "write_file"
    assert span.attributes["epistemic_guard.idempotency.status"] == status
    assert span.attributes["epistemic_guard.receipt_count"] == 1
    assert span.events[0][1]["epistemic_guard.idempotency.status"] == status


def test_no_receipts_adds_no_genai_keys() -> None:
    span = _FakeSpan()
    attach_otel_evidence(span, receipts=[])
    assert "gen_ai.tool.name" not in span.attributes


def test_real_otel_sdk_in_memory_exporter() -> None:
    pytest.importorskip(
        "opentelemetry.sdk.trace.export.in_memory_span_exporter",
        reason="opentelemetry-sdk is an optional dependency and is not installed here",
    )
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("test")
    with tracer.start_as_current_span("execute_tool write_file") as span:
        attach_otel_evidence(span, receipts=[_receipt()], idempotency_status="miss")
    (finished,) = exporter.get_finished_spans()
    attrs = dict(finished.attributes or {})
    assert attrs["gen_ai.operation.name"] == "execute_tool"
    assert attrs["gen_ai.tool.name"] == "write_file"
    assert attrs["epistemic_guard.idempotency.status"] == "miss"
