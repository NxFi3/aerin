import inspect

import numpy as np

from backend.core.context.builder import Builder
from backend.core.context.contributions import similar_memory_contributions
from backend.core.models.ContextEvent import (
    ContextEvent,
    ContextRole,
    ContextType,
)
from backend.core.models.MemoryItem import MemoryItem


def test_builder_accepts_ranked_similar_memories():
    assert "similar_memories" in inspect.signature(Builder.build_context).parameters


def test_similar_context_events_become_stm_contributions():
    event = ContextEvent(
        role=ContextRole.USER,
        type=ContextType.MESSAGE,
        content="I prefer local models.",
    )

    [item] = similar_memory_contributions([event])

    assert item.id == str(event.id)
    assert item.source == "stm"
    assert item.kind == "user:message"
    assert item.content == "I prefer local models."


def test_similar_memory_items_become_ltm_contributions():
    memory = MemoryItem(
        id=42,
        graph=None,
        mem_type="preference",
        value="Prefers local-first software.",
        embedding=np.zeros(4, dtype=np.float32),
        created_at=1,
        last_access=2,
        count=3,
        importance=0.8,
        deleted=0,
        raw_score=0.91,
    )

    [item] = similar_memory_contributions([memory])

    assert item.id == "42"
    assert item.source == "ltm"
    assert item.kind == "preference"
    assert "Prefers local-first software." in item.content
    assert "0.91" in item.content


def test_similar_memory_adapter_rejects_unknown_record_types():
    try:
        similar_memory_contributions([{"content": "not a typed memory"}])
    except TypeError as exc:
        assert "MemoryItem, ContextEvent" in str(exc)
    else:
        raise AssertionError("Expected unsupported memory type to be rejected")
