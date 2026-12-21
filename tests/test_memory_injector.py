"""Fixed-template injector: exact token budget and actual injected text.

The persisted injection is the full rendered text, and ``memory_ids`` is
exactly the set of memories that entered the prompt — only those may
receive credit (architecture 9.4/11).
"""

from __future__ import annotations

import pytest

from conftest import DictTextSource, fake_hash, make_context, make_memory_entry, make_memory_view
from memrl.contracts.memory import InjectionBudget, MemorySelection
from memrl.domain.memory import MemoryId
from memrl.memory.errors import MemoryPipelineError
from memrl.memory.injector import (
    FixedTemplateInjector,
    FixedTemplateInjectorConfig,
    NullInjector,
    WhitespaceTokenizer,
)


def _setup(
    texts: dict[str, str],
    *,
    max_tokens: int | None = None,
    header: str = "H",
    footer: str = "F",
) -> tuple[FixedTemplateInjector, object]:
    entries = tuple(make_memory_entry(memory_id=mid, content=mid) for mid in texts)
    source = DictTextSource({fake_hash(f"renderable:{mid}"): text for mid, text in texts.items()})
    injector = FixedTemplateInjector(
        text_source=source,
        config=FixedTemplateInjectorConfig(header=header, footer=footer, max_tokens=max_tokens),
    )
    return injector, make_memory_view(entries=entries)


def _selection(*memory_ids: str) -> MemorySelection:
    return MemorySelection(selected=[MemoryId(m) for m in memory_ids])


def test_renders_exact_text_in_selection_order() -> None:
    injector, view = _setup({"mem-1": "alpha beta", "mem-2": "gamma"})
    context = injector.render(_selection("mem-2", "mem-1"), view, None, make_context())
    expected = "H\n\n[memory 1]\ngamma\n\n[memory 2]\nalpha beta\n\nF"
    assert context.injected_text == expected
    assert context.memory_ids == ["mem-2", "mem-1"]
    assert context.token_count == WhitespaceTokenizer().count_tokens(expected)


def test_budget_boundary_is_exact() -> None:
    # "H\n\n[memory 1]\na b c\n\nF" = 7 tokens; adding "d e" makes 11.
    texts = {"mem-1": "a b c", "mem-2": "d e"}
    both, view = _setup(texts, max_tokens=11)
    context = both.render(_selection("mem-1", "mem-2"), view, None, make_context())
    assert context.memory_ids == ["mem-1", "mem-2"]
    assert context.token_count == 11

    one_less, view2 = _setup(texts, max_tokens=10)
    context2 = one_less.render(_selection("mem-1", "mem-2"), view2, None, make_context())
    assert context2.memory_ids == ["mem-1"]
    assert context2.injected_text == "H\n\n[memory 1]\na b c\n\nF"
    assert context2.token_count == 7


def test_episode_budget_tightens_profile_budget() -> None:
    injector, view = _setup({"mem-1": "a b c", "mem-2": "d e"}, max_tokens=100)
    context = injector.render(
        _selection("mem-1", "mem-2"),
        view,
        InjectionBudget(max_tokens=10),
        make_context(),
    )
    assert context.memory_ids == ["mem-1"]
    assert context.token_count == 7


def test_injected_set_is_deterministic_prefix_of_selection() -> None:
    # mem-2 exceeds the budget: it is excluded and so is everything after it,
    # and only the injected mem-1 may later receive credit.
    injector, view = _setup({"mem-1": "a", "mem-2": "b " * 20, "mem-3": "c"}, max_tokens=8)
    context = injector.render(_selection("mem-1", "mem-2", "mem-3"), view, None, make_context())
    assert context.memory_ids == ["mem-1"]
    assert "mem-2" not in context.injected_text
    assert "mem-3" not in context.injected_text


def test_nothing_fits_budget_injects_empty_context() -> None:
    # Even the first entry does not fit: no hollow header/footer wrapper.
    injector, view = _setup({"mem-1": "a b c d e f g h"}, max_tokens=3)
    context = injector.render(_selection("mem-1"), view, None, make_context())
    assert context.injected_text == ""
    assert context.memory_ids == []
    assert context.token_count == 0


def test_empty_selection_injects_nothing() -> None:
    injector, view = _setup({"mem-1": "a"}, max_tokens=100)
    context = injector.render(MemorySelection(), view, None, make_context())
    assert context.injected_text == ""
    assert context.memory_ids == []
    assert context.token_count == 0


def test_unbounded_budget_includes_everything() -> None:
    injector, view = _setup({"mem-1": "a " * 50, "mem-2": "b " * 50}, max_tokens=None)
    context = injector.render(_selection("mem-1", "mem-2"), view, None, make_context())
    assert context.memory_ids == ["mem-1", "mem-2"]


def test_selected_memory_missing_from_view_raises() -> None:
    injector, view = _setup({"mem-1": "a"})
    with pytest.raises(MemoryPipelineError, match="not in view"):
        injector.render(_selection("mem-9"), view, None, make_context())


def test_null_injector_renders_empty_context() -> None:
    _, view = _setup({"mem-1": "a"})
    context = NullInjector().render(_selection("mem-1"), view, None, make_context())
    assert context.injected_text == ""
    assert context.memory_ids == []
    assert context.token_count == 0


def test_custom_tokenizer_governs_the_budget() -> None:
    class CharTokenizer:
        def count_tokens(self, text: str) -> int:
            return len(text)

    entries = (make_memory_entry(memory_id="mem-1", content="mem-1"),)
    source = DictTextSource({fake_hash("renderable:mem-1"): "abcde"})
    view = make_memory_view(entries=entries)
    full = "H\n\n[memory 1]\nabcde\n\nF"
    injector = FixedTemplateInjector(
        text_source=source,
        tokenizer=CharTokenizer(),
        config=FixedTemplateInjectorConfig(header="H", footer="F", max_tokens=len(full) - 1),
    )
    context = injector.render(_selection("mem-1"), view, None, make_context())
    assert context.memory_ids == []  # one char over budget
    assert context.injected_text == ""
