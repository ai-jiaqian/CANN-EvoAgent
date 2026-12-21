"""Built-in Injectors: what the agent actually sees (architecture 9.4).

The injector renders the final memory context with a fixed template and a
real token budget: a deterministic ``Tokenizer`` abstraction counts tokens,
and entries are included in selection order only while the fully rendered
text fits the configured budget. The complete injected text (not just
memory IDs) is returned for persistence, and ``memory_ids`` records exactly
which memories actually entered the prompt — only those may receive credit.
"""

from __future__ import annotations

from typing import Literal, Protocol, runtime_checkable

from pydantic import Field

from memrl.contracts.memory import (
    InjectionBudget,
    MemorySelection,
    MemoryView,
    PipelineContext,
)
from memrl.contracts.runtime import MemoryContext
from memrl.domain.base import DOMAIN_SCHEMA_VERSION, StrictModel
from memrl.memory.errors import MemoryPipelineError


@runtime_checkable
class Tokenizer(Protocol):
    """Deterministic token counting for the memory injection budget."""

    def count_tokens(self, text: str) -> int: ...


class WhitespaceTokenizer:
    """Simple deterministic tokenizer: one whitespace-separated word = 1 token."""

    component_id = "whitespace_tokenizer_v1"

    def count_tokens(self, text: str) -> int:
        return len(text.split())


@runtime_checkable
class ArtifactTextSource(Protocol):
    """Read access to content-addressed artifacts (satisfied by the CAS)."""

    def get(self, sha256: str) -> bytes: ...


class FixedTemplateInjectorConfig(StrictModel):
    """Fixed template + token budget.

    ``max_tokens`` is a real tokenizer budget (None = unbounded). Entries
    are included in selection order; rendering stops at the first entry
    that would exceed the budget, so the injected set is always a
    deterministic prefix of the selection.
    """

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    header: str = "Relevant past experience:"
    footer: str = "End of past experience."
    max_tokens: int | None = Field(default=None, gt=0)


class NullInjector:
    """Inject nothing (profile A)."""

    component_id = "null_injector_v1"

    def render(
        self,
        selection: MemorySelection,
        memory_view: MemoryView,
        budget: InjectionBudget | None,
        context: PipelineContext,
    ) -> MemoryContext:
        return MemoryContext(injected_text="", memory_ids=[], token_count=0)


class FixedTemplateInjector:
    """Fixed-template renderer with a deterministic token budget."""

    component_id = "fixed_template_injector_v1"

    def __init__(
        self,
        *,
        text_source: ArtifactTextSource,
        tokenizer: Tokenizer | None = None,
        config: FixedTemplateInjectorConfig | None = None,
    ) -> None:
        self._text_source = text_source
        self._tokenizer = tokenizer if tokenizer is not None else WhitespaceTokenizer()
        self._config = config if config is not None else FixedTemplateInjectorConfig()

    @property
    def config(self) -> FixedTemplateInjectorConfig:
        return self._config

    def _entry_text(self, memory_view: MemoryView, memory_id: str) -> str:
        for entry in memory_view.entries:
            if entry.memory_id == memory_id:
                raw = self._text_source.get(entry.renderable_view_ref)
                return raw.decode("utf-8")
        raise MemoryPipelineError(f"selected memory not in view: {memory_id}")

    def _render(self, header: str, blocks: list[str], footer: str) -> str:
        parts = [header, *blocks, footer]
        return "\n\n".join(parts)

    def render(
        self,
        selection: MemorySelection,
        memory_view: MemoryView,
        budget: InjectionBudget | None,
        context: PipelineContext,
    ) -> MemoryContext:
        if not selection.selected:
            return MemoryContext(injected_text="", memory_ids=[], token_count=0)
        cfg = self._config
        limits = [
            limit
            for limit in (cfg.max_tokens, budget.max_tokens if budget else None)
            if limit is not None
        ]
        effective_max_tokens = min(limits) if limits else None
        blocks: list[str] = []
        included: list[str] = []
        for memory_id in selection.selected:
            text = self._entry_text(memory_view, str(memory_id))
            candidate_blocks = [*blocks, f"[memory {len(blocks) + 1}]\n{text}"]
            rendered = self._render(cfg.header, candidate_blocks, cfg.footer)
            if (
                effective_max_tokens is not None
                and self._tokenizer.count_tokens(rendered) > effective_max_tokens
            ):
                break
            blocks = candidate_blocks
            included.append(str(memory_id))
        if not blocks:
            # Nothing fit the budget: inject nothing rather than a hollow
            # header/footer wrapper with zero memories inside.
            return MemoryContext(injected_text="", memory_ids=[], token_count=0)
        final_text = self._render(cfg.header, blocks, cfg.footer)
        return MemoryContext(
            injected_text=final_text,
            memory_ids=included,
            token_count=self._tokenizer.count_tokens(final_text),
        )
