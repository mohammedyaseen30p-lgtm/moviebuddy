"""End-to-end Movie Buddy pipeline combining Phases 4, 5, and 6."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.app.generator import GeneratedPickCard, GenerationResult, MovieBuddyGenerator
from src.guardrails.guards import check_input, check_output
from src.retrieval.retriever import MovieBuddyRetriever


@dataclass
class PipelineResponse:
    """Unified response returned to the Phase 7 Web UI and Phase 8 tests."""

    status: str
    message: str
    cards: list[GeneratedPickCard] = field(default_factory=list)
    relaxation_suggestions: list[dict[str, Any]] = field(default_factory=list)
    guardrail_flags: list[str] = field(default_factory=list)
    model_used: str | None = None
    used_fallback: bool = False


class MovieBuddyPipeline:
    """Stateless request pipeline: Input Guard -> Retrieval -> Groq -> Output Guard."""

    def __init__(
        self,
        retriever: MovieBuddyRetriever | None = None,
        generator: MovieBuddyGenerator | None = None,
    ) -> None:
        self.retriever = retriever or MovieBuddyRetriever()
        self.generator = generator or MovieBuddyGenerator()

    def ask(self, user_query: str, top_k: int = 5) -> PipelineResponse:
        """Process one user query end-to-end with pre and post guardrails."""
        guard_in = check_input(
            user_query,
            title_resolver=self.retriever.resolve_anchor_title,
        )
        if not guard_in.allowed:
            gen_blocked = GenerationResult(
                status=guard_in.status,
                message=guard_in.refusal_message or "",
                cards=guard_in.cards,
                model_used=self.generator.model,
            )
            verified = check_output(gen_blocked, retrieval_result=None)
            return PipelineResponse(
                status=verified.status,
                message=verified.message,
                cards=verified.cards,
                guardrail_flags=guard_in.flags,
                model_used=verified.model_used,
            )

        retrieval = self.retriever.retrieve(guard_in.sanitized_query, top_k=top_k)
        generated = self.generator.generate(retrieval)
        verified = check_output(generated, retrieval_result=retrieval)

        return PipelineResponse(
            status=verified.status,
            message=verified.message,
            cards=verified.cards,
            relaxation_suggestions=verified.relaxation_suggestions,
            guardrail_flags=guard_in.flags,
            model_used=verified.model_used,
            used_fallback=verified.used_fallback,
        )
