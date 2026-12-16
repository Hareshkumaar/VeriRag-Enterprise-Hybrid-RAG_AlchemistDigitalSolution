"""LangGraph StateGraph orchestrating bounded corrective RAG with immutable filters."""

import time
from typing import Any, Callable, Dict, List, Optional, Tuple, TypedDict

from langgraph.graph import END, START, StateGraph

from backend.config import ABSTENTION_MESSAGE, get_settings
from backend.generator import (
    DraftResponse,
    GenerationResult,
    GroundedGenerator,
    is_query_injection,
)
from backend.retriever import HybridRetriever, RetrievedChunk
from backend.telemetry import StageTimings, TokenUsage, measure_stage


class GraphState(TypedDict, total=False):
    original_question: str
    refined_query: str
    immutable_filters: Dict[str, Any]
    chunk_map: Dict[str, Dict[str, Any]]
    dense_hits: Dict[str, Tuple[int, float]]
    sparse_hits: Dict[str, Tuple[int, float]]
    top_fused: List[Tuple[str, float]]
    candidate_ranks: List[Dict[str, Any]]
    selected_evidence: List[RetrievedChunk]
    draft: Optional[DraftResponse]
    validated_claims: List[Tuple[str, List[str]]]
    model_used: Optional[str]
    verification_reasons: List[str]
    attempt_count: int
    max_retries: int
    outcome: str
    abstention_reason: Optional[str]
    correction_action: str
    prior_feedback: Optional[str]
    final_result: Optional[GenerationResult]
    timings: StageTimings
    usage: TokenUsage
    stage_events: List[Dict[str, Any]]
    started_at: float


class VeriRagGraphRunner:
    """Compiles and executes the LangGraph corrective RAG workflow."""

    def __init__(
        self,
        retriever: HybridRetriever,
        generator: GroundedGenerator,
    ) -> None:
        self.retriever = retriever
        self.generator = generator
        self.settings = get_settings()
        self.graph = self._build_graph()

    def _record_event(
        self,
        state: GraphState,
        node: str,
        status: str,
        detail: Optional[str] = None,
        on_event: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> List[Dict[str, Any]]:
        events = list(state.get("stage_events", []))
        evt = {
            "node": node,
            "status": status,
            "attempt": state.get("attempt_count", 1),
            "elapsed_ms": round((time.perf_counter() - state["started_at"]) * 1000.0, 2),
            "detail": detail,
        }
        events.append(evt)
        if on_event is not None:
            on_event(evt)
        return events

    def _within_budget(self, state: GraphState) -> bool:
        elapsed = time.perf_counter() - state["started_at"]
        return elapsed < self.settings.graph_max_wall_seconds

    def _build_graph(self):
        builder = StateGraph(GraphState)

        builder.add_node("validate", self._node_validate)
        builder.add_node("retrieve", self._node_retrieve)
        builder.add_node("fuse", self._node_fuse)
        builder.add_node("rerank", self._node_rerank)
        builder.add_node("confidence_gate", self._node_confidence_gate)
        builder.add_node("generate", self._node_generate)
        builder.add_node("verify", self._node_verify)
        builder.add_node("correct", self._node_correct)
        builder.add_node("abstain", self._node_abstain)
        builder.add_node("finalize", self._node_finalize)

        builder.add_edge(START, "validate")
        builder.add_conditional_edges(
            "validate",
            lambda s: "abstain" if s.get("outcome") == "abstained" else "retrieve",
            {"abstain": "abstain", "retrieve": "retrieve"},
        )
        builder.add_edge("retrieve", "fuse")
        builder.add_edge("fuse", "rerank")
        builder.add_edge("rerank", "confidence_gate")
        builder.add_conditional_edges(
            "confidence_gate",
            lambda s: s.get("correction_action", "generate"),
            {"generate": "generate", "correct": "correct", "abstain": "abstain"},
        )
        builder.add_conditional_edges(
            "generate",
            lambda s: s.get("correction_action", "verify"),
            {"verify": "verify", "correct": "correct", "abstain": "abstain"},
        )
        builder.add_conditional_edges(
            "verify",
            lambda s: s.get("correction_action", "finalize"),
            {"finalize": "finalize", "correct": "correct", "abstain": "abstain"},
        )
        builder.add_conditional_edges(
            "correct",
            lambda s: s.get("correction_action", "abstain"),
            {"retrieve": "retrieve", "generate": "generate", "abstain": "abstain"},
        )
        builder.add_edge("abstain", "finalize")
        builder.add_edge("finalize", END)

        return builder.compile()

    def _node_validate(self, state: GraphState) -> Dict[str, Any]:
        q = state["original_question"].strip()
        if is_query_injection(q):
            return {
                "outcome": "abstained",
                "abstention_reason": "Query rejected by prompt-injection guardrail.",
                "verification_reasons": state.get("verification_reasons", [])
                + ["Prompt-injection guardrail triggered."],
                "stage_events": self._record_event(state, "validate", "blocked", "Query injection guardrail"),
            }
        return {
            "refined_query": q,
            "stage_events": self._record_event(state, "validate", "done"),
        }

    def _node_retrieve(self, state: GraphState) -> Dict[str, Any]:
        filters = state["immutable_filters"]
        chunk_map, dense_hits, sparse_hits = self.retriever.retrieve_branches(
            query=state["refined_query"],
            document_ids=filters.get("document_ids"),
            department=filters.get("department"),
            timings=state["timings"],
        )
        return {
            "chunk_map": chunk_map,
            "dense_hits": dense_hits,
            "sparse_hits": sparse_hits,
            "stage_events": self._record_event(
                state,
                "retrieve",
                "done",
                f"dense={len(dense_hits)}, sparse={len(sparse_hits)}",
            ),
        }

    def _node_fuse(self, state: GraphState) -> Dict[str, Any]:
        top_fused = self.retriever.fuse_candidates(
            dense_hits=state.get("dense_hits", {}),
            sparse_hits=state.get("sparse_hits", {}),
            timings=state["timings"],
        )
        return {
            "top_fused": top_fused,
            "stage_events": self._record_event(
                state, "fuse", "done", f"fused={len(top_fused)}"
            ),
        }

    def _node_rerank(self, state: GraphState) -> Dict[str, Any]:
        selected = self.retriever.rerank_candidates(
            query=state["refined_query"],
            chunk_map=state.get("chunk_map", {}),
            dense_hits=state.get("dense_hits", {}),
            sparse_hits=state.get("sparse_hits", {}),
            top_fused=state.get("top_fused", []),
            timings=state["timings"],
        )
        ranks_snapshot = list(state.get("candidate_ranks", []))
        ranks_snapshot.append(
            {
                "attempt": state.get("attempt_count", 1),
                "query": state["refined_query"],
                "top_chunk_ids": [c.chunk_id for c in selected],
                "top_reranker_score": selected[0].reranker_score if selected else None,
            }
        )
        return {
            "selected_evidence": selected,
            "candidate_ranks": ranks_snapshot,
            "stage_events": self._record_event(
                state, "rerank", "done", f"selected={len(selected)}"
            ),
        }

    def _node_confidence_gate(self, state: GraphState) -> Dict[str, Any]:
        selected = state.get("selected_evidence", [])
        if not selected:
            return {
                "correction_action": "abstain",
                "abstention_reason": "No matching evidence chunks retrieved.",
                "verification_reasons": state.get("verification_reasons", [])
                + ["Empty retrieval result."],
                "stage_events": self._record_event(
                    state, "confidence_gate", "abstain", "Empty evidence"
                ),
            }

        top_score = max(c.reranker_score for c in selected)
        if top_score < self.settings.confidence_threshold:
            # Clearly irrelevant evidence (well below threshold) abstains immediately
            clearly_irrelevant = top_score < (self.settings.confidence_threshold - 2.5)
            can_retry = (
                not clearly_irrelevant
                and state.get("attempt_count", 1) <= state.get("max_retries", 2)
                and self._within_budget(state)
            )
            reason = (
                f"Top reranker score ({top_score:.3f}) below threshold "
                f"({self.settings.confidence_threshold:.3f})."
            )
            if can_retry:
                return {
                    "correction_action": "correct",
                    "abstention_reason": reason,
                    "prior_feedback": "Weak retrieval score; refine query terms.",
                    "verification_reasons": state.get("verification_reasons", []) + [reason],
                    "stage_events": self._record_event(
                        state, "confidence_gate", "retry", reason
                    ),
                }
            return {
                "correction_action": "abstain",
                "abstention_reason": reason,
                "verification_reasons": state.get("verification_reasons", []) + [reason],
                "stage_events": self._record_event(
                    state, "confidence_gate", "abstain", reason
                ),
            }

        return {
            "correction_action": "generate",
            "stage_events": self._record_event(
                state, "confidence_gate", "pass", f"top_score={top_score:.3f}"
            ),
        }

    def _node_generate(self, state: GraphState) -> Dict[str, Any]:
        selected = state.get("selected_evidence", [])
        chunk_map = {c.chunk_id: c for c in selected}
        with measure_stage() as t_gen:
            try:
                draft, model_used = self.generator.generate_draft(
                    question=state["original_question"],
                    retrieved=selected,
                    usage=state["usage"],
                    prior_feedback=state.get("prior_feedback"),
                )
            except ValueError as exc:
                state["timings"].generation_ms += t_gen["ms"]
                can_retry = (
                    state.get("attempt_count", 1) <= state.get("max_retries", 2)
                    and self._within_budget(state)
                )
                reason = f"Malformed structured output: {exc}"
                return {
                    "correction_action": "correct" if can_retry else "abstain",
                    "abstention_reason": reason,
                    "prior_feedback": "Return valid JSON matching schema with exact chunk_ids.",
                    "verification_reasons": state.get("verification_reasons", []) + [reason],
                    "stage_events": self._record_event(state, "generate", "error", reason),
                }
        state["timings"].generation_ms += t_gen["ms"]

        ok, validated_claims, err_reason = self.generator.validate_draft_citations(
            draft, chunk_map
        )
        if not ok:
            can_retry = (
                state.get("attempt_count", 1) <= state.get("max_retries", 2)
                and self._within_budget(state)
            )
            if draft.abstain:
                # Model explicitly abstained; check if refined retrieval might help
                return {
                    "draft": draft,
                    "model_used": model_used,
                    "correction_action": "correct" if can_retry else "abstain",
                    "abstention_reason": err_reason,
                    "prior_feedback": f"Model abstained ({err_reason}); try refining search.",
                    "verification_reasons": state.get("verification_reasons", []) + [str(err_reason)],
                    "stage_events": self._record_event(state, "generate", "abstain_draft", err_reason),
                }
            return {
                "draft": draft,
                "model_used": model_used,
                "correction_action": "correct" if can_retry else "abstain",
                "abstention_reason": err_reason,
                "prior_feedback": f"Fix citation issue: {err_reason}",
                "verification_reasons": state.get("verification_reasons", []) + [str(err_reason)],
                "stage_events": self._record_event(state, "generate", "invalid_citations", err_reason),
            }

        return {
            "draft": draft,
            "validated_claims": validated_claims,
            "model_used": model_used,
            "correction_action": "verify",
            "stage_events": self._record_event(
                state, "generate", "done", f"claims={len(validated_claims)}"
            ),
        }

    def _node_verify(self, state: GraphState) -> Dict[str, Any]:
        selected = state.get("selected_evidence", [])
        chunk_map = {c.chunk_id: c for c in selected}
        validated_claims = state.get("validated_claims", [])

        with measure_stage() as t_ver:
            try:
                ver_res = self.generator.verify_claims(
                    question=state["original_question"],
                    validated_claims=validated_claims,
                    chunk_map=chunk_map,
                    usage=state["usage"],
                )
            except ValueError:
                state["timings"].verification_ms += t_ver["ms"]
                return {
                    "correction_action": "abstain",
                    "abstention_reason": "Verifier returned malformed output (fail-closed).",
                    "verification_reasons": state.get("verification_reasons", [])
                    + ["Verifier malformed output."],
                    "stage_events": self._record_event(state, "verify", "error", "Malformed verifier"),
                }
        state["timings"].verification_ms += t_ver["ms"]

        if ver_res.supported:
            return {
                "outcome": "answered",
                "correction_action": "finalize",
                "stage_events": self._record_event(state, "verify", "pass"),
            }

        reason = ver_res.reason or "Post-generation verifier rejected factual support."
        reasons = state.get("verification_reasons", []) + [reason]
        can_retry = (
            state.get("attempt_count", 1) <= state.get("max_retries", 2)
            and self._within_budget(state)
        )
        if not can_retry:
            return {
                "correction_action": "abstain",
                "abstention_reason": reason,
                "verification_reasons": reasons,
                "stage_events": self._record_event(state, "verify", "exhausted", reason),
            }

        return {
            "correction_action": "correct",
            "abstention_reason": reason,
            "prior_feedback": reason,
            "verification_reasons": reasons,
            "draft": None if not ver_res.repairable else state.get("draft"),
            "stage_events": self._record_event(
                state,
                "verify",
                "retry",
                f"repairable={ver_res.repairable}, needs_retrieval={ver_res.needs_retrieval}: {reason}",
            ),
        }

    def _node_correct(self, state: GraphState) -> Dict[str, Any]:
        next_attempt = state.get("attempt_count", 1) + 1
        if next_attempt > state.get("max_retries", 2) + 1 or not self._within_budget(state):
            return {
                "correction_action": "abstain",
                "stage_events": self._record_event(state, "correct", "exhausted"),
            }

        feedback = state.get("prior_feedback") or state.get("abstention_reason") or ""
        # If we have no draft or need new evidence, refine query (never broaden immutable_filters)
        if state.get("draft") is None or "missing" in feedback.lower() or "weak retrieval" in feedback.lower() or "abstained" in feedback.lower():
            refined = self.generator.refine_query(
                original_question=state["original_question"],
                previous_query=state["refined_query"],
                reason=feedback,
                usage=state["usage"],
            )
            return {
                "attempt_count": next_attempt,
                "refined_query": refined,
                "correction_action": "retrieve",
                "stage_events": self._record_event(
                    state, "correct", "refine_retrieval", f"attempt={next_attempt}, query={refined}"
                ),
            }

        return {
            "attempt_count": next_attempt,
            "correction_action": "generate",
            "stage_events": self._record_event(
                state, "correct", "repair_generation", f"attempt={next_attempt}"
            ),
        }

    def _node_abstain(self, state: GraphState) -> Dict[str, Any]:
        return {
            "outcome": "abstained",
            "final_result": GenerationResult(
                answer=ABSTENTION_MESSAGE,
                abstained=True,
                abstention_reason=state.get("abstention_reason")
                or "Insufficient verified evidence.",
                citations=[],
                model_used=state.get("model_used"),
                usage=state["usage"],
            ),
            "stage_events": self._record_event(
                state, "abstain", "done", state.get("abstention_reason")
            ),
        }

    def _node_finalize(self, state: GraphState) -> Dict[str, Any]:
        if state.get("outcome") == "abstained" and state.get("final_result") is not None:
            return {
                "stage_events": self._record_event(state, "finalize", "done", "abstained"),
            }

        selected = state.get("selected_evidence", [])
        chunk_map = {c.chunk_id: c for c in selected}
        final_res = self.generator.format_verified_answer(
            validated_claims=state.get("validated_claims", []),
            chunk_map=chunk_map,
            model_used=state.get("model_used"),
            usage=state["usage"],
        )
        return {
            "outcome": "answered",
            "final_result": final_res,
            "stage_events": self._record_event(
                state, "finalize", "done", f"citations={len(final_res.citations)}"
            ),
        }

    def run(
        self,
        question: str,
        document_ids: Optional[List[str]] = None,
        department: Optional[str] = None,
        on_event: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> GraphState:
        """Execute the compiled LangGraph workflow and return final state."""
        timings = StageTimings()
        usage = TokenUsage()
        initial_state: GraphState = {
            "original_question": question,
            "refined_query": question,
            "immutable_filters": {
                "document_ids": list(document_ids) if document_ids else None,
                "department": department,
            },
            "candidate_ranks": [],
            "selected_evidence": [],
            "draft": None,
            "validated_claims": [],
            "model_used": None,
            "verification_reasons": [],
            "attempt_count": 1,
            "max_retries": self.settings.max_corrective_retries,
            "outcome": "pending",
            "abstention_reason": None,
            "correction_action": "none",
            "prior_feedback": None,
            "final_result": None,
            "timings": timings,
            "usage": usage,
            "stage_events": [],
            "started_at": time.perf_counter(),
        }

        if on_event is None:
            final_state = self.graph.invoke(initial_state)
        else:
            final_state = initial_state
            seen_events = 0
            for update in self.graph.stream(initial_state, stream_mode="values"):
                final_state = update
                events = final_state.get("stage_events", [])
                while seen_events < len(events):
                    on_event(events[seen_events])
                    seen_events += 1

        timings.total_ms = round(
            (time.perf_counter() - initial_state["started_at"]) * 1000.0, 2
        )
        return final_state
