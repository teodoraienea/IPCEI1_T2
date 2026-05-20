from __future__ import annotations

import logging
from typing import List

from ibex_rag.config import AppConfig
from ibex_rag.generation.prompts import grounded_answer_prompt, diagram_answer_prompt
from ibex_rag.schemas import AssembledContext, EvidenceReference, GeneratedAnswer

logger = logging.getLogger(__name__)

try:  # pragma: no cover
    from openai import OpenAI
except ImportError:  # pragma: no cover
    OpenAI = None


class AnswerGenerator:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.client = None
        
        if config.models.enable_final_llm and OpenAI is not None:
            client_kwargs = {
                "api_key": config.models.final_llm_api_key or "local",
            }

            if getattr(config.models, "final_llm_base_url", None):
                client_kwargs["base_url"] = config.models.final_llm_base_url.rstrip("/")

            self.client = OpenAI(**client_kwargs)

    def _is_visual_query(self, query: str, context: AssembledContext) -> bool:
        q = query.lower()
        visual_terms = [
            "figure", "diagram", "image", "shown", "pipeline diagram",
            "block diagram", "timing diagram", "waveform", "datapath",
            "state machine", "fsm", "handshake", "ready", "valid"
        ]

        if any(term in q for term in visual_terms):
            return True

        return any(item.content_type == "figure_text" for item in context.items)

    def _fallback(self, context: AssembledContext) -> GeneratedAnswer:
        if not context.items:
            return GeneratedAnswer(
                answer_text="not found in provided context",
                citations=[],
                grounded=True,
                not_found=True,
                used_model="fallback_extractive",
            )

        answer_lines: List[str] = []
        citations: List[EvidenceReference] = []

        for item in context.items[:3]:
            lines = [line.strip() for line in item.text.strip().splitlines() if line.strip()]
            preview_source = next((line for line in lines if not line.startswith("#")), lines[0] if lines else "")
            preview = preview_source[:220]

            answer_lines.append(f"- {preview}")
            citations.append(
                EvidenceReference(
                    chunk_id=item.chunk_id,
                    file_name=item.file_name,
                    section_path=item.section_path,
                    source=item.source,
                )
            )

        return GeneratedAnswer(
            answer_text="\n".join(answer_lines),
            citations=citations,
            grounded=True,
            not_found=False,
            used_model="fallback_extractive",
        )

    def generate(self, query: str, context: AssembledContext) -> GeneratedAnswer:
        if self.client is None:
            return self._fallback(context)
        
        if self._is_visual_query(query, context):
            prompt = diagram_answer_prompt(query, context)
            system_prompt = (
                "You are a grounded hardware diagram assistant. "
                "Explain diagrams using only provided text and figure-derived evidence. "
                "Preserve exact labels. Do not hallucinate visual details. "
                "If visual interpretation is missing, say so clearly."
            )
        else:
            prompt = grounded_answer_prompt(query, context)
            
            system_prompt = (
                "You are a grounded hardware-document assistant. "
                "Answer only from the provided context. "
                "Preserve exact identifiers like CSR names, field names, addresses, and signal names. "
                "If the evidence shows that multiple related CSRs, registers, signals, or mechanisms are involved, "
                "state that explicitly instead of collapsing the answer to a single item. "
                "Prefer precise, technically faithful answers over short simplified ones. "
                "If the evidence is insufficient, say exactly: not found in provided context."
            )

        try:
            print("\n=== FINAL PROMPT TO MODEL ===")
            print(prompt[:4000])
            print("...")
            response = self.client.chat.completions.create(
                model=self.config.models.final_llm_model,
                temperature=0.1,
                max_tokens=self.config.models.final_llm_max_tokens,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
            )

            text = (response.choices[0].message.content or "").strip()
            if not text:
                text = "not found in provided context"

            citations = [
                EvidenceReference(
                    chunk_id=item.chunk_id,
                    file_name=item.file_name,
                    section_path=item.section_path,
                    source=item.source,
                )
                for item in context.items[:4]
            ]

            return GeneratedAnswer(
                answer_text=text,
                citations=citations,
                grounded=True,
                not_found=text.lower() == "not found in provided context",
                used_model=self.config.models.final_llm_model,
            )

        except Exception as exc:
            logger.warning("Final answer model failed, using fallback: %s", exc)
            return self._fallback(context)