from __future__ import annotations

from ibex_rag.schemas import AssembledContext


def grounded_answer_prompt(query: str, context: AssembledContext) -> str:
    snippets = []
    for idx, item in enumerate(context.items, start=1):
        snippets.append(
            f"[Evidence {idx}] file={item.file_name} section={' > '.join(item.section_path)} chunk_id={item.chunk_id}\n{item.text}"
        )
    joined = "\n\n".join(snippets)
    return (
        "Answer using only the provided context. Preserve exact hardware identifiers. "
        "First identify the direct sentence(s) that answer the query, then answer. "
        "If the query wording is singular but the evidence lists multiple CSRs/registers/signals/mechanisms, "
        "you must report the full set instead of choosing only one. "
        "Do not prefer a section title over an explicit sentence in the evidence. "
        "If the answer is not supported, say 'not found in provided context'. "
        "Return this format exactly:\n"
        "Answer: <concise grounded answer>\n"
        "Evidence: <Evidence numbers used and short reason>\n"
        "Some evidence may be generated from figures or diagrams. "
        "Treat figure-derived evidence as secondary unless it directly answers the query. "
        "When explicit text/table evidence and generated figure evidence disagree, prefer explicit source text. \n"
        f"Query:\n{query}\n\nContext:\n{joined}"
    )


def diagram_answer_prompt(query: str, context: AssembledContext) -> str:
    snippets = []

    for idx, item in enumerate(context.items, start=1):
        snippets.append(
            f"[Evidence {idx}] "
            f"file={item.file_name} "
            f"section={' > '.join(item.section_path)} "
            f"chunk_id={item.chunk_id} "
            f"content_type={item.content_type}\n"
            f"{item.text}"
        )

    joined = "\n\n".join(snippets)

    return (
        "You are explaining a hardware documentation diagram.\n"
        "Use only the provided context.\n"
        "Preserve exact visible labels and hardware identifiers.\n"
        "Do not invent signal names, stage names, registers, or arrows that are not supported.\n"
        "Nearby text may explain the diagram, but distinguish it from visual evidence.\n\n"
        "If the context contains only a figure filename/directive and no extracted visual description, say:\n"
        "\"The diagram image was found, but no visual interpretation was available in the retrieved context.\"\n\n"
        "Return this format exactly:\n"
        "Answer:\n"
        "1. What the diagram represents\n"
        "2. Main stages/components shown\n"
        "3. Direction of data/control flow\n"
        "4. Important hardware behavior implied by the diagram\n"
        "5. Relevant visual artifact path\n"
        "6. Evidence\n\n"
        f"Query:\n{query}\n\n"
        f"Context:\n{joined}"
    )