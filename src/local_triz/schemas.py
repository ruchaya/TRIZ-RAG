from __future__ import annotations
from typing import Literal
from pydantic import BaseModel, Field

class Document(BaseModel):
    source_id: str
    document_type: Literal["article", "patent"]
    title: str
    abstract: str
    year: int | None = None
    identifier: str
    keywords: str = ""
    source_file: str
    row_number: int
    search_text: str

class Evidence(BaseModel):
    source_id: str
    identifier: str
    document_type: str
    title: str
    quote: str
    span_start: int
    span_end: int
    supports: str
    support_type: Literal["direct", "contextual"]

class SolutionCard(BaseModel):
    run_id: str
    problem_id: str
    problem_statement: str
    technical_contradiction: dict
    physical_contradiction: str
    ideal_final_result: str
    method: str = "Deterministic compact ARIZ"
    concept_id: str
    concept_name: str
    triz_basis: list[dict]
    technical_implementation: str
    feasibility: dict
    evidence: list[Evidence]
    engineering_inference: list[str] = Field(default_factory=list)
    evidence_status: Literal["supported", "partially_supported", "not_confirmed_by_corpus"]
    validation_plan: dict
