"""Pydantic schemas for LLM Router outputs."""

from typing import List, Optional

from pydantic import BaseModel, Field


class Entity(BaseModel):
    name: str = ""
    code: Optional[str] = None
    type: str = ""


class RetrievalPlan(BaseModel):
    database: str = ""
    priority: int = 1
    retrieval_method: str = ""
    reason: str = ""


class RouterOutput(BaseModel):
    primary_intent: str = ""
    sub_intents: List[str] = Field(default_factory=list)
    entities: List[Entity] = Field(default_factory=list)
    time_range: Optional[str] = None
    metrics: List[str] = Field(default_factory=list)
    answer_type: str = ""
    freshness: str = ""
    risk_level: str = ""
    retrieval_plan: List[RetrievalPlan] = Field(default_factory=list)
    query_rewrites: List[str] = Field(default_factory=list)
    confidence: float = 0.0
