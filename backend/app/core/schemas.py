from pydantic import BaseModel, Field
from typing import List, Optional, Literal


class ComplexityEstimate(BaseModel):
    complexity: Literal["easy", "moderate", "high_risk"] = Field(
        ..., description="Difficulty level of the query"
    )
    needs_retrieval: bool = Field(
        ..., description="True if query asks for factual company docs or policies"
    )
    needs_calculator: bool = Field(
        ..., description="True if query contains arithmetic or math calculations"
    )
    needs_vision: bool = Field(
        default=False, description="True if query requires image/vision processing"
    )
    needs_audio: bool = Field(
        default=False, description="True if query requires audio/speech processing"
    )
    reasoning: str = Field(
        ..., description="1-sentence explanation of why this pathway was chosen"
    )
    max_budget_usd: float = Field(
        default=0.05, description="Maximum computational cost allowed for this query"
    )


class StepResult(BaseModel):
    step_name: str
    component: str
    output: str
    latency_ms: float
    cost_usd: float
    tokens: int


class RoutingDecision(BaseModel):
    query: str
    estimate: ComplexityEstimate
    planned_steps: List[str]
