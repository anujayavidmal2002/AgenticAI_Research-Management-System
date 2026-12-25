import operator
from typing import Annotated, Any, TypedDict


class ResearchState(TypedDict, total=False):
    """Shared state passed between agents in the LangGraph workflow.

    Nodes return partial updates. List fields use `operator.add` as a reducer,
    so each node appends to them instead of overwriting.
    """

    query: str
    require_review: bool
    use_web: bool

    sub_tasks: list[str]
    documents: Annotated[list[dict[str, Any]], operator.add]
    web_results: Annotated[list[dict[str, Any]], operator.add]

    answer: str
    critique: str
    eval_score: float
    iterations: int

    review_decision: str | None  # "approve" | "revise", set by the human reviewer
    review_comment: str

    status: str
