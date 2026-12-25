from langgraph.graph import END, START, StateGraph

from app.graph.nodes import Deps, make_nodes, make_routers
from app.graph.state import ResearchState


def build_graph(deps: Deps, checkpointer=None):
    """Assemble and compile the research workflow.

    plan -> retrieve -> [web_search] -> write -> evaluate -> (write | human_review | finalize)
    The evaluate -> write edge is the self-correction loop, capped by max_revisions.
    The graph interrupts before human_review so a person can approve or request changes.
    """
    graph = StateGraph(ResearchState)
    for name, node in make_nodes(deps).items():
        graph.add_node(name, node)
    routers = make_routers(deps)

    graph.add_edge(START, "plan")
    graph.add_edge("plan", "retrieve")
    graph.add_conditional_edges(
        "retrieve",
        routers["after_retrieve"],
        {"web_search": "web_search", "write": "write"},
    )
    graph.add_edge("web_search", "write")
    graph.add_edge("write", "evaluate")
    graph.add_conditional_edges(
        "evaluate",
        routers["after_evaluate"],
        {"write": "write", "human_review": "human_review", "finalize": "finalize"},
    )
    graph.add_conditional_edges(
        "human_review",
        routers["after_review"],
        {"write": "write", "finalize": "finalize"},
    )
    graph.add_edge("finalize", END)

    return graph.compile(checkpointer=checkpointer, interrupt_before=["human_review"])
