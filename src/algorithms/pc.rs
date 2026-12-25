use crate::graph::causal_graph::CausalGraph;

/// todo: write down assumptions; if graph has edges, should i assume they are required?
pub fn pc(causal_graph: CausalGraph) -> CausalGraph {
    let result_graph = causal_graph.clone();

    result_graph
}
