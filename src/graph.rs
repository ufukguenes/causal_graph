pub mod graph_config;
pub mod graph_trait;
pub mod random_graph;

use crate::{influence::Influence, random_variables::RandomVariable};
use petgraph::{Graph, dot::Dot, graph::DiGraph};

pub struct CausalGraph(pub DiGraph<RandomVariable, Influence>);

impl CausalGraph {
    pub fn new() -> Self {
        CausalGraph(Graph::new())
    }

    pub fn to_dot(&self) -> String {
        let dot_graph = Dot::with_config(&self.0, &[]);
        format!("{:?}", dot_graph)
    }
}

impl Default for CausalGraph {
    fn default() -> Self {
        Self::new()
    }
}
