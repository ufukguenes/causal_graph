pub mod graph_config;
pub mod graph_trait;
pub mod random_graph;

use crate::{influence::Influence, random_variables::RandomVariable};
use petgraph::{Graph, graph::DiGraph};

pub struct CausalGraph(pub DiGraph<RandomVariable, Influence>);

impl CausalGraph {
    pub fn new() -> Self {
        CausalGraph(Graph::new())
    }
}

impl Default for CausalGraph {
    fn default() -> Self {
        Self::new()
    }
}
