pub mod graph_config;
pub mod graph_trait;
pub mod random_graph;

use crate::{
    graph::{graph_config::CausalGraphConfig, graph_trait::GenerateGraph},
    influence::Influence,
    models::model_trait::Model,
    random_variables::RandomVariable,
};
use petgraph::{
    Graph,
    algo::is_cyclic_directed,
    dot::Dot,
    graph::{DiGraph, EdgeIndex, NodeIndex, NodeIndices},
};
use rand::RngExt;

pub struct ParentUpdate<M: Model> {
    pub parent_indices: Vec<NodeIndex>,
    pub edge_weights: Vec<Influence>,
    pub child_index: NodeIndex,
    pub new_model: M,
}

impl<M: Model> ParentUpdate<M> {
    pub fn validate(&self) -> bool {
        !(!self.parent_indices.is_sorted()
            || self.parent_indices.len() != self.edge_weights.len()
            || self.parent_indices.len() + 1 != self.new_model.get_input_dim())
    }
}

pub struct CausalGraph {
    graph: DiGraph<RandomVariable, Influence>,
}

impl CausalGraph {
    pub fn new_empty() -> Self {
        CausalGraph {
            graph: Graph::new(),
        }
    }

    pub fn generate_graph<R: RngExt, CombinedModel: Model, G: GenerateGraph<R>>(
        config: &mut CausalGraphConfig<R>,
    ) -> Self {
        config.validate().unwrap();

        let mut graph = CausalGraph::new_empty();

        for i in 0..config.number_of_initial_nodes {
            let new_node = G::new_initial_node(&format!("initial_{}", i), config);
            let _index = graph.add_node(new_node);
        }

        for i in 0..config.number_of_hidden_confounders {
            let new_node = G::new_hidden_confounder_node(&format!("hidden_{}", i), config);
            let _index = graph.add_node(new_node);
        }

        for i in 0..config.number_of_combined_nodes {
            let node_indices: Vec<_> = graph.node_indices().collect();
            let parents = G::sample_new_parents(&node_indices, config);

            let (new_node, edge_weights, new_model) =
                G::new_combined_node::<CombinedModel>(&format!("combined_{}", i), &parents, config);
            let new_idx = graph.add_node(new_node);

            let update = ParentUpdate {
                parent_indices: parents,
                edge_weights,
                child_index: new_idx,
                new_model,
            };

            graph.update_parents(update);
        }

        graph
    }

    pub fn to_dot(&self) -> String {
        let dot_graph = Dot::with_config(&self.graph, &[]);
        format!("{:?}", dot_graph)
    }

    pub fn update_parents<M: Model>(&mut self, update: ParentUpdate<M>) -> Vec<EdgeIndex> {
        assert!(update.validate(), "update not valid");

        let mut new_idxs = Vec::default();

        let parents_extrinsic_data: Vec<_> = self.get_parent_extrinsic_data(&update.parent_indices);
        let child_node = self.graph.node_weight_mut(update.child_index).unwrap();

        let time_delays_per_parent: Vec<usize> = update
            .edge_weights
            .iter()
            .map(|w| w.get_time_step_delay())
            .collect();

        child_node.update_model_and_recalculate(
            update.new_model,
            &parents_extrinsic_data,
            &time_delays_per_parent,
        );

        for (p, w) in update.parent_indices.iter().zip(update.edge_weights) {
            let idx = self.graph.update_edge(*p, update.child_index, w);
            new_idxs.push(idx);
        }

        new_idxs
    }

    fn get_parent_extrinsic_data(&self, parent_indices: &[NodeIndex]) -> Vec<Vec<f32>> {
        parent_indices
            .iter()
            .map(|&i| {
                self.graph
                    .node_weight(i)
                    .unwrap()
                    .get_extrinsic_data()
                    .clone()
            })
            .collect()
    }

    pub fn is_cyclic_directed(&self) -> bool {
        is_cyclic_directed(&self.graph)
    }

    pub fn to_only_observable_nodes(&self) -> CausalGraph {
        let new_graph = self.graph.filter_map(
            |idx, weight| {
                if weight.is_hidden() {
                    None
                } else {
                    Some(weight.to_unknown_node(&format!("node_{}", idx.index())))
                }
            },
            |_idx, _weight| None,
        );
        CausalGraph { graph: new_graph }
    }
}

impl CausalGraph {
    pub fn node_count(&self) -> usize {
        self.graph.node_count()
    }

    pub fn add_node(&mut self, node: RandomVariable) -> NodeIndex {
        self.graph.add_node(node)
    }

    pub fn node_indices(&self) -> NodeIndices {
        self.graph.node_indices()
    }
}

impl Default for CausalGraph {
    fn default() -> Self {
        Self::new_empty()
    }
}
