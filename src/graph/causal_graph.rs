use std::collections::HashMap;

use crate::{
    graph::{
        graph_config::CausalGraphConfig,
        graph_trait::GenerateGraph,
        queries::{Interventions, QueryResult, QueryType, QueryValue},
    },
    influence::Influence,
    models::{
        model_trait::{Model, RandomModel},
        scaler::ScaledModel,
    },
    random_variables::RandomVariable,
};
use petgraph::{
    Direction, Graph,
    algo::is_cyclic_directed,
    dot::Dot,
    graph::{DiGraph, EdgeIndex, NodeIndex},
    visit::EdgeRef,
};
use rand::{Rng, RngExt};

pub struct ParentUpdate {
    pub parent_indices: Vec<NodeIndex>,
    pub edge_weights: Vec<Influence>,
    pub child_index: NodeIndex,
    pub new_model: ScaledModel,
}

impl ParentUpdate {
    pub fn validate(&self) -> bool {
        !(!self.parent_indices.is_sorted()
            || self.parent_indices.len() != self.edge_weights.len()
            || self.parent_indices.len() != self.new_model.get_input_dim())
    }
}

#[derive(Debug, Clone)]
pub struct CausalGraph {
    graph: DiGraph<RandomVariable, Influence>,
}

impl CausalGraph {
    pub fn new_empty() -> Self {
        CausalGraph {
            graph: Graph::new(),
        }
    }

    pub fn generate_graph<R: RngExt, CombinedModel: RandomModel, G: GenerateGraph<R>>(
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
            let node_indices: Vec<_> = graph.graph().node_indices().collect();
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

    /// deletes all edges incoming to the child and adds the new edges in the update
    pub fn update_parents(&mut self, update: ParentUpdate) -> Vec<EdgeIndex> {
        // todo should these delete old parent edges?

        assert!(update.validate(), "update not valid");

        let mut new_idxs = Vec::default();

        let parents_extrinsic_data: Vec<_> = self.get_parent_values(&update.parent_indices);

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

        let old_edges = self
            .graph
            .edges_directed(update.child_index, Direction::Incoming)
            .map(|e| e.id())
            .collect::<Vec<_>>();

        self.remove_edges_stable(&old_edges);

        for (p, w) in update.parent_indices.iter().zip(update.edge_weights) {
            let idx = self.graph.update_edge(*p, update.child_index, w);
            new_idxs.push(idx);
        }

        new_idxs
    }

    fn get_parent_values(&self, parent_indices: &[NodeIndex]) -> Vec<Vec<f32>> {
        parent_indices
            .iter()
            .map(|&i| self.graph[i].get_burn_in_and_extrinsic_data().to_vec())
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

    fn re_evaluate_recursive<R: Rng>(
        &self,
        node_idx: NodeIndex,
        interventions: &Interventions,
        resample_root_nodes_from_rng: &mut Option<&mut R>,
        cache: &mut QueryResult,
    ) {
        let node_weight = self.graph.node_weight(node_idx).unwrap();

        let cache_val = cache.variables.get(&node_idx);

        if cache_val.is_none() {
            let parent_indices = self
                .graph
                .neighbors_directed(node_idx, Direction::Incoming)
                .collect::<Vec<_>>();

            let mut updated_extrinsics = if parent_indices.is_empty() {
                match resample_root_nodes_from_rng {
                    Some(rng) => {
                        let num_samples = node_weight.total_samples();
                        node_weight
                            .sample_from_distribution(num_samples, *rng)
                            .unwrap()
                    }
                    None => node_weight.get_burn_in_and_extrinsic_data().to_vec(),
                }
            } else {
                let mut parent_extrinsics = Vec::default();
                for parent_idx in &parent_indices {
                    self.re_evaluate_recursive(
                        *parent_idx,
                        interventions,
                        resample_root_nodes_from_rng,
                        cache,
                    );
                    let query_value = cache.variables.get(parent_idx).unwrap();

                    let mut extrinsics_with_burn_in = Vec::default();
                    extrinsics_with_burn_in.append(&mut query_value.burn_in_values.clone());
                    extrinsics_with_burn_in.append(&mut query_value.extrinsic_values.clone());

                    parent_extrinsics.push(extrinsics_with_burn_in);
                }

                let mut time_delays_per_parent = Vec::default();
                for p in parent_indices {
                    let e = self.get_edge_checked(p, node_idx);
                    time_delays_per_parent.push(e.get_time_step_delay());
                }

                node_weight.calculate_extrinsic_data(&parent_extrinsics, &time_delays_per_parent)
            };

            let interventions_for_this_node = interventions.0.get(&node_idx);
            if let Some(inter) = interventions_for_this_node {
                println!("{:?}", inter);
                for (time_step, new_value) in inter.iter() {
                    updated_extrinsics[*time_step + node_weight.number_of_burn_in_samples()] =
                        *new_value;
                }
            };

            let extrinsic_values =
                updated_extrinsics[node_weight.number_of_burn_in_samples()..].to_vec();
            let burn_in_values =
                updated_extrinsics[..node_weight.number_of_burn_in_samples()].to_vec();
            let query_value = QueryValue {
                variable_name: node_weight.get_name().to_string(),
                extrinsic_values,
                burn_in_values,
            };

            cache.variables.insert(node_idx, query_value);
        }
    }

    // todo: maybe for the queries i dont want to return a scalar but a list of random variables from which the user can sample form themselves

    pub fn run_query<R: Rng>(&self, query: &mut QueryType<R>) -> QueryResult {
        let mut result = QueryResult {
            variables: HashMap::default(),
        };

        let (interventions, mut rng): (&Interventions, Option<&mut R>) = match query {
            QueryType::Observational(rng) => (&Interventions::default(), Some(rng)),
            QueryType::Interventional(interventions, rng) => (interventions, Some(rng)),

            QueryType::Counterfactual(interventions) => (interventions, None),
        };

        for node_idx in self.graph.node_indices() {
            self.re_evaluate_recursive::<R>(node_idx, interventions, &mut rng, &mut result);
        }

        result
    }

    fn get_edge_checked(&self, parent: NodeIndex, child: NodeIndex) -> &Influence {
        let e = self
            .graph
            .edges_connecting(parent, child)
            .collect::<Vec<_>>();
        assert!(
            e.len() == 1,
            "num edges {}, there should be at leas one edge because there was a parent, and there should not me more than one edge as I don't allow duplicates but.",
            e.len()
        );
        e[0].weight()
    }
}

impl CausalGraph {
    pub fn graph(&self) -> &DiGraph<RandomVariable, Influence> {
        &self.graph
    }

    pub fn add_node(&mut self, node: RandomVariable) -> NodeIndex {
        self.graph.add_node(node)
    }

    pub fn remove_edges_stable(&mut self, edge_idxs: &[EdgeIndex]) {
        for e in edge_idxs {
            let (a, b) = self.graph.edge_endpoints(*e).unwrap();
            let remove_idx = self.graph.find_edge(a, b).unwrap();
            self.graph.remove_edge(remove_idx);
        }
    }
}

impl Default for CausalGraph {
    fn default() -> Self {
        Self::new_empty()
    }
}
