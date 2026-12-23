pub mod graph_config;
pub mod graph_trait;
pub mod random_graph;

use std::{collections::HashMap, fmt::Debug};

use crate::{
    graph::{graph_config::CausalGraphConfig, graph_trait::GenerateGraph},
    influence::Influence,
    models::model_trait::Model,
    random_variables::RandomVariable,
};
use petgraph::{
    Direction, Graph,
    algo::is_cyclic_directed,
    dot::Dot,
    graph::{DiGraph, EdgeIndex, NodeIndex},
};
use rand::{Rng, RngExt, rngs::StdRng};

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

#[derive(Clone, Debug, Default)]
/// time step -> intervention value
pub struct Interventions(pub HashMap<NodeIndex, HashMap<usize, f32>>);

pub struct QueryResult<T> {
    /// random variable index, name and the sampled value(s) with burn in and without burn in
    variables: HashMap<NodeIndex, QueryValue<T>>,
}

impl Debug for QueryResult<f32> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(f, "QueryResult: ")?;

        let mut result = self.variables.iter().collect::<Vec<_>>();

        result.sort_unstable_by_key(|k| k.0);

        for (id, value) in result {
            writeln!(
                f,
                "idx: {}, {} {:.2}",
                id.index(),
                value.variable_name,
                value.extrinsic_values
            )?;
        }

        Ok(())
    }
}

impl Debug for QueryResult<Vec<f32>> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(f, "QueryResult: ")?;

        let mut result = self.variables.iter().collect::<Vec<_>>();

        result.sort_unstable_by_key(|k| k.0);

        for (id, value) in result {
            write!(f, "idx {}: {} [", id.index(), value.variable_name)?;

            for v in &value.extrinsic_values {
                write!(f, " {:.2}", v)?;
            }
            writeln!(f, " ]")?;
        }

        Ok(())
    }
}

struct QueryValue<T> {
    variable_name: String,
    extrinsic_values: T,
    burn_in_values: Option<T>,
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

    pub fn update_parents<M: Model>(&mut self, update: ParentUpdate<M>) -> Vec<EdgeIndex> {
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

    fn sample_recursive<R: Rng>(
        &self,
        node_idx: NodeIndex,
        time_step: usize,
        rng: &mut R,
        cache: &mut QueryResult<f32>,
    ) {
        let node_weight = self.graph.node_weight(node_idx).unwrap();

        let cache_val = cache.variables.get(&node_idx);

        if cache_val.is_none() {
            let parent_indices = self
                .graph
                .neighbors_directed(node_idx, Direction::Incoming)
                .collect::<Vec<_>>();

            let mut parent_values = Vec::default();
            if !parent_indices.is_empty() {
                for parent_idx in parent_indices {
                    self.sample_recursive(parent_idx, time_step, rng, cache);
                    let query_value = cache.variables.get(&parent_idx).unwrap();
                    parent_values.push(query_value.extrinsic_values);
                }
            }
            let new_sample = node_weight.sample(&parent_values, rng);

            let query_value = QueryValue {
                variable_name: node_weight.get_name().to_string(),
                extrinsic_values: new_sample,
                burn_in_values: None,
            };
            cache.variables.insert(node_idx, query_value);
        }
    }

    fn re_evaluate_recursive<R: Rng>(
        &self,
        node_idx: NodeIndex,
        interventions: &Interventions,
        resample_intrinsics_from: &mut Option<&mut R>,
        cache: &mut QueryResult<Vec<f32>>,
    ) {
        let node_weight = self.graph.node_weight(node_idx).unwrap();

        let cache_val = cache.variables.get(&node_idx);

        if cache_val.is_none() {
            let parent_indices = self
                .graph
                .neighbors_directed(node_idx, Direction::Incoming)
                .collect::<Vec<_>>();

            let mut updated_extrinsics = if parent_indices.is_empty() {
                match resample_intrinsics_from {
                    Some(rng) => {
                        let num_samples = node_weight.total_samples();
                        node_weight.sample_from_intrinsic(num_samples, *rng)
                    }
                    None => node_weight.get_burn_in_and_extrinsic_data().to_vec(),
                }
            } else {
                let mut parent_extrinsics = Vec::default();
                for parent_idx in &parent_indices {
                    self.re_evaluate_recursive(
                        *parent_idx,
                        interventions,
                        resample_intrinsics_from,
                        cache,
                    );
                    let query_value = cache.variables.get(parent_idx).unwrap();

                    let mut extrinsics_with_burn_in = Vec::default();
                    extrinsics_with_burn_in
                        .append(&mut query_value.burn_in_values.as_ref().unwrap().clone());
                    extrinsics_with_burn_in.append(&mut query_value.extrinsic_values.clone());

                    parent_extrinsics.push(extrinsics_with_burn_in);
                }

                let mut time_delays_per_parent = Vec::default();
                for p in parent_indices {
                    let e = self.graph.edges_connecting(p, node_idx).collect::<Vec<_>>();
                    assert!(
                        e.len() == 1,
                        "num edges {}, there should be at leas one edge because there was a parent, and there should not me more than one edge as I don't allow duplicates but.",
                        e.len()
                    );
                    time_delays_per_parent.push(e[0].weight().get_time_step_delay());
                }

                let alternative_intrinsics = resample_intrinsics_from.as_mut().map(|rng| {
                    let num_samples = node_weight.total_samples();
                    node_weight.sample_from_intrinsic(num_samples, rng)
                });

                node_weight.calculate_extrinsic_data(
                    &parent_extrinsics,
                    &time_delays_per_parent,
                    alternative_intrinsics.as_deref(),
                )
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
                Some(updated_extrinsics[..node_weight.number_of_burn_in_samples()].to_vec());
            let query_value = QueryValue {
                variable_name: node_weight.get_name().to_string(),
                extrinsic_values,
                burn_in_values,
            };

            cache.variables.insert(node_idx, query_value);
        }
    }

    // todo: maybe for the queries i dont want to return a scalar but a list of random variables from which the user can sample form themselves

    /// This draws a new random value from all variables in the graph
    /// and than recalculates the extrinsic values
    /// This is basically just drawing a value form the joint distribution over all variables
    /// you can also look at the extrinsic data at time step 't' if you want to keep the same noise
    pub fn observational_query<R: Rng>(&self, time_step: usize, rng: &mut R) -> QueryResult<f32> {
        // todo: generalize to time range?
        // todo: should i even allow to make an observational query at any time step?

        let mut result = QueryResult {
            variables: HashMap::default(),
        };

        for node_idx in self.graph.node_indices() {
            self.sample_recursive(node_idx, time_step, rng, &mut result);
        }

        result
    }

    pub fn interventional_query<R: Rng>(
        &self,
        interventions: Interventions,
        rng: &mut R,
    ) -> QueryResult<Vec<f32>> {
        let mut result = QueryResult {
            variables: HashMap::default(),
        };

        for node_idx in self.graph.node_indices() {
            self.re_evaluate_recursive(node_idx, &interventions, &mut Some(rng), &mut result);
        }

        result
    }

    pub fn counterfactual_query(&self, interventions: Interventions) -> QueryResult<Vec<f32>> {
        let mut result = QueryResult {
            variables: HashMap::default(),
        };

        for node_idx in self.graph.node_indices() {
            self.re_evaluate_recursive::<StdRng>(node_idx, &interventions, &mut None, &mut result);
        }

        result
    }

    /// this will clear previous interventions or counterfactuals
    pub fn clear_queries(&self) {}
}

impl CausalGraph {
    pub fn graph(&self) -> &DiGraph<RandomVariable, Influence> {
        &self.graph
    }

    pub fn add_node(&mut self, node: RandomVariable) -> NodeIndex {
        self.graph.add_node(node)
    }
}

impl Default for CausalGraph {
    fn default() -> Self {
        Self::new_empty()
    }
}
