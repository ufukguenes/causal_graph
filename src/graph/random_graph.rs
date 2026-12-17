use petgraph::graph::NodeIndex;
use rand::{RngExt, seq::IndexedRandom};
use rand_distr::{Normal, uniform::SampleRange};

use crate::{
    graph::{CausalGraph, graph_config::CausalGraphConfig, graph_trait::GenerateGraph},
    influence::Influence,
    models::model_trait::Model,
    random_variables::RandomVariable,
};

pub struct RandomCausalGraph;

// regarding Models:
// todo: all effects are only depended on the a specific time step, maybe we want a window that is adjustable per variable? but we do have time delay for now
// todo: the values grow rapidly with later children, its easy to rank nodes based on how large the numbers get. maybe rescale/ standardize each nodes value? but i also want to make sure a method applied on the graph must handle normalization itself
// todo: the models (linear and polynomial) and random variables have fixed possible parameters, maybe we want to allow sampling from a customizable range
// todo: i now generalized the models from f(p_1) + f(p_2) ... for parents p_i to f(p_1, p_2, ....), they still only produce scalar output, that need to be changed later.
// todo: should i also add additive noise models? so polynomial(parents) + noise? currently i have polynomial(noise, parents)

// other
// todo: This is currently DAG, but i maybe also want Non acyclic graphs, add toggle to switch between these two
// todo: currently it is not guaranteed that hidden nodes get children
// todo: child variables with time_delay have 0 values at the beginning, so maybe we need intrinsic data drawn from a distribution, or we remove those values?
// todo: add hidden_flag to nodes, and provide a export for other applications that only gets observable nodes + edges and one for only observable nodes (which removes all knowledge about the graph structure and also the models used to predict)
impl RandomCausalGraph {
    pub fn generate_graph<R: RngExt, CombinedModel: Model>(
        config: &mut CausalGraphConfig<R>,
    ) -> CausalGraph {
        config.validate().unwrap();

        let mut graph = CausalGraph::new();

        for i in 0..config.number_of_initial_nodes {
            let new_node = RandomCausalGraph::new_initial_node(&format!("initial_{}", i), config);
            let _index = graph.0.add_node(new_node);
        }

        // todo should i remove hidden confounders (and its edges) from the graph after i created the combined nodes?
        for i in 0..config.number_of_hidden_confounders {
            let new_node =
                RandomCausalGraph::new_hidden_confounder_node(&format!("hidden_{}", i), config);
            let _index = graph.0.add_node(new_node);
        }

        for i in 0..config.number_of_combined_nodes {
            let node_indices: Vec<_> = graph.0.node_indices().collect();
            let parents = Self::sample_random_parents(&node_indices, config);

            let parents_with_weights: Vec<_> = parents
                .iter()
                .map(|i| (i, graph.0.node_weight(*i).unwrap()))
                .collect();

            let (new_node, new_edges) = Self::new_combined_node::<CombinedModel>(
                &format!("combined_{}", i),
                &parents_with_weights,
                config,
            );
            let new_idx = graph.0.add_node(new_node);

            for (parent_idx, e) in new_edges {
                let _index = graph.0.add_edge(parent_idx, new_idx, e);
            }
        }

        graph
    }

    fn random_node<R: RngExt>(name: &str, config: &mut CausalGraphConfig<R>) -> RandomVariable {
        let mean = (-10.0..10.0).sample_single(&mut config.rng).unwrap();
        let std_dev = (0.1..5.0).sample_single(&mut config.rng).unwrap();
        let distr = Normal::new(mean, std_dev).unwrap();
        RandomVariable::new_from_distribution(name, distr, config.time_steps, &mut config.rng)
    }
}

impl<R: RngExt> GenerateGraph<R> for RandomCausalGraph {
    fn new_initial_node(name: &str, config: &mut CausalGraphConfig<R>) -> RandomVariable {
        Self::random_node(name, config)
    }

    fn new_combined_node<M: Model>(
        name: &str,
        parents: &[(&NodeIndex, &RandomVariable)],
        config: &mut CausalGraphConfig<R>,
    ) -> (RandomVariable, Vec<(NodeIndex, Influence)>) {
        let time_step_delay = (0..parents.len())
            .map(|_| {
                (config.min_time_delay..=config.max_time_delay)
                    .sample_single(&mut config.rng)
                    .unwrap()
            })
            .collect::<Vec<_>>();

        let parent_extrinsic_data: Vec<&Vec<f32>> =
            parents.iter().map(|p| p.1.get_extrinsic_data()).collect();

        let mut new_var = Self::random_node(name, config);
        let model = M::new_random(&mut config.rng, parents.len() + 1);

        new_var.update_model_and_recalculate_extrinsic_data(
            model,
            &parent_extrinsic_data,
            &time_step_delay,
        );

        let mut edges_from_parents = Vec::default();
        for (i, _) in parents.iter().enumerate() {
            let edge = Influence::new(time_step_delay[i]);
            edges_from_parents.push((*parents[i].0, edge));
        }

        (new_var, edges_from_parents)
    }

    fn new_hidden_confounder_node(name: &str, config: &mut CausalGraphConfig<R>) -> RandomVariable {
        // todo: do i want something different here
        Self::random_node(name, config)
    }

    fn sample_random_parents(
        node_idxs: &[NodeIndex],
        config: &mut CausalGraphConfig<R>,
    ) -> Vec<NodeIndex> {
        let num_parents = config.rng.random_range(1..=config.max_number_of_parents);

        node_idxs
            .sample(&mut config.rng, num_parents)
            .copied()
            .collect()
    }
}
