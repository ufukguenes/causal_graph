pub mod graph;
pub mod influence;
pub mod models;
pub mod random_variables;

#[cfg(test)]
mod tests {
    use rand::{SeedableRng, rngs::StdRng};

    use crate::{
        graph::{graph_config::CausalGraphConfig, random_graph::RandomCausalGraph},
        models::linear::LinearModel,
    };

    #[test]
    fn correct_node_count() {
        let mut config = CausalGraphConfig {
            number_of_initial_nodes: 10,
            number_of_combined_nodes: 10,
            number_of_hidden_confounders: 10,
            max_number_of_parents: 10,
            time_steps: 10,
            rng: StdRng::seed_from_u64(42),
        };
        let graph = RandomCausalGraph::generate_graph::<_, LinearModel, LinearModel, LinearModel>(
            &mut config,
        );

        assert_eq!(30, graph.0.node_count(), "node count is wrong");
    }
}
