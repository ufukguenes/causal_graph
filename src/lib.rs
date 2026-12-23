pub mod graph;
pub mod influence;
pub mod models;
pub mod random_variables;

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use rand::{SeedableRng, rngs::StdRng};

    use crate::{
        graph::{CausalGraph, graph_config::CausalGraphConfig, random_graph::RandomCausalGraph},
        models::polynomial::Polynomial,
    };

    static GRAPH: LazyLock<CausalGraph> = LazyLock::new(test_graph);

    fn test_graph() -> CausalGraph {
        let mut config = CausalGraphConfig {
            number_of_initial_nodes: 5,
            number_of_combined_nodes: 10,
            number_of_hidden_confounders: 2,
            max_number_of_parents: 2,
            time_steps: 10,
            min_time_delay: 1,
            max_time_delay: 5,
            rng: StdRng::seed_from_u64(42),
            number_of_burn_in_samples: 100,
        };
        CausalGraph::generate_graph::<_, Polynomial, RandomCausalGraph>(&mut config)
    }

    #[test]
    fn correct_node_count() {
        assert_eq!(17, GRAPH.graph().node_count(), "node count is wrong");
    }

    #[test]
    fn to_dot_file() {
        let dot_string = GRAPH.to_dot();
        std::fs::write("graph.dot", dot_string).unwrap();
    }

    #[test]
    fn has_no_cycles() {
        assert!(!GRAPH.is_cyclic_directed())
    }

    #[test]
    fn observational_query() {
        let mut rng = StdRng::seed_from_u64(42);
        let result = GRAPH.observational_query(0, &mut rng);

        println!("{:?}", result);
        assert!(true)
    }
}
