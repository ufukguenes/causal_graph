pub mod algorithms;
pub mod graph;
pub mod influence;
pub mod models;
pub mod random_variables;

#[cfg(test)]
mod tests {
    use crate::{
        algorithms::statistical_independence::kci::{
            DistributionType, unconditional_kernel_conditional_independence,
        },
        graph::{
            causal_graph::CausalGraph,
            graph_config::CausalGraphConfig,
            queries::{Interventions, QueryType},
            random_graph::RandomCausalGraph,
        },
        models::polynomial::Polynomial,
    };
    use petgraph::graph::NodeIndex;
    use rand::{SeedableRng, rngs::StdRng};
    use std::{collections::HashMap, sync::LazyLock};

    static GRAPH: LazyLock<CausalGraph> = LazyLock::new(test_graph);

    fn test_graph() -> CausalGraph {
        let mut config = CausalGraphConfig {
            number_of_initial_nodes: 5,
            number_of_combined_nodes: 10,
            number_of_hidden_confounders: 2,
            max_number_of_parents: 2,
            time_steps: 1000,
            min_time_delay: 0,
            max_time_delay: 0,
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
        let rng = StdRng::seed_from_u64(42);

        let mut query = QueryType::Observational(rng);

        let result = GRAPH.run_query(&mut query);
        println!("{:?}", result);
        assert!(true)
    }

    #[test]
    fn counterfactual_query() {
        let mut interventions = Interventions::default();
        let mut new_values: HashMap<usize, f32> = HashMap::default();
        new_values.insert(0, 2.0);
        new_values.insert(6, 1.0);
        interventions.0.insert(NodeIndex::new(0), new_values);

        let mut query = QueryType::<StdRng>::Counterfactual(interventions);

        let result = GRAPH.run_query(&mut query);

        //println!("{:?}", result);
        assert!(true)
    }

    #[test]
    fn interventional_query() {
        let rng = StdRng::seed_from_u64(42);

        let mut interventions = Interventions::default();
        let mut new_values: HashMap<usize, f32> = HashMap::default();
        new_values.insert(0, 2.0);
        new_values.insert(6, 1.0);
        interventions.0.insert(NodeIndex::new(0), new_values);

        let mut query = QueryType::<StdRng>::Interventional(interventions, rng);

        let result = GRAPH.run_query(&mut query);

        //println!("{:?}", result);
        assert!(true)
    }

    #[test]
    fn kci_graph() {
        let x = GRAPH.graph().node_weight(NodeIndex::new(0)).unwrap();
        let y = GRAPH.graph().node_weight(NodeIndex::new(1)).unwrap();

        let (t_ui, asymp_t_ui) = unconditional_kernel_conditional_independence(
            x.get_extrinsic_data(),
            y.get_extrinsic_data(),
            DistributionType::Asymptotical { sample_size: 5000 },
            true,
        );

        println!("tui: {} asymp_t_ui: {}", t_ui, asymp_t_ui);
        assert!(true)
    }
}
