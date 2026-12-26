use std::time::Instant;

use causal_graph::{
    algorithms::statistical_independence::kci::unconditional_kernel_conditional_independence,
    graph::{
        causal_graph::CausalGraph, graph_config::CausalGraphConfig, random_graph::RandomCausalGraph,
    },
    models::polynomial::Polynomial,
};
use petgraph::graph::NodeIndex;
use rand::{SeedableRng, rngs::StdRng};

fn main() {
    let mut config: CausalGraphConfig<StdRng> = CausalGraphConfig {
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
    let graph = CausalGraph::generate_graph::<_, Polynomial, RandomCausalGraph>(&mut config);
    let dot_string = graph.to_dot();
    std::fs::write("graph.dot", dot_string).unwrap();

    let x_idx = NodeIndex::new(0);

    let x = graph.graph().node_weight(x_idx).unwrap();

    for i in 1..17 {
        let y_idx = NodeIndex::new(i);
        let y = graph.graph().node_weight(y_idx).unwrap();

        let t = Instant::now();

        let (t_ui, p_value) = unconditional_kernel_conditional_independence(
            x.get_extrinsic_data(),
            y.get_extrinsic_data(),
            1000,
            true,
        );

        let duration = Instant::now() - t;
        let result_str = if p_value < 0.05 {
            "ACCEPT independence"
        } else {
            "reject independence"
        };

        let has_edge = if graph.graph().edges_connecting(x_idx, y_idx).count() > 0 {
            "is  connected"
        } else {
            "not connected"
        };

        println!(
            "{has_edge}, {result_str}, {}-{} tui: {:.2} p_value: {:.3} in {}ms",
            x.get_name(),
            y.get_name(),
            t_ui,
            p_value,
            duration.as_millis()
        );
    }
}
