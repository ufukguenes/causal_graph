use std::time::Instant;

use causal_graph::{
    algorithms::{
        pc::pc,
        statistical_independence::{
            kci::{
                DistributionType, kernel_conditional_independence,
                unconditional_kernel_conditional_independence,
            },
            utils::normalize,
        },
    },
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

    pc(graph);
    return;

    let x_idx = NodeIndex::new(0);

    let x = graph.graph().node_weight(x_idx).unwrap();
    let norm_x = normalize(x.get_extrinsic_data());

    let mut dependent_idxs = Vec::default();
    let mut independent_idxs = Vec::default();

    for i in 1..17 {
        let y_idx = NodeIndex::new(i);
        let y = graph.graph().node_weight(y_idx).unwrap();

        let t = Instant::now();
        let norm_y = normalize(y.get_extrinsic_data());

        let (t_ui, ui_p_value) = unconditional_kernel_conditional_independence(
            &norm_x,
            &norm_y,
            DistributionType::Asymptotical { sample_size: 5000 },
            true,
        );

        let duration = Instant::now() - t;
        let result_str = if ui_p_value < 0.05 {
            dependent_idxs.push(y_idx);
            "REJECTED independence"
        } else {
            independent_idxs.push(y_idx);
            "accepted independence"
        };

        let has_edge = if graph.graph().edges_connecting(x_idx, y_idx).count() > 0 {
            "is  connected"
        } else {
            "not connected"
        };

        println!(
            "{has_edge}, {result_str}, {}-{} tui: {:.2} p_value: {:.3}  in {}ms",
            x.get_name(),
            y.get_name(),
            t_ui,
            ui_p_value,
            duration.as_millis()
        );
    }

    println!();
    println!(" test conditional dependent ");
    test_conditional(&graph, x.get_name(), &norm_x, dependent_idxs);

    println!();
    println!(" test conditional independent ");
    test_conditional(&graph, x.get_name(), &norm_x, independent_idxs);
}

fn test_conditional(graph: &CausalGraph, x_name: &str, norm_x: &[f32], idx_vec: Vec<NodeIndex>) {
    for i in 0..idx_vec.len() {
        for k in (i + 1)..idx_vec.len() {
            let a = graph.graph().node_weight(idx_vec[i]).unwrap();
            let b = graph.graph().node_weight(idx_vec[k]).unwrap();
            let t = Instant::now();

            let norm_a = normalize(a.get_extrinsic_data());
            let norm_b = normalize(b.get_extrinsic_data());

            let (t_ci, ci_p_value) = kernel_conditional_independence(
                &norm_a,
                &norm_b,
                &[norm_x],
                DistributionType::Asymptotical { sample_size: 5000 },
                true,
            );

            let duration = Instant::now() - t;
            let result_str = if ci_p_value < 0.05 {
                "REJECTED independence"
            } else {
                "accepted independence"
            };

            println!(
                "{result_str}: {} -- {} | {} : tci: {:.2} p_value: {:.3}  in {}ms",
                a.get_name(),
                b.get_name(),
                x_name,
                t_ci,
                ci_p_value,
                duration.as_millis()
            );
        }
    }
}
