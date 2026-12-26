use itertools::Itertools;
use petgraph::{Graph, Undirected, dot::Dot};

use crate::{
    algorithms::statistical_independence::{
        kci::{
            DistributionType, kernel_conditional_independence,
            unconditional_kernel_conditional_independence,
        },
        utils::normalize,
    },
    graph::causal_graph::CausalGraph,
};

/// todo: write down assumptions; if graph has edges, should i assume they are required?
pub fn pc(causal_graph: CausalGraph) {
    let mut result_graph: Graph<(&str, Vec<f32>), (), Undirected> = Graph::new_undirected();

    for idx in causal_graph.graph().node_indices() {
        let og_node = causal_graph.graph().node_weight(idx).unwrap();
        result_graph.add_node((og_node.get_name(), normalize(og_node.get_extrinsic_data())));
    }

    for a_idx in result_graph.node_indices() {
        for b_idx in result_graph.node_indices() {
            if a_idx.index() <= b_idx.index() {
                continue;
            }
            result_graph.add_edge(a_idx, b_idx, ());
        }
    }

    for set_size in 0..5 {
        let mut break_early = true;

        println!("checking set size {}", set_size);
        let edges: Vec<_> = result_graph
            .edge_indices()
            .map(|e| result_graph.edge_endpoints(e).unwrap())
            .collect();

        for (a, b) in edges {
            let data_a = result_graph.node_weight(a).unwrap();
            let data_b = result_graph.node_weight(b).unwrap();

            println!("check {} {}", data_a.0, data_b.0);

            let a_neighbors: Vec<_> = result_graph.neighbors(a).filter(|&n| n != b).collect();
            if a_neighbors.len() <= set_size {
                // todo i think this makes it not symmetric?
                continue;
            }

            break_early = false;

            let independent = if set_size == 0 {
                let (_, p_value) = unconditional_kernel_conditional_independence(
                    &data_a.1,
                    &data_b.1,
                    DistributionType::Asymptotical { sample_size: 5000 },
                    true,
                );
                p_value >= 0.05
            } else {
                a_neighbors.iter().combinations(set_size).any(|subset| {
                    let conditioning_variables = subset
                        .iter()
                        .map(|i| result_graph.node_weight(**i).unwrap().1.as_slice())
                        .collect::<Vec<_>>();
                    let (_, p_value) = kernel_conditional_independence(
                        &data_a.1,
                        &data_b.1,
                        conditioning_variables.as_slice(),
                        DistributionType::Asymptotical { sample_size: 5000 },
                        true,
                    );
                    p_value >= 0.05
                })
            };

            if independent {
                let edge = result_graph.find_edge(a, b).unwrap();
                result_graph.remove_edge(edge);
            }
        }
        if break_early {
            break;
        }

        let dot_graph = Dot::with_attr_getters(
            &result_graph,
            &[],
            &|_, _| String::new(),
            &|_, (_, weight)| format!(r#"label = "{}""#, weight.0),
        );
        let dot_string = format!("{:?}", dot_graph);
        std::fs::write("pc_graph.dot", dot_string).unwrap();
    }
}
