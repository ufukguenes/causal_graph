use std::{collections::HashMap, f64::consts::E};

use itertools::Itertools;
use petgraph::{
    Directed, Direction, Graph,
    dot::{Config, Dot},
    graph::NodeIndex,
    visit::EdgeRef,
};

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
    let mut result_graph: Graph<(&str, Vec<f32>), (), Directed> = Graph::new();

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
            result_graph.add_edge(b_idx, a_idx, ());
        }
    }

    let mut seperating_sets = SeparatingSets::default();
    for set_size in 0..5 {
        // todo set to 0.. and hope break early stops at some point
        let mut break_early = true;

        println!("checking set size {}", set_size);
        let edges: Vec<_> = result_graph
            .edge_indices()
            .map(|e| result_graph.edge_endpoints(e).unwrap())
            .collect();

        for (a, b) in edges {
            if !result_graph.contains_edge(a, b) {
                continue;
            }

            let data_a = result_graph.node_weight(a).unwrap();
            let data_b = result_graph.node_weight(b).unwrap();

            let a_neighbors: Vec<_> = result_graph.neighbors(a).filter(|&n| n != b).collect();
            if a_neighbors.len() < set_size {
                // todo i think this makes it not symmetric?
                continue;
            }

            break_early = false;

            let (independent, sep_set) = if set_size == 0 {
                let (_, p_value) = unconditional_kernel_conditional_independence(
                    &data_a.1,
                    &data_b.1,
                    DistributionType::Asymptotical { sample_size: 5000 },
                    true,
                );
                (p_value >= 0.05, Some(Vec::new()))
            } else {
                let mut result = (false, None);
                for subset in a_neighbors.iter().combinations(set_size) {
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

                    if p_value >= 0.05 {
                        result = (true, Some(subset));
                        break;
                    }
                }

                result
            };

            if independent {
                remove_both_edges(&mut result_graph, a, b);

                if let Some(s) = sep_set {
                    seperating_sets.update_set(
                        a,
                        b,
                        s.iter().map(|n| NodeIndex::new(n.index())).collect(),
                    );
                }
            }

            println!("sep size: {}", seperating_sets.values.len())
        }

        to_dot(&result_graph);

        if break_early {
            println!("break early");
            break;
        }
    }

    apply_meek_rules(&mut result_graph, &seperating_sets);

    to_dot(&result_graph);
}

fn to_dot(graph: &Graph<(&str, Vec<f32>), (), Directed>) {
    let dot_graph = Dot::with_attr_getters(
        &graph,
        &[Config::NodeNoLabel, Config::EdgeNoLabel],
        &|_, _| String::new(),
        &|_, (_, weight)| format!(r#"label = "{}""#, weight.0),
    );

    let dot_string = format!("{:?}", dot_graph);
    std::fs::write("pc_graph.dot", dot_string).unwrap();
}

fn remove_both_edges<N, E>(graph: &mut Graph<N, E>, node_a: NodeIndex, node_b: NodeIndex) {
    remove_single_edge(graph, node_a, node_b);
    remove_single_edge(graph, node_b, node_a);
}

fn remove_single_edge<N, E>(graph: &mut Graph<N, E>, node_a: NodeIndex, node_b: NodeIndex) {
    let edge = graph.find_edge(node_a, node_b);
    if let Some(e) = edge {
        graph.remove_edge(e);
    };
}

fn apply_meek_rules<N, E>(graph: &mut Graph<N, E>, separating_sets: &SeparatingSets) -> usize {
    orient_v_structures(graph, separating_sets);
    let mut delete_edges = Vec::default();
    for z_idx in graph.node_indices() {
        let neigh = graph.edges_directed(z_idx, Direction::Incoming);
        let combis = neigh.combinations(2);

        for test_parents in combis {
            let (a_idx, _) = graph.edge_endpoints(test_parents[0].id()).unwrap();
            let (b_idx, _) = graph.edge_endpoints(test_parents[1].id()).unwrap();

            // meek one:
            let is_candidate = graph.edges_connecting(a_idx, b_idx).count() == 0
                && graph.edges_connecting(b_idx, a_idx).count() == 0;

            let z_to_a = has_double_edge(graph, z_idx, a_idx);
            let z_to_b = has_double_edge(graph, z_idx, b_idx);

            if is_candidate {
                if z_to_a && !z_to_b {
                    delete_edges.push((a_idx, z_idx)); // b -> z - a becomes z -> a
                } else if z_to_b && !z_to_a {
                    delete_edges.push((b_idx, z_idx)); // a -> z - b becomes z -> b
                }
            }

            // meek two: Avoid introducing cycles
            if graph.contains_edge(a_idx, b_idx)
                && !graph.contains_edge(b_idx, a_idx)
                && !graph.contains_edge(z_idx, b_idx)
                && z_to_a
            {
                delete_edges.push((z_idx, a_idx));
            } else if graph.contains_edge(b_idx, a_idx)
                && !graph.contains_edge(a_idx, b_idx)
                && !graph.contains_edge(z_idx, a_idx)
                && z_to_b
            {
                delete_edges.push((z_idx, b_idx));
            }
        }

        // meek three: avoid introducing new v-structures indirectly
        let neigh = graph.edges_directed(z_idx, Direction::Incoming);
        let combis = neigh.combinations(3);
    }

    let deleted_count = delete_edges.len();

    for (z, parent) in delete_edges {
        if graph.contains_edge(parent, z) {
            remove_single_edge(graph, z, parent);
        }
    }

    if deleted_count > 0 {
        apply_meek_rules(graph, separating_sets)
    } else {
        0
    }
}

// a -> z <- b
fn orient_v_structures<N, E>(graph: &mut Graph<N, E>, separating_sets: &SeparatingSets) {
    let mut remove_edges = Vec::default();
    for z_idx in graph.node_indices() {
        let neigh = graph.edges_directed(z_idx, Direction::Incoming);
        let combis = neigh.combinations(2);

        for test_parents in combis {
            let (a_idx, _) = graph.edge_endpoints(test_parents[0].id()).unwrap();
            let (b_idx, _) = graph.edge_endpoints(test_parents[1].id()).unwrap();
            let is_candidate = has_double_edge(graph, z_idx, a_idx)
                && has_double_edge(graph, z_idx, b_idx)
                && graph.edges_connecting(a_idx, b_idx).count() == 0
                && graph.edges_connecting(b_idx, a_idx).count() == 0
                && !separating_sets.are_separated_by(a_idx, b_idx, z_idx);

            if is_candidate {
                println!(
                    "{} - {} | {} is candidate",
                    a_idx.index(),
                    b_idx.index(),
                    z_idx.index()
                );
                remove_edges.push((z_idx, a_idx));
                remove_edges.push((z_idx, b_idx));
            }
        }
    }

    for (z, parent) in remove_edges {
        if graph.contains_edge(parent, z) {
            remove_single_edge(&mut *graph, z, parent);
        }
    }
}

fn has_double_edge<N, E>(graph: &Graph<N, E>, a: NodeIndex, b: NodeIndex) -> bool {
    graph.edges_connecting(a, b).count() > 0 && graph.edges_connecting(b, a).count() > 0
}

#[derive(Debug, Default)]
struct SeparatingSets {
    values: HashMap<(NodeIndex, NodeIndex), Vec<Vec<NodeIndex>>>,
}

impl SeparatingSets {
    fn order_idxs(a: NodeIndex, b: NodeIndex) -> (NodeIndex, NodeIndex) {
        if a.index() < b.index() {
            (a, b)
        } else {
            (b, a)
        }
    }

    pub fn update_set(&mut self, a: NodeIndex, b: NodeIndex, set: Vec<NodeIndex>) {
        let nodes_separated = Self::order_idxs(a, b);
        self.values.entry(nodes_separated).or_default().push(set);
    }

    /// a -> z <- b (if this returns false, you can make a v structure)
    pub fn are_separated_by(&self, a: NodeIndex, b: NodeIndex, z: NodeIndex) -> bool {
        let nodes_separated = Self::order_idxs(a, b);
        let sets_option = self.values.get(&nodes_separated);
        match sets_option {
            Some(sets) => {
                for s in sets {
                    if s.contains(&z) {
                        return true;
                    };
                }
                false
            }
            None => false,
        }
    }
}
