use petgraph::graph::NodeIndex;
use rand::{RngExt, seq::SliceRandom};

use crate::{
    graph::{CausalGraph, graph_config::CausalGraphConfig, graph_trait::GenerateGraph},
    influence::Influence,
    models::model_trait::Model,
    random_variables::RandomVariable,
};

pub struct RandomCausalGraph;

// todo: This is currently DAG, but i maybe also want Non acyclic graphs, add toggle to switch between these two
// todo: root nodes are all trends over time, this makes nodes highly correlated (time is effectively a hidden confounder of all nodes)
// todo: each parent adds noise to the child, so the later children have larger noise
// todo: the models (linear and polynomial) have fixed possible parameters, maybe we want to allow sampling from a customizable range
// todo: random polynomials might produce NaN and inf. x < 0 with fractional exponent -> NaN, x = 0 with exponent < 0
// todo: the values grow rapidly with later children, its easy to rank nodes based on how large the numbers get. maybe rescale/ standardize each nodes value? but i also want to make sure a method applied on the graph must handle normalization itself
// todo: currently it is not guaranteed that hidden nodes get children
// todo all effects are only depended on the current time step, maybe we want a window that is adjustable per variable?
impl RandomCausalGraph {
    pub fn generate_graph<
        R: RngExt,
        InitialModel: Model,
        HiddenModel: Model,
        CombinedModel: Model,
    >(
        config: &mut CausalGraphConfig<R>,
    ) -> CausalGraph {
        let mut graph = CausalGraph::new();

        for i in 0..config.number_of_initial_nodes {
            let new_node = RandomCausalGraph::new_initial_node::<InitialModel>(
                &format!("initial_{}", i),
                config,
            );
            let _index = graph.0.add_node(new_node);
        }

        // todo should i remove hidden confounders (and its edges) from the graph after i created the combined nodes?
        for i in 0..config.number_of_hidden_confounders {
            let new_node = RandomCausalGraph::new_hidden_confounder_node::<HiddenModel>(
                &format!("hidden_{}", i),
                config,
            );
            let _index = graph.0.add_node(new_node);
        }

        for i in 0..config.number_of_combined_nodes {
            let parents = Self::sample_random_parents(&graph, config);

            let (new_node, new_edges) = Self::new_combined_node::<CombinedModel>(
                &format!("combined_{}", i),
                &parents,
                config,
            );
            let new_idx = graph.0.add_node(new_node);

            for (parent_idx, e) in new_edges {
                let _index = graph.0.add_edge(parent_idx, new_idx, e);
            }
        }

        graph
    }
}

impl<R: RngExt> GenerateGraph<R> for RandomCausalGraph {
    fn new_initial_node<M: Model>(name: &str, config: &mut CausalGraphConfig<R>) -> RandomVariable {
        let model = M::new_random(&mut config.rng);
        let data = (0..config.time_steps)
            .map(|x| model.apply(x as f32))
            .collect();

        RandomVariable::new(name, data)
    }

    fn new_combined_node<M: Model>(
        name: &str,
        parents: &[(NodeIndex, &RandomVariable)],
        config: &mut CausalGraphConfig<R>,
    ) -> (RandomVariable, Vec<(NodeIndex, Influence)>) {
        // todo currently this is a linear combination of other models, make more general

        let models = (0..parents.len())
            .map(|_| M::new_random(&mut config.rng))
            .collect::<Vec<_>>();

        let mut data = Vec::default();

        for t in 0..config.time_steps {
            let mut value = 0.0;
            for (i, p) in parents.iter().enumerate() {
                value += models[i].apply(p.1.get_data()[t]);
            }
            data.push(value);
        }

        let mut edges_from_parents = Vec::default();
        for (i, _m) in models.iter().enumerate() {
            let edge = Influence {}; // todo populate
            edges_from_parents.push((parents[i].0, edge));
        }

        (RandomVariable::new(name, data), edges_from_parents)
    }

    fn new_hidden_confounder_node<M: Model>(
        name: &str,
        config: &mut CausalGraphConfig<R>,
    ) -> RandomVariable {
        // todo: do i want something different here
        Self::new_initial_node::<M>(name, config)
    }

    fn sample_random_parents<'a>(
        graph: &'a CausalGraph,
        config: &mut CausalGraphConfig<R>,
    ) -> Vec<(NodeIndex, &'a RandomVariable)> {
        let mut parents = Vec::default();
        let num_parents = config.rng.random_range(1..=config.max_number_of_parents);

        let mut idxs = (0..graph.0.node_count()).collect::<Vec<usize>>();
        idxs.shuffle(&mut config.rng);

        let parent_idxs = idxs.iter().take(num_parents);

        for i in parent_idxs {
            let p = graph.0.node_weight(NodeIndex::new(*i)).unwrap();
            parents.push((NodeIndex::new(*i), p));
        }

        parents
    }
}
