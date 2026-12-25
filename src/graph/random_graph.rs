use petgraph::graph::NodeIndex;
use rand::{RngExt, seq::IndexedRandom};
use rand_distr::{Normal, uniform::SampleRange};

use crate::{
    graph::{graph_config::CausalGraphConfig, graph_trait::GenerateGraph},
    influence::Influence,
    models::{model_trait::RandomModel, scaler::ScaledModel},
    random_variables::RandomVariable,
};

pub struct RandomCausalGraph;

// regarding time
// todo: (next) all effects are only depended on the a specific time step, maybe we want a window that is adjustable per variable? but we do have time delay for now
// todo: regarding DAG, i dont even allow feedback over time like X(t_0)-> Y(t_1) -> X(t_2) i only have X(t_0..t_n) -> Y(t_i..T_N) where i is the delay
// todo: instead of having time within each node, would it be easier to create a new node for each time step (loop unrolling)
// and generate the graph with edges like t_1-> (t_2, t_3 ... t_n), t_2-> (t_3, t_4 ... t_n)
// that adds a lot of nodes and edges, which would make causal discovery way more expensive
// but it also would have way less assumptions about the the structure of the node

// regarding Models:
// todo: the models (linear and polynomial) and random variables have fixed possible parameters, maybe we want to allow sampling from a customizable range
// todo: (next) i now generalized the models from f(p_1) + f(p_2) ... for parents p_i to f(p_1, p_2, ....), they still only produce scalar output, that need to be changed later.
//      (update, I actually dont think i need to do this, as i always sample from probability distributions that return scalar,
//       if i want non scalar values i can express that by having multiple nodes in the graph)
// todo: should i also add additive noise models? so polynomial(parents) + noise? currently i have polynomial(noise, parents)

// other
// todo: This is currently DAG, but i maybe also want Non acyclic graphs, add toggle to switch between these two
// todo: currently it is not guaranteed that hidden nodes get children
// todo: remove asserts and unwraps
// todo: should i implement d-separation? and should i print the markov factorization and should i print the markov equivalence class?

impl RandomCausalGraph {
    fn random_root_node<R: RngExt>(
        name: &str,
        is_hidden: bool,
        config: &mut CausalGraphConfig<R>,
    ) -> RandomVariable {
        let mean = (-10.0..10.0).sample_single(&mut config.rng).unwrap();
        let std_dev = (0.1..5.0).sample_single(&mut config.rng).unwrap();
        let distr = Normal::new(mean, std_dev).unwrap(); // todo: should i sometimes set this to None, to have some child nodes deterministic? be careful so root nodes are not just 0.0 all the time
        RandomVariable::new_from_distribution(
            name,
            is_hidden,
            distr,
            config.time_steps,
            config.number_of_burn_in_samples,
            &mut config.rng,
        )
    }
}

impl<R: RngExt> GenerateGraph<R> for RandomCausalGraph {
    fn new_initial_node(name: &str, config: &mut CausalGraphConfig<R>) -> RandomVariable {
        Self::random_root_node(name, false, config)
    }

    fn new_combined_node<M: RandomModel>(
        name: &str,
        parents: &[NodeIndex],
        config: &mut CausalGraphConfig<R>,
    ) -> (RandomVariable, Vec<Influence>, ScaledModel) {
        let time_step_delay = (0..parents.len())
            .map(|_| {
                (config.min_time_delay..=config.max_time_delay)
                    .sample_single(&mut config.rng)
                    .unwrap()
            })
            .map(Influence::new)
            .collect::<Vec<_>>();

        let mean = (-10.0..10.0).sample_single(&mut config.rng).unwrap();
        let std_dev = (0.1..5.0).sample_single(&mut config.rng).unwrap();

        let model = M::new_random(&mut config.rng, parents.len());

        let scaled_model = ScaledModel::new(model, mean, std_dev);

        let new_var = RandomVariable::new_with_future_model(
            name,
            false,
            config.time_steps,
            config.number_of_burn_in_samples,
        );

        (new_var, time_step_delay, scaled_model)
    }

    fn new_hidden_confounder_node(name: &str, config: &mut CausalGraphConfig<R>) -> RandomVariable {
        // todo: do i want something different here
        Self::random_root_node(name, true, config)
    }

    fn sample_new_parents(
        node_idxs: &[NodeIndex],
        config: &mut CausalGraphConfig<R>,
    ) -> Vec<NodeIndex> {
        let num_parents = config.rng.random_range(1..=config.max_number_of_parents);
        let mut sampled: Vec<NodeIndex> = node_idxs
            .sample(&mut config.rng, num_parents)
            .copied()
            .collect();
        sampled.sort();
        sampled
    }
}
