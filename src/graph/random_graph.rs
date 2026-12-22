use petgraph::graph::NodeIndex;
use rand::{RngExt, seq::IndexedRandom};
use rand_distr::{Normal, uniform::SampleRange};

use crate::{
    graph::{graph_config::CausalGraphConfig, graph_trait::GenerateGraph},
    influence::Influence,
    models::model_trait::Model,
    random_variables::RandomVariable,
};

pub struct RandomCausalGraph;

// regarding Models:
// todo: (next) all effects are only depended on the a specific time step, maybe we want a window that is adjustable per variable? but we do have time delay for now
// todo: the models (linear and polynomial) and random variables have fixed possible parameters, maybe we want to allow sampling from a customizable range
// todo: (next) i now generalized the models from f(p_1) + f(p_2) ... for parents p_i to f(p_1, p_2, ....), they still only produce scalar output, that need to be changed later.
// todo: should i also add additive noise models? so polynomial(parents) + noise? currently i have polynomial(noise, parents)

// todo: actually i think i should not have the child nodes draw from their own distribution.
//  If i want to express that there is noise in the child i should just add a hidden variable as a parent
// If i remove the distribution form the variables themselves i also need to decide if i want the paths to be:
// Hidden --f_1(Hidden)--> X_1 --f_2(X_1)--> X_2  or Hidden --f_1(Hidden)--> X_1,  Hidden --f'_2(Hidden)--> X_2
// both are the same where f_2(f_1(Hidden)) = f'_2(hidden),  the first forces chaining the models
// maybe allow a switch in the config?
// todo: can i convert my graph to a intervention style graph (causal bayesian networks), currently i have SEM
// todo: should i implement d-separation list? and should i print the markov factorization and should i print the markov equivalence class?

// other
// todo: This is currently DAG, but i maybe also want Non acyclic graphs, add toggle to switch between these two
// todo: regarding DAG, i dont even allow feedback over time like X(t_0)-> Y(t_1) -> X(t_2) i only have X(t_0..t_n) -> Y(t_i..T_N) where i is the delay
// todo: currently it is not guaranteed that hidden nodes get children
// todo: remove asserts and unwraps
impl RandomCausalGraph {
    fn random_node<R: RngExt>(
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
            &mut config.rng,
        )
    }
}

impl<R: RngExt> GenerateGraph<R> for RandomCausalGraph {
    fn new_initial_node(name: &str, config: &mut CausalGraphConfig<R>) -> RandomVariable {
        Self::random_node(name, false, config)
    }

    fn new_combined_node<M: Model>(
        name: &str,
        parents: &[NodeIndex],
        config: &mut CausalGraphConfig<R>,
    ) -> (RandomVariable, Vec<Influence>, M) {
        let time_step_delay = (0..parents.len())
            .map(|_| {
                (config.min_time_delay..=config.max_time_delay)
                    .sample_single(&mut config.rng)
                    .unwrap()
            })
            .map(Influence::new)
            .collect::<Vec<_>>();

        let new_var = Self::random_node(name, false, config);
        let model = M::new_random(&mut config.rng, parents.len() + 1);

        (new_var, time_step_delay, model)
    }

    fn new_hidden_confounder_node(name: &str, config: &mut CausalGraphConfig<R>) -> RandomVariable {
        // todo: do i want something different here
        Self::random_node(name, true, config)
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
