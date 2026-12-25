use crate::{
    graph::graph_config::CausalGraphConfig,
    influence::Influence,
    models::{
        model_trait::{Model, RandomModel},
        scaler::ScaledModel,
    },
    random_variables::RandomVariable,
};
use petgraph::graph::NodeIndex;
use rand::RngExt;

pub trait GenerateGraph<R: RngExt> {
    fn new_initial_node(name: &str, config: &mut CausalGraphConfig<R>) -> RandomVariable;
    fn new_combined_node<M: RandomModel>(
        name: &str,
        parents: &[NodeIndex],
        config: &mut CausalGraphConfig<R>,
    ) -> (RandomVariable, Vec<Influence>, ScaledModel);
    fn new_hidden_confounder_node(name: &str, config: &mut CausalGraphConfig<R>) -> RandomVariable;

    /// Sample parents and return a sorted vec
    fn sample_new_parents(graph: &[NodeIndex], config: &mut CausalGraphConfig<R>)
    -> Vec<NodeIndex>;
}

pub enum NodeTypes<InitialNode: Model, HiddenNode: Model, CombinedNode: Model> {
    Initial(InitialNode),
    Hidden(HiddenNode),
    Combined(CombinedNode),
}
