use crate::{
    graph::{CausalGraph, graph_config::CausalGraphConfig},
    influence::Influence,
    models::model_trait::Model,
    random_variables::RandomVariable,
};
use petgraph::graph::NodeIndex;
use rand::RngExt;

pub(crate) trait GenerateGraph<R: RngExt> {
    fn new_initial_node<M: Model>(name: &str, config: &mut CausalGraphConfig<R>) -> RandomVariable;
    fn new_combined_node<M: Model>(
        name: &str,
        parents: &[(NodeIndex, &RandomVariable)],
        config: &mut CausalGraphConfig<R>,
    ) -> (RandomVariable, Vec<(NodeIndex, Influence)>);
    fn new_hidden_confounder_node<M: Model>(
        name: &str,
        config: &mut CausalGraphConfig<R>,
    ) -> RandomVariable;
    fn sample_random_parents<'a>(
        graph: &'a CausalGraph,
        config: &mut CausalGraphConfig<R>,
    ) -> Vec<(NodeIndex, &'a RandomVariable)>;
}

pub enum NodeTypes<InitialNode: Model, HiddenNode: Model, CombinedNode: Model> {
    Initial(InitialNode),
    Hidden(HiddenNode),
    Combined(CombinedNode),
}
