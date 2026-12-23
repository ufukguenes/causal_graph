use std::{collections::HashMap, fmt::Debug};

use petgraph::graph::NodeIndex;
use rand::Rng;

/// Regarding calculation the types are similar
/// 1. Observational and Interventional query are the same, if the set of interventions is empty
/// 2. Interventional and Counterfactual query are the same, if the set of interventions is the same
/// 3. Observational and Counterfactual query are the same, if the set of interventions is empty
///
/// when we (regarding each 2. an 3.) either don't draw new noise for both or we draw fresh noise for both
pub enum QueryType<R: Rng> {
    Observational(R),
    Interventional(Interventions, R),
    Counterfactual(Interventions),
}

#[derive(Clone, Debug, Default)]
/// time step -> intervention value
pub struct Interventions(pub HashMap<NodeIndex, HashMap<usize, f32>>);

pub struct QueryResult {
    /// random variable index, name and the sampled value(s) with burn in and without burn in
    pub variables: HashMap<NodeIndex, QueryValue>,
}

impl Debug for QueryResult {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(f, "QueryResult: ")?;

        let mut result = self.variables.iter().collect::<Vec<_>>();

        result.sort_unstable_by_key(|k| k.0);

        for (id, value) in result {
            write!(f, "idx {}: {} [", id.index(), value.variable_name)?;

            for v in &value.extrinsic_values {
                write!(f, " {:.2}", v)?;
            }
            writeln!(f, " ]")?;
        }

        Ok(())
    }
}

pub struct QueryValue {
    pub variable_name: String,
    pub extrinsic_values: Vec<f32>,
    pub burn_in_values: Vec<f32>,
}
