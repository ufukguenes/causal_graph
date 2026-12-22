use std::fmt::Debug;

use rand::{Rng, distr::Distribution};
use rand_distr::Normal;

use crate::models::model_trait::Model;

// todo: (next) add intervention and then recalculate,
// be careful that when adding intervention we don't mess with the original intrinsic data, so that on copy the original data is copied, or just copy the intervened data?
// also be careful because rescaling will hide the intervention because i currently recalculate by shifting the mean and std back to the original
// but once the graph is finished and i do an intervention, i dont want to rescale anymore
// for interventions just add a new vector with the new values, which are then preferred over the rescaled extrinsic data
// todo: (next) maybe instead of only i.i.d. also get Auto-regressive models to generate data?
// todo: currently i only support normal distribution, because i didnt want to make it generic

// todo: i removed the rescaling, i have to move that somehow into the model, so that the values dont explode

// todo: (next) should i change time_delay behavior? instead of using 0 for the parents, should i wait until all parents have reached their delay and only then start calculating? If i use 0 i assume that for the corresponding parent that the sample drawn at that value happens to be zero i.e. 0 = x ~ P(X) but that does not need to be

/// If the variable is a root node we draw N samples X ~ P_X, where X is the extrinsic data, its always the exogenous data, if its observable depends on if the node is hidden or not
/// If the variable is a child of other nodes we draw noise U_X ~ P_U but the extrinsic data is then a function f(U_X, pa_X) with pa_X the extrinsic data from the parents of X
/// so the child always has non-observable intrinsic data (the exogenous variable) which is never its own node in the graph, but the observable/ endogenous/ extrinsic data is something else
/// we then draw N samples X ~ P(U_X, pa_X) pa_X being the hidden and observable parents
/// as we have SEMs we then calculate the extrinsic values by defining x:= f(P(U_X, pa_X)) and inserting the intrinsic noise and the extrinsic values of the parent
///
/// if you provide no  distribution from which to sample, the intrinsic values will always be zero
pub struct RandomVariable {
    name: String,
    intrinsic_data: Vec<f32>,
    // only reuse on observational data, do not use for intervention or counterfactual
    extrinsic_data: Vec<f32>,
    is_hidden: bool,
    // takes the intrinsic data, and the data of the parents to generate the output (if parents change this needs to change as well)
    model: Option<Box<dyn Model>>,
    distribution: Option<Normal<f32>>,
}

impl RandomVariable {
    pub fn new_from_distribution<R: Rng>(
        name: &str,
        is_hidden: bool,
        distribution: Option<Normal<f32>>,
        num_samples: usize,
        rng: &mut R,
    ) -> Self {
        let intrinsic_data: Vec<f32> = match &distribution {
            Some(d) => (d).sample_iter(rng).take(num_samples).collect(),
            None => vec![0.0; num_samples],
        };

        RandomVariable {
            name: name.to_string(),
            intrinsic_data: intrinsic_data.clone(),
            extrinsic_data: intrinsic_data,
            is_hidden,
            model: None,
            distribution,
        }
    }

    pub fn get_name(&self) -> &str {
        &self.name
    }

    pub fn is_hidden(&self) -> bool {
        self.is_hidden
    }

    /// assumes parents are always provided in the same order
    pub fn update_model_and_recalculate<M: Model>(
        &mut self,
        new_model: M,
        parents: &Vec<Vec<f32>>,
        time_delays_per_parent: &[usize],
    ) {
        self.update_model(new_model);
        self.recalculate_extrinsic_data(parents, time_delays_per_parent);
    }

    /// assumes parents are always provided in the same order
    pub fn sample<R: Rng>(&self, parents: &[f32], rng: &mut R) -> f32
    where
        Self: Sized,
    {
        let intrinsic_sample = match &self.distribution {
            Some(d) => d.sample(rng),
            None => 0.0,
        };

        self.evaluate(intrinsic_sample, parents)
    }

    pub fn evaluate(&self, intrinsic_sample: f32, parents: &[f32]) -> f32 {
        match &self.model {
            Some(m) => {
                let mut input = vec![intrinsic_sample];
                input.extend_from_slice(parents);
                m.apply(&input)
            }
            None => intrinsic_sample,
        }
    }

    fn update_model<M: Model>(&mut self, new_model: M) {
        self.model = Some(Box::new(new_model));
    }

    /// assumes parents are always provided in the same order
    fn recalculate_extrinsic_data(
        &mut self,
        parents: &Vec<Vec<f32>>,
        time_delays_per_parent: &[usize],
    ) {
        assert!(
            self.check_parent_size(parents),
            "parents do not have the same length"
        );

        // todo should i just add the intrinsic data? if i don't want it, i can always set it to 0 ?
        let mut extrinsic_data: Vec<f32> = Vec::default();
        for t in 0..self.intrinsic_data.len() {
            let mut input: Vec<f32> = Vec::default();
            for (i, p) in parents.iter().enumerate() {
                let delay = time_delays_per_parent[i];
                if t >= delay {
                    input.push(p[t - delay]);
                } else {
                    input.push(0.0);
                }
            }

            let res = self.evaluate(self.intrinsic_data[t], &input);
            extrinsic_data.push(res);
        }
    }

    pub fn get_extrinsic_data(&self) -> &Vec<f32> {
        &self.extrinsic_data
    }

    fn check_parent_size(&self, parents: &Vec<Vec<f32>>) -> bool {
        for p in parents {
            if p.len() != self.intrinsic_data.len() {
                return false;
            }
        }
        true
    }

    /// this sets the model to None, the distribution does not need to be reset, as it is not publicly exposed
    pub fn to_unknown_node(&self, new_name: &str) -> RandomVariable {
        RandomVariable {
            name: new_name.to_string(),
            intrinsic_data: self.intrinsic_data.clone(),
            extrinsic_data: self.extrinsic_data.clone(),
            is_hidden: self.is_hidden,
            model: None,
            distribution: self.distribution,
        }
    }
}

impl Debug for RandomVariable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(f, "{}", self.name)?;
        match &self.model {
            Some(m) => Debug::fmt(m, f),
            None => f.write_str("none"),
        }
    }
}
