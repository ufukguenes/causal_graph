use std::{collections::HashMap, fmt::Debug};

use rand::{Rng, distr::Distribution};
use rand_distr::Normal;

use crate::models::model_trait::{Model, Scaler};

// todo: (next) add intervention and then recalculate,
// be careful that when adding intervention we don't mess with the original intrinsic data, so that on copy the original data is copied, or just copy the intervened data?
// also be careful because rescaling will hide the intervention because i currently recalculate by shifting the mean and std back to the original
// but once the graph is finished and i do an intervention, i dont want to rescale anymore
// for interventions just add a new vector with the new values, which are then preferred over the rescaled extrinsic data
// todo: (next) maybe instead of only i.i.d. also get Auto-regressive models to generate data?
// todo: currently i only support normal distribution, because i didnt want to make it generic

// todo: (next) should i change time_delay behavior? instead of using 0 for the parents, should i wait until all parents have reached their delay and only then start calculating? If i use 0 i assume that for the corresponding parent that the sample drawn at that value happens to be zero i.e. 0 = x ~ P(X) but that does not need to be

/// If the variable is a root node we draw N samples X ~ P_X, where X is the extrinsic data, its always the exogenous data, if its observable depends on if the node is hidden or not
/// If the variable is a child of other nodes we draw noise U_X ~ P_U but the extrinsic data is then a function f(U_X, pa_X) with pa_X the extrinsic data from the parents of X
/// so the child always has non-observable intrinsic data (the exogenous variable) which is never its own node in the graph, but the observable/ endogenous/ extrinsic data is something else
/// we then draw N samples X ~ P(U_X, pa_X) pa_X being the hidden and observable parents
/// as we have SEMs we then calculate the extrinsic values by defining x:= f(P(U_X, pa_X)) and inserting the intrinsic noise and the extrinsic values of the parent
pub struct RandomVariable {
    name: String,
    intrinsic_data: Vec<f32>,
    mean: f32,
    std_dev: f32,
    // only reuse on observational data, do not use for intervention or counterfactual
    extrinsic_data: Vec<f32>,
    is_hidden: bool,
    // takes the intrinsic data, and the data of the parents to generate the output (if parents change this needs to change as well)
    model: Option<Box<dyn Model>>,
    distribution: Normal<f32>,
    num_samples: usize,
    num_burn_in_samples: usize,
    interventions: Interventions,
}

impl RandomVariable {
    pub fn new_from_distribution<R: Rng>(
        name: &str,
        is_hidden: bool,
        distribution: Normal<f32>,
        num_samples: usize,
        num_burn_in_samples: usize,
        rng: &mut R,
    ) -> Self {
        let intrinsic_data: Vec<f32> = distribution
            .sample_iter(rng)
            .take(num_burn_in_samples + num_samples)
            .collect();

        let (mean, std_dev) = Scaler::calculate_mean_std_dev(&intrinsic_data);

        RandomVariable {
            name: name.to_string(),
            intrinsic_data: intrinsic_data.clone(),
            mean,
            std_dev,
            extrinsic_data: intrinsic_data,
            is_hidden,
            model: None,
            distribution,
            num_samples,
            num_burn_in_samples,
            interventions: Interventions::default(),
        }
    }

    pub fn get_name(&self) -> &str {
        &self.name
    }

    pub fn is_hidden(&self) -> bool {
        self.is_hidden
    }

    /// assumes parents are always provided in the same order
    /// normalizes and rescales the extrinsic data to have the same mean and std_dev as the intrinsic_data
    /// and updates the models scaler to match
    pub fn update_model_and_recalculate<M: Model>(
        &mut self,
        new_model: M,
        parents_extrinsic_and_burn_in: &[Vec<f32>],
        time_delays_per_parent: &[usize],
    ) {
        assert!(
            self.check_parent_size(parents_extrinsic_and_burn_in),
            "parents do not have the same extrinsic length"
        );

        self.model = Some(Box::new(new_model));
        self.extrinsic_data =
            self.calculate_extrinsic_data(parents_extrinsic_and_burn_in, time_delays_per_parent);

        let new_scaler = Scaler::new_from_data(&self.extrinsic_data, self.mean, self.std_dev);

        // todo: when using auto regressive i need to recalculate extrinsics again completely after setting the scaler
        for x in &mut self.extrinsic_data {
            *x = new_scaler.scale(*x);
        }
        self.model.as_mut().unwrap().set_scaler(new_scaler);
    }

    /// assumes parents are always provided in the same order
    pub fn sample<R: Rng>(&self, parents: &[f32], rng: &mut R) -> f32
    where
        Self: Sized,
    {
        let intrinsic_sample = self.distribution.sample(rng);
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

    pub fn set_interventions(&mut self, interventions: Interventions) {
        self.interventions = interventions;
    }

    pub fn clear_interventions(&mut self) {
        self.set_interventions(Interventions::default());
    }

    /// assumes parents are always provided in the same order
    pub fn calculate_extrinsic_data(
        &self,
        parents_extrinsic: &[Vec<f32>],
        time_delays_per_parent: &[usize],
    ) -> Vec<f32> {
        // todo should i just add the intrinsic data? if i don't want it, i can always set it to 0 ?

        // todo is it correct that when i use this for interventions, i dont use the intervened value if the delay is not yet passed
        let mut extrinsic_data: Vec<f32> = Vec::default();
        for t in 0..self.total_samples() {
            let mut input: Vec<f32> = Vec::default();
            for (i, p) in parents_extrinsic.iter().enumerate() {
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
        extrinsic_data
    }

    pub fn get_extrinsic_data(&self) -> &[f32] {
        &self.extrinsic_data[self.num_burn_in_samples..]
    }

    pub fn get_intervention_extrinsic_data(&self) -> Vec<f32> {
        let mut updated_extrinsics = Vec::default();

        for (time_step, value) in self.get_extrinsic_data().iter().enumerate() {
            let inter = self.interventions.0.get(&time_step);
            let new_value = match inter {
                Some(v) => *v,
                None => *value,
            };

            updated_extrinsics.push(new_value);
        }

        updated_extrinsics
    }

    pub(crate) fn get_burn_in_and_extrinsic_data(&self) -> &[f32] {
        &self.extrinsic_data
    }

    fn check_parent_size(&self, parents: &[Vec<f32>]) -> bool {
        for p in parents {
            if p.len() != self.total_samples() {
                return false;
            }
        }
        true
    }

    fn total_samples(&self) -> usize {
        self.num_burn_in_samples + self.num_samples
    }

    /// this sets the model to None
    pub fn to_unknown_node(&self, new_name: &str) -> RandomVariable {
        RandomVariable {
            name: new_name.to_string(),
            intrinsic_data: self.intrinsic_data.clone(),
            mean: self.mean,
            std_dev: self.std_dev,
            extrinsic_data: self.extrinsic_data.clone(),
            is_hidden: self.is_hidden,
            model: None,
            distribution: self.distribution,
            num_samples: self.num_samples,
            num_burn_in_samples: self.num_burn_in_samples,
            interventions: self.interventions.clone(),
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

#[derive(Clone, Debug, Default)]
/// time step -> intervention value
pub struct Interventions(pub HashMap<usize, f32>);
