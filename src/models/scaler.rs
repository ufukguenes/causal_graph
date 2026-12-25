use crate::models::model_trait::{Model, RandomModel};
use std::fmt::Debug;

#[derive(Debug, Clone)]
struct Scaler {
    mean: f32,
    std_dev: f32,
    shift: f32,
    scaling: f32,
}

impl Scaler {
    fn new(mean: f32, std_dev: f32, shift: f32, scaling: f32) -> Self {
        Scaler {
            mean,
            std_dev,
            shift,
            scaling,
        }
    }

    fn normalize(&self, x: f32) -> f32 {
        (x - self.mean) / self.std_dev
    }

    fn affine_transform(&self, x: f32) -> f32 {
        self.scaling * x + self.shift
    }

    pub fn calculate_mean_std_dev(data: &[f32]) -> (f32, f32) {
        let mean: f32 = data.iter().sum::<f32>() / data.len() as f32;
        let var: f32 =
            data.iter().map(|v: &f32| (v - mean).powf(2.0)).sum::<f32>() / data.len() as f32;
        let std_dev: f32 = var.sqrt().max(1e-8);

        (mean, std_dev)
    }
}

pub struct ScaledModel {
    scaler: Scaler,
    model: Box<dyn Model>,
}

impl ScaledModel {
    pub fn new<M: RandomModel>(model: M, shift: f32, scaling: f32) -> Self {
        let scaler = Scaler::new(0.0, 1.0, shift, scaling);
        Self {
            scaler,
            model: Box::new(model),
        }
    }
    pub fn init_normalizing(&mut self, x: &[f32]) {
        let (mean, std_dev) = Scaler::calculate_mean_std_dev(x);
        self.scaler.mean = mean;
        self.scaler.std_dev = std_dev;
    }

    pub fn scale(&self, x: f32) -> f32 {
        self.scaler.affine_transform(self.scaler.normalize(x))
    }
}

impl Model for ScaledModel {
    fn apply(&self, x: &[f32]) -> f32 {
        let res = self.model.apply(x);
        self.scale(res)
    }

    fn get_input_dim(&self) -> usize {
        self.model.get_input_dim()
    }
}

impl Clone for ScaledModel {
    fn clone(&self) -> Self {
        Self {
            scaler: self.scaler.clone(),
            model: self.model.clone(),
        }
    }
}

impl Debug for ScaledModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(
            f,
            "scaled to: shift: {:.2}, scaling: {:.2}",
            self.scaler.shift, self.scaler.scaling
        )?;
        writeln!(f, "{:?}", self.model)
    }
}
