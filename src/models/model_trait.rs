use std::fmt::Debug;

use rand::RngExt;

pub trait Model: Send + Sync + 'static + Debug + ModelClone {
    fn new_random<R: RngExt>(rng: &mut R, input_dim: usize) -> Self
    where
        Self: Sized;

    /// call this, we always want to normalize and then rescale the output
    fn apply(&self, x: &[f32]) -> f32 {
        let res = self._inner_apply(x);

        let scaler = self.get_scaler();
        scaler.scale(res)
    }

    fn get_input_dim(&self) -> usize;

    /// implement this but never call it yourselves
    fn _inner_apply(&self, x: &[f32]) -> f32;

    fn set_scaler(&mut self, scaler: Scaler);
    fn get_scaler(&self) -> &Scaler;
}

impl Clone for Box<dyn Model> {
    fn clone(&self) -> Self {
        (**self).clone_box()
    }
}

pub trait ModelClone {
    fn clone_box(&self) -> Box<dyn Model>;
}

impl<T: Model + Clone> ModelClone for T {
    fn clone_box(&self) -> Box<dyn Model> {
        Box::new(self.clone())
    }
}

#[derive(Debug, Clone)]
pub struct Scaler {
    pub mean: f32,
    pub std_dev: f32,
    pub shift: f32,
    pub scaling: f32,
}

impl Scaler {
    pub fn new_from_data(x: &[f32], shift: f32, scaling: f32) -> Self {
        let (mean, std_dev) = Self::calculate_mean_std_dev(x);

        Scaler {
            mean,
            std_dev,
            shift,
            scaling,
        }
    }

    pub fn scale(&self, x: f32) -> f32 {
        self.affine_transform(self.normalize(x))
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

impl Default for Scaler {
    fn default() -> Self {
        Self {
            mean: 0.0,
            std_dev: 1.0,
            scaling: 1.0,
            shift: 0.0,
        }
    }
}
