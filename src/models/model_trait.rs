use std::fmt::Debug;

use rand::RngExt;

pub trait Model: Send + Sync + 'static + Debug + ModelClone {
    fn apply(&self, x: &[f32]) -> f32;

    fn get_input_dim(&self) -> usize;
}

impl Clone for Box<dyn Model> {
    fn clone(&self) -> Self {
        (**self).clone_box()
    }
}

pub trait RandomModel: Model + ModelClone {
    /// needs to ensure that each input dimensions is used at least once,
    /// otherwise it can happen that a variable does not depend on one of its parents
    fn new_random<R: RngExt>(rng: &mut R, input_dim: usize) -> Self
    where
        Self: Sized;
}

pub trait ModelClone {
    fn clone_box(&self) -> Box<dyn Model>;
}

impl<T: Model + Clone> ModelClone for T {
    fn clone_box(&self) -> Box<dyn Model> {
        Box::new(self.clone())
    }
}
