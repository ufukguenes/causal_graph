use std::fmt::Debug;

use rand::RngExt;

pub trait Model: Send + Sync + 'static + Debug {
    fn new_random<R: RngExt>(rng: &mut R, input_dim: usize) -> Self
    where
        Self: Sized;
    fn apply(&self, x: &[f32]) -> f32;
    fn get_input_dim(&self) -> usize;
}
