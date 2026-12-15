use crate::models::model_trait::Model;
use rand::RngExt;
pub struct LinearModel {
    m: f32,
    b: f32,
}

impl Model for LinearModel {
    fn new_random<R: RngExt>(rng: &mut R) -> Self {
        let m = rng.random_range(-10.0..10.0);
        let b = rng.random_range(-10.0..10.0);

        LinearModel { m, b }
    }

    fn apply(&self, x: f32) -> f32 {
        self.m * x + self.b
    }

    fn get_gradient_at(&self, _x: f32) -> f32 {
        self.m
    }
}
