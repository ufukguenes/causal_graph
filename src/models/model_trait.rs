use rand::RngExt;

pub trait Model {
    fn new_random<R: RngExt>(rng: &mut R) -> Self;
    fn apply(&self, x: f32) -> f32;
    fn get_gradient_at(&self, x: f32) -> f32;
}
