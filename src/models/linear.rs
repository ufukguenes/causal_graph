use crate::models::model_trait::Model;
use rand::RngExt;

pub struct LinearModel {
    ms: Vec<f32>,
    b: f32,
}

impl Model for LinearModel {
    fn new_random<R: RngExt>(rng: &mut R, input_dim: usize) -> Self {
        let mut ms = Vec::default();
        for _ in 0..input_dim {
            let m = rng.random_range(-10.0..10.0);

            ms.push(m);
        }
        let b = rng.random_range(-10.0..10.0);

        LinearModel { ms, b }
    }

    fn apply(&self, x: &[f32]) -> f32 {
        let mut result = 0.0;

        assert_eq!(
            x.len(),
            self.ms.len(),
            "input dimension of x and parameters do not match x: {}, params: {}",
            x.len(),
            self.ms.len()
        );

        for i in 0..self.ms.len() {
            let m = self.ms[i];
            let val = x[i];
            result += m * val
        }

        result + self.b
    }
}
