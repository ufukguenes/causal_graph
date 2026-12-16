use crate::models::model_trait::Model;
use rand::RngExt;

// todo: these can explode if exponents get large, especially for children deep in the graph, maybe normalize the inputs? and later rescale with affine transformation?
pub struct Polynomial {
    parameters: Vec<f32>,
    exponents: Vec<f32>,
    derivative: Option<Box<Polynomial>>,
}
impl Polynomial {
    fn get_derivative(parameters: &[f32], exponents: &[f32]) -> Self {
        let derivate_params = parameters.iter().zip(exponents).map(|(p, e)| p * e);
        let derivate_exponents = exponents.iter().map(|e| e - 1.0);

        Polynomial {
            parameters: derivate_params.collect(),
            exponents: derivate_exponents.collect(),
            derivative: None,
        }
    }
}

impl Model for Polynomial {
    fn new_random<R: RngExt>(rng: &mut R) -> Self {
        let num_parameters: usize = rng.random_range(2..10);
        let parameters: Vec<f32> = (0..num_parameters)
            .map(|_| rng.random_range(-10.0..10.0))
            .collect();
        let exponents: Vec<f32> = (0..num_parameters)
            .map(|_| rng.random_range::<i32, _>(1..10) as f32)
            .collect();

        let derivative = Self::get_derivative(&parameters, &exponents);

        Polynomial {
            parameters,
            exponents,
            derivative: Some(Box::new(derivative)),
        }
    }

    fn apply(&self, x: f32) -> f32 {
        let res: f32 = self
            .exponents
            .iter()
            .zip(self.parameters.iter())
            .map(|(e, p)| p * x.powf(*e))
            .sum();

        res
    }

    fn get_gradient_at(&self, x: f32) -> f32 {
        match &self.derivative {
            Some(d) => d.apply(x),
            None => {
                // but this case should actually not really happen, as we only calculate the first derivative
                let d = Self::get_derivative(&self.parameters, &self.exponents);
                d.apply(x)
            }
        }
    }
}
