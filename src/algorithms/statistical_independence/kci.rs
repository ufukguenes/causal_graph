use faer::{Mat, complex::Complex32};
use rand::{SeedableRng, rngs::StdRng};
use rand_distr::{ChiSquared, Distribution};

use crate::algorithms::statistical_independence::utils::{median_heuristic, rbf, vector_rbf};

pub fn kernel_conditional_independence(x: &[f32], y: &[f32]) -> (f32, f32) {
    let n = x.len();

    let h = get_subtraction_matrix(n);

    let k_x = centered_kernel_matrix(x, &h);
    let k_y = centered_kernel_matrix(y, &h);

    let ev_kx = k_x.eigenvalues().unwrap();
    let ev_ky = k_y.eigenvalues().unwrap();

    let k_xy = k_x * k_y;
    let trace_k_xy = k_xy.diagonal().column_vector().sum();

    let t_ui = (1.0 / n as f32) * trace_k_xy;

    let mut asymptotic_t_ui = Complex32::new(0.0, 0.0);

    let mut rng = StdRng::seed_from_u64(42);
    let mut chi_2_iter = chi_iter(&mut rng);
    for (x_ev, y_ev) in ev_kx.iter().zip(ev_ky.iter()) {
        let z_ij: f32 = chi_2_iter.next().unwrap();
        asymptotic_t_ui += x_ev * y_ev * z_ij.powi(2);
    }

    asymptotic_t_ui *= 1.0 / (n.pow(2) as f32);

    (t_ui, asymptotic_t_ui.re)
}

pub fn centered_kernel_matrix(x: &[f32], h: &Mat<f32>) -> Mat<f32> {
    let n = x.len();
    let x_bandwidth = median_heuristic(x, x);
    let k = Mat::from_fn(n, n, |i, j| rbf(x[i], x[j], x_bandwidth));

    h * k * h
}

pub fn get_subtraction_matrix(n: usize) -> Mat<f32> {
    let subtract = Mat::full(n, n, 1.0 / n as f32);
    Mat::<f32, _, _>::identity(n, n) - subtract
}

pub fn chi_iter<R: rand::Rng>(rng: &mut R) -> impl Iterator<Item = f32> {
    let distr = ChiSquared::new(2.0).unwrap();
    distr.sample_iter(rng)
}
