use faer::{Mat, Side};
use rand::{SeedableRng, rngs::StdRng};
use rand_distr::{ChiSquared, Distribution};

use crate::algorithms::statistical_independence::utils::{median_heuristic, rbf};

pub fn kernel_conditional_independence(
    x: &[f32],
    y: &[f32],
    sample_size: usize,
    filter_small_eigen_values: bool,
) -> (f32, f32) {
    let n = x.len();

    let h = get_subtraction_matrix(n);

    let k_x = centered_kernel_matrix(x, &h);
    let k_y = centered_kernel_matrix(y, &h);

    let mut ev_kx = k_x.self_adjoint_eigenvalues(Side::Lower).unwrap();
    let mut ev_ky = k_y.self_adjoint_eigenvalues(Side::Lower).unwrap();

    if filter_small_eigen_values {
        ev_kx = filter_eigenvalues(&ev_kx);
        ev_ky = filter_eigenvalues(&ev_ky);
    }

    let k_xy = k_x * k_y;
    let trace_k_xy = k_xy.diagonal().column_vector().sum();

    let t_ui = (1.0 / n as f32) * trace_k_xy;

    let mut rng = StdRng::seed_from_u64(42);
    let mut chi_2_iter = chi_iter(&mut rng);

    let n_squared = n.pow(2) as f32;
    let weights: Vec<f32> = ev_kx
        .iter()
        .flat_map(|&a| ev_ky.iter().map(move |b| a * b / n_squared))
        .collect();

    let mut exceed_null_sample = 0;
    for _ in 0..sample_size {
        let null_sample: f32 = weights
            .iter()
            .map(|w| w * chi_2_iter.next().unwrap())
            .sum::<f32>();
        if null_sample >= t_ui {
            exceed_null_sample += 1;
        }
    }

    let p_value = (exceed_null_sample + 1) as f32 / (sample_size + 1) as f32;

    (t_ui, p_value)
}

pub fn centered_kernel_matrix(x: &[f32], h: &Mat<f32>) -> Mat<f32> {
    let n = x.len();
    let x_bandwidth = median_heuristic(x).powi(2); // todo powi here?
    let k = Mat::from_fn(n, n, |i, j| rbf(x[i], x[j], x_bandwidth));

    h * k * h
}

pub fn get_subtraction_matrix(n: usize) -> Mat<f32> {
    let subtract = Mat::full(n, n, 1.0 / n as f32);
    Mat::<f32, _, _>::identity(n, n) - subtract
}

pub fn chi_iter<R: rand::Rng>(rng: &mut R) -> impl Iterator<Item = f32> {
    let distr = ChiSquared::new(1.0).unwrap();
    distr.sample_iter(rng)
}

pub fn filter_eigenvalues(ev: &[f32]) -> Vec<f32> {
    let max = ev.iter().max_by(|a, b| f32::total_cmp(a, b)).unwrap();
    ev.iter().cloned().filter(|&v| v > max * 1e-5).collect()
}
