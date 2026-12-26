use faer::Mat;
use std::ops::Div;

pub fn rbf(squared_distance: f32, squared_bandwidth: f32) -> f32 {
    squared_distance.div(-2.0 * squared_bandwidth).exp()
}

/// Squared Euclidean distance between rows i and j
pub fn squared_distance(x: &Mat<f32>, i: usize, j: usize) -> f32 {
    (0..x.ncols())
        .map(|c| (x[(i, c)] - x[(j, c)]).powi(2))
        .sum()
}

pub fn median_heuristic(x: &Mat<f32>) -> f32 {
    let n = x.nrows();
    let mut d: Vec<f32> = (0..n)
        .flat_map(|i| (i + 1..n).map(move |j| squared_distance(x, i, j).sqrt()))
        .collect();

    if d.is_empty() {
        return 1.0;
    }
    d.sort_unstable_by(f32::total_cmp);

    let mid = d.len() / 2;
    let median = if d.len().is_multiple_of(2) {
        (d[mid - 1] + d[mid]) / 2.0
    } else {
        d[mid]
    };

    if median > 0.0 { median } else { 1.0 }
}

/// Concatenates the columns of x and z: (n × dx, n × dz) -> n × (dx + dz)
pub fn stack(x: &Mat<f32>, z: &Mat<f32>) -> Mat<f32> {
    assert_eq!(x.nrows(), z.nrows());

    Mat::from_fn(x.nrows(), x.ncols() + z.ncols(), |i, c| {
        if c < x.ncols() {
            x[(i, c)]
        } else {
            z[(i, c - x.ncols())]
        }
    })
}

pub fn normalize(data: &[f32]) -> Vec<f32> {
    let (mean, std_dev) = calculate_mean_std_dev(data);
    let mut res = Vec::default();
    for x in data {
        res.push(x - mean / std_dev);
    }

    res
}

pub fn calculate_mean_std_dev(data: &[f32]) -> (f32, f32) {
    let mean: f32 = data.iter().sum::<f32>() / data.len() as f32;
    let var: f32 = data.iter().map(|v: &f32| (v - mean).powf(2.0)).sum::<f32>() / data.len() as f32;
    let std_dev: f32 = var.sqrt().max(1e-8);

    (mean, std_dev)
}
