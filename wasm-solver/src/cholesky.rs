use crate::{elements::Grid, multigrid::Real};
use core::arch::wasm32::*;

pub const MAX_DOFS: usize = 6_000;

fn dot(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let pairs = a.len() & !1;
    let mut sum = f64x2_splat(0.);
    for i in (0..pairs).step_by(2) {
        // The loop only visits complete pairs in both equal-length slices.
        unsafe {
            sum = f64x2_add(sum, f64x2_mul(v128_load(a.as_ptr().add(i).cast()), v128_load(b.as_ptr().add(i).cast())));
        }
    }
    f64x2_extract_lane::<0>(sum) + f64x2_extract_lane::<1>(sum)
        + if pairs < a.len() { a[pairs] * b[pairs] } else { 0. }
}

/// Lower Cholesky factor in band storage. The longest grid axis varies slowest.
pub struct Cholesky {
    order: Vec<usize>,
    inverse_order: Vec<usize>,
    band: usize,
    lower: Vec<f64>,
    work: Vec<f64>,
    ready: bool,
}

impl Cholesky {
    fn band(nx: usize, ny: usize) -> usize {
        3 * ((nx + 1) * (ny + 1) + nx + 2) + 3
    }

    pub fn bytes_for(grid: Grid) -> Option<usize> {
        let dofs = 3 * grid.nodes();
        if dofs > MAX_DOFS { return None; }
        let mut dims = grid.0;
        dims.sort_unstable();
        Some(dofs * (8 * Self::band(dims[0], dims[1]) + 16))
    }

    pub fn new(grid: Grid) -> Option<Self> {
        let n = 3 * grid.nodes();
        if n > MAX_DOFS { return None; }
        let mut axes = [0, 1, 2];
        axes.sort_by_key(|&d| grid.0[d]);
        let [nx, ny, nz] = axes.map(|d| grid.0[d]);
        let band = Self::band(nx, ny);
        let mut order = Vec::with_capacity(n);
        let mut inverse_order = vec![0; n];
        for z in 0..=nz {
            for y in 0..=ny {
                for x in 0..=nx {
                    let mut p = [0; 3];
                    for (axis, coordinate) in axes.into_iter().zip([x, y, z]) { p[axis] = coordinate; }
                    let d = 3 * grid.node(p[0], p[1], p[2]);
                    for j in d..d + 3 {
                        inverse_order[j] = order.len();
                        order.push(j);
                    }
                }
            }
        }
        Some(Self { order, inverse_order, band, lower: vec![0.; n * band], work: vec![0.; n], ready: false })
    }

    pub fn bytes(&self) -> usize {
        (self.order.capacity() + self.inverse_order.capacity()) * size_of::<usize>()
            + (self.lower.capacity() + self.work.capacity()) * size_of::<f64>()
    }

    pub fn clear(&mut self) {
        self.ready = false;
        self.lower.fill(0.);
    }

    pub fn set(&mut self, row: usize, col: usize, value: f64) {
        let i = self.inverse_order[row];
        let j = self.inverse_order[col];
        if j <= i { self.lower[(i + 1) * self.band - 1 - (i - j)] = value; }
    }

    pub fn factor(&mut self) {
        let b = self.band;
        for i in 0..self.order.len() {
            let from = (i + 1).saturating_sub(b);
            let (previous, rest) = self.lower.split_at_mut(i * b);
            let row = &mut rest[..b];
            for j in from..i {
                let offset = b - 1 - (i - j);
                let other = &previous[j * b..(j + 1) * b];
                let product = dot(&row[..offset], &other[b - 1 - offset..b - 1]);
                row[offset] = (row[offset] - product) / other[b - 1];
            }
            let pivot = row[b - 1] - dot(&row[..b - 1], &row[..b - 1]);
            if !(pivot > 0. && pivot.is_finite()) { return; }
            row[b - 1] = pivot.sqrt();
        }
        self.ready = true;
    }

    pub fn solve(&mut self, rhs: &[Real], output: &mut [Real]) -> bool {
        if !self.ready { return false; }
        let b = self.band;
        for (i, (row, &d)) in self.lower.chunks_exact(b).zip(&self.order).enumerate() {
            let from = (i + 1).saturating_sub(b);
            let product = dot(&row[b - 1 - (i - from)..b - 1], &self.work[from..i]);
            self.work[i] = (rhs[d] as f64 - product) / row[b - 1];
        }
        for (i, (row, &d)) in self.lower.chunks_exact(b).zip(&self.order).enumerate().rev() {
            let from = (i + 1).saturating_sub(b);
            let value = self.work[i] / row[b - 1];
            for (dst, entry) in self.work[from..i].iter_mut().zip(&row[b - 1 - (i - from)..b - 1]) {
                *dst -= entry * value;
            }
            output[d] = value as Real;
        }
        true
    }
}
