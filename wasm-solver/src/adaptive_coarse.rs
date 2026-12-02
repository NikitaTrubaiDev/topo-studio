/// Trilinear prolongation and an f64 Galerkin coarse solve for adaptive Tet4.
pub struct AdaptiveCoarse {
    columns: Vec<u32>,
    weights: Vec<f64>,
    factor: Vec<f64>,
    rhs: Vec<f64>,
    ready: bool,
}

impl AdaptiveCoarse {
    pub fn new(dofs: usize, columns: &[u32], weights: &[f64]) -> Self {
        Self { columns: columns.to_vec(), weights: weights.to_vec(),
            factor: vec![0.; dofs * dofs], rhs: vec![0.; dofs], ready: false }
    }

    pub fn bytes(&self) -> usize {
        self.columns.capacity() * size_of::<u32>()
            + (self.weights.capacity() + self.factor.capacity() + self.rhs.capacity()) * size_of::<f64>()
    }

    pub fn prepare(&mut self, starts: &[usize], fine_columns: &[usize], blocks: &[[f64; 9]]) {
        // The fine operator stores pairs of x/y entries by column, then the z row.
        const INDEX: [[usize; 3]; 3] = [[0, 2, 4], [1, 3, 5], [6, 7, 8]];
        let n = self.rhs.len();
        let a = &mut self.factor;
        a.fill(0.);
        for (node, row) in starts.windows(2).enumerate() {
            for q in row[0]..row[1] {
                let other = 8 * (fine_columns[q] / 3);
                for i in 8 * node..8 * (node + 1) {
                    if self.weights[i] == 0. { continue; }
                    for j in other..other + 8 {
                        let r = self.columns[i] as usize;
                        let c = self.columns[j] as usize;
                        let weight = self.weights[i] * self.weights[j];
                        if r < c || weight == 0. { continue; }
                        for (d, indices) in INDEX.iter().enumerate() {
                            let width = if r == c { d + 1 } else { 3 };
                            for (s, &index) in indices[..width].iter().enumerate() {
                                a[(r + d) * n + c + s] += weight * blocks[q][index];
                            }
                        }
                    }
                }
            }
        }
        self.ready = false;
        for i in 0..n {
            let row = i * n;
            // Some interpolation columns can be dependent after exact void elimination.
            a[row + i] = if a[row + i] > 0. { a[row + i] * (1. + 1e-9) } else { 1. };
            for j in 0..i {
                let mut value = a[row + j];
                for k in 0..j {
                    value -= a[row + k] * a[j * n + k];
                }
                a[row + j] = value / a[j * n + j];
                a[row + i] -= a[row + j] * a[row + j];
            }
            if !(a[row + i] > 0. && a[row + i].is_finite()) { return; }
            a[row + i] = a[row + i].sqrt();
        }
        self.ready = true;
    }

    pub fn correct(&mut self, residual: &[f64], output: &mut [f64], fixed: &[u8]) {
        if !self.ready { return; }
        let a = &self.factor;
        let rhs = &mut self.rhs;
        let n = rhs.len();
        rhs.fill(0.);
        for (node, fine) in residual.chunks_exact(3).enumerate() {
            for i in 8 * node..8 * (node + 1) {
                let coarse = self.columns[i] as usize;
                let w = self.weights[i];
                for d in 0..3 {
                    if fixed[3 * node + d] == 0 { rhs[coarse + d] += w * fine[d]; }
                }
            }
        }
        for i in 0..n {
            for j in 0..i { rhs[i] -= a[i * n + j] * rhs[j]; }
            rhs[i] /= a[i * n + i];
        }
        for i in (0..n).rev() {
            rhs[i] /= a[i * n + i];
            for j in 0..i { rhs[j] -= a[i * n + j] * rhs[i]; }
        }
        for (node, fine) in output.chunks_exact_mut(3).enumerate() {
            for i in 8 * node..8 * (node + 1) {
                let coarse = self.columns[i] as usize;
                let w = self.weights[i];
                for d in 0..3 {
                    if fixed[3 * node + d] == 0 { fine[d] += w * rhs[coarse + d]; }
                }
            }
        }
    }
}
