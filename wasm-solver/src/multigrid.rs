use crate::{adaptive_coarse::AdaptiveCoarse, cholesky::Cholesky, elements::{CORNERS, Elements, Grid, nodal_product}};
use core::arch::wasm32::*;

// Adaptive Tet4 uses full-precision blocks with mesh-derived adjacency.
pub struct NodalBlocks {
    starts: Vec<usize>,
    columns: Vec<usize>,
    blocks: Vec<[f64; 9]>,
    slots: Vec<usize>,
    diagonal: Vec<usize>,
    inverse: Vec<f64>,
    active: Vec<[f64; 3]>,
    lower: Vec<[f64; 6]>,
    pub coarse: Option<AdaptiveCoarse>,
}

impl NodalBlocks {
    pub fn bytes(&self) -> usize {
        (self.starts.capacity() + self.columns.capacity() + self.slots.capacity() + self.diagonal.capacity())
            * size_of::<usize>() + self.blocks.capacity() * size_of::<[f64; 9]>()
            + self.active.capacity() * size_of::<[f64; 3]>() + self.inverse.capacity() * size_of::<f64>()
            + self.lower.capacity() * size_of::<[f64; 6]>() + self.coarse.as_ref().map_or(0, AdaptiveCoarse::bytes)
    }

    pub fn adaptive(elements: &Elements, fixed: &[u8]) -> Self {
        let nodes = fixed.len() / 3;
        let mut neighbors: Vec<Vec<_>> = (0..nodes).map(|n| vec![n as u32]).collect();
        for tet in elements.nodes.chunks_exact(4) {
            for &i in tet {
                for &j in tet {
                    let row = &mut neighbors[i as usize];
                    if !row.contains(&j) { row.push(j); }
                }
            }
        }
        let mut starts = Vec::with_capacity(nodes + 1);
        let mut columns = Vec::new();
        let mut diagonal = Vec::with_capacity(nodes);
        for (i, row) in neighbors.iter_mut().enumerate() {
            row.sort_unstable();
            starts.push(columns.len());
            diagonal.push(columns.len() + row.binary_search(&(i as u32)).unwrap());
            columns.extend(row.iter().map(|&j| 3 * j as usize));
        }
        starts.push(columns.len());
        let mut slots = Vec::with_capacity(4 * elements.nodes.len());
        for tet in elements.nodes.chunks_exact(4) {
            for &i in tet {
                let i = i as usize;
                slots.extend(tet.iter().map(|j| starts[i] + neighbors[i].binary_search(j).unwrap()));
            }
        }
        Self::from_rows(starts, columns, slots, diagonal, fixed)
    }

    fn from_rows(starts: Vec<usize>, columns: Vec<usize>, slots: Vec<usize>, diagonal: Vec<usize>, fixed: &[u8]) -> Self {
        let mut operator = Self {
            starts, blocks: vec![[0.; 9]; columns.len()], columns, slots, diagonal, active: vec![[0.; 3]; fixed.len() / 3],
            inverse: vec![0.; fixed.len()], lower: vec![[0.; 6]; fixed.len() / 3], coarse: None,
        };
        operator.set_fixed(fixed);
        operator
    }

    pub fn set_fixed(&mut self, fixed: &[u8]) {
        for (active, mask) in self.active.iter_mut().zip(fixed.chunks_exact(3)) {
            *active = std::array::from_fn(|a| f64::from(mask[a] == 0));
        }
    }


    pub fn prepare_adaptive(&mut self, elements: &Elements, modulus: &[f64], inverse: &mut [f64]) {
        self.blocks.fill([0.; 9]);
        for batch in elements.coloring.batches() {
            for &e in batch {
                let e = e as usize;
                if elements.is_passive(e) { continue; }
                let active: [[f64; 3]; 4] = std::array::from_fn(|i| {
                    self.active[elements.nodes[4 * e + i] as usize]
                });
                let blocks = elements.adaptive_blocks(e);
                let slots = &self.slots[16 * e..16 * (e + 1)];
                for (i, [x, y, z]) in active.into_iter().enumerate() {
                    let xy = f64x2_mul(f64x2(x, y), f64x2_splat(modulus[e]));
                    let z = z * modulus[e];
                    for (j, [a, b, c]) in active.into_iter().enumerate() {
                        let k = 4 * i + j;
                        let block = &mut self.blocks[slots[k]];
                        let ke = &blocks[k];
                        // The first six entries hold three interleaved x/y pairs.
                        for (pair, mask) in [a, b, c].into_iter().enumerate() {
                            let p = 2 * pair;
                            unsafe {
                                let dst = block.as_mut_ptr().add(p).cast();
                                let stiffness = v128_load(ke.as_ptr().add(p).cast());
                                let scaled = f64x2_mul(f64x2_mul(xy, stiffness), f64x2_splat(mask));
                                v128_store(dst, f64x2_add(v128_load(dst), scaled));
                            }
                        }
                        block[6] += z * ke[6] * a;
                        block[7] += z * ke[7] * b;
                        block[8] += z * ke[8] * c;
                    }
                }
            }
        }
        self.finish_diagonal(0.);
        inverse.copy_from_slice(&self.inverse);
        for (n, &index) in self.diagonal.iter().enumerate() {
            let block = &self.blocks[index];
            let x = self.inverse[3 * n].sqrt();
            let xy = block[1] * x;
            let xz = block[6] * x;
            let y = if block[3] > 0. { (block[3] - xy * xy).sqrt().recip() } else { 0. };
            let yz = (block[7] - xy * xz) * y;
            let z = if block[8] > 0. { (block[8] - xz * xz - yz * yz).sqrt().recip() } else { 0. };
            self.lower[n] = [x, xy, y, xz, yz, z];
        }
        if let Some(coarse) = &mut self.coarse {
            coarse.prepare(&self.starts, &self.columns, &self.blocks);
        }
    }


    fn finish_diagonal(&mut self, shift: f64) {
        for (node, &index) in self.diagonal.iter().enumerate() {
            for (axis, d) in [0, 3, 8].into_iter().enumerate() {
                let entry = &mut self.blocks[index][d];
                *entry *= 1. + shift;
                self.inverse[3 * node + axis] = if self.active[node][axis] == 0. || *entry == 0. { 0. } else { entry.recip() };
            }
        }
    }


    pub fn apply(&self, input: &[f64], output: &mut [f64]) {
        for (node, value) in output.chunks_exact_mut(3).enumerate() {
            value.copy_from_slice(&self.row(node, input));
        }
    }

    pub fn precondition(&mut self, rhs: &[f64], output: &mut [f64], work: &mut [f64], fixed: &[u8]) {
        output.fill(0.);
        let nodes = self.lower.len();
        for n in 0..nodes { self.relax(n, rhs, output); }
        if self.coarse.is_some() {
            self.apply(output, work);
            for (r, &f) in work.iter_mut().zip(rhs) { *r = f - *r; }
            self.coarse.as_mut().unwrap().correct(work, output, fixed);
        }
        for n in (0..nodes).rev() { self.relax(n, rhs, output); }
    }

    fn relax(&self, node: usize, rhs: &[f64], output: &mut [f64]) {
        let [x, y, z] = self.row(node, output);
        let [l0, l1, l2, l3, l4, l5] = self.lower[node];
        let d = 3 * node;
        let a = (rhs[d] - x) * l0;
        let b = (rhs[d + 1] - y - l1 * a) * l2;
        let c = (rhs[d + 2] - z - l3 * a - l4 * b) * l5;
        let dz = c * l5;
        let dy = (b - l4 * dz) * l2;
        output[d] += (a - l1 * dy - l3 * dz) * l0;
        output[d + 1] += dy;
        output[d + 2] += dz;
    }

    #[inline]
    fn row(&self, node: usize, input: &[f64]) -> [f64; 3] {
        let mut xy = f64x2_splat(0.);
        let mut z = 0.;
        let range = self.starts[node]..self.starts[node + 1];
        for (&col, b) in self.columns[range.clone()].iter().zip(&self.blocks[range]) {
            // Column indices always identify a complete three-component node.
            let (product_xy, product_z) = nodal_product(b, input[col..col + 3].try_into().unwrap());
            xy = f64x2_add(xy, product_xy);
            z += product_z;
        }
        [f64x2_extract_lane::<0>(xy), f64x2_extract_lane::<1>(xy), z]
    }

}

// Forward neighbors in lexicographic grid order. The opposite block is the
// transpose, so a structured row only owns half the stencil.
const NEIGHBORS: [[isize; 3]; 13] = [
    [1, 0, 0], [-1, 1, 0], [0, 1, 0], [1, 1, 0],
    [-1, -1, 1], [0, -1, 1], [1, -1, 1],
    [-1, 0, 1], [0, 0, 1], [1, 0, 1],
    [-1, 1, 1], [0, 1, 1], [1, 1, 1],
];

pub(crate) type Real = f32;

const OMEGA: Real = 1.25;
const EARLY_FACTOR_BYTES_PER_NODE: usize = 155;

struct Stencil {
    grid: Grid,
    edges: [usize; 13],
    slots: [usize; 13],
    stride: usize,
    masks: Vec<[u16; 2]>,
    blocks: Vec<[Real; 9]>,
    inverse: Vec<[Real; 3]>,
}

impl Stencil {
    fn new(grid: Grid, tet: bool) -> Self {
        let [nx, ny, _] = grid.0;
        let stride = [1, (nx + 1) as isize, ((nx + 1) * (ny + 1)) as isize];
        let edges = NEIGHBORS.map(|delta| (0..3).map(|d| delta[d] * stride[d]).sum::<isize>() as usize);
        let mut stride = 1;
        let slots = NEIGHBORS.map(|delta| {
            if tet && delta.iter().all(|&d| d != 0) { return 0; }
            stride += 1;
            stride - 1
        });
        Self { grid, edges, slots, stride, masks: vec![[0; 2]; grid.nodes()],
            blocks: vec![[0.; 9]; grid.nodes() * stride], inverse: vec![[0.; 3]; grid.nodes()] }
    }

    fn bytes(&self) -> usize {
        self.masks.capacity() * size_of::<[u16; 2]>()
            + self.blocks.capacity() * size_of::<[Real; 9]>()
            + self.inverse.capacity() * size_of::<[Real; 3]>()
    }

    fn slot(&self, row: usize, column: usize) -> usize {
        let base = row * self.stride;
        if row == column { return base; }
        let delta = column - row;
        let k = self.edges.iter().position(|&offset| offset == delta).unwrap();
        debug_assert_ne!(self.slots[k], 0);
        base + self.slots[k]
    }

    fn assemble(&mut self, nodes: &[u32], ke: &[f64], scale: f64) {
        let width = 3 * nodes.len();
        for (i, &row) in nodes.iter().enumerate() {
            for (j, &col) in nodes.iter().enumerate() {
                if col < row { continue; }
                let row = row as usize;
                let slot = self.slot(row, col as usize);
                let block = &mut self.blocks[slot];
                for b in 0..3 {
                    for a in 0..3 {
                        block[3 * b + a] += (scale * ke[width * (3 * i + a) + 3 * j + b]) as Real;
                    }
                }
            }
        }
    }

    fn finish(&mut self, fixed: &[u8]) {
        for (i, inv) in self.inverse.iter_mut().enumerate() {
            let k = &mut self.blocks[i * self.stride];
            for (a, b) in [(1, 3), (2, 6), (5, 7)] {
                let value = 0.5 * (k[a] + k[b]);
                k[a] = value;
                k[b] = value;
            }
            *inv = std::array::from_fn(|a| {
                let d = k[4 * a];
                if fixed.get(3 * i + a).is_some_and(|&v| v != 0) || !(d > 0. && d.is_finite()) { 0. } else { OMEGA / d }
            });
        }
        self.masks.fill([0; 2]);
        for i in 0..self.masks.len() {
            let base = i * self.stride;
            let k = &mut self.blocks[base];
            Self::clamp(k, self.inverse[i], self.inverse[i]);
            let [ix, iy, iz] = self.inverse[i];
            let l10 = k[1] * (ix / OMEGA);
            let l20 = k[2] * (ix / OMEGA);
            let sy = k[4] - l10 * k[1];
            let iy = if iy == 0. { 0. } else { OMEGA / sy };
            let yz = k[5] - l20 * k[1];
            let l21 = yz * (iy / OMEGA);
            let sz = k[8] - l20 * k[2] - l21 * yz;
            let iz = if iz == 0. { 0. } else { OMEGA / sz };
            self.inverse[i] = [ix, iy, iz];
            // Reuse the redundant upper entries of the symmetric diagonal block.
            k[3] = l10;
            k[6] = l20;
            k[7] = l21;
            for (k, &slot) in self.slots.iter().enumerate() {
                if slot == 0 { continue; }
                let block = &mut self.blocks[base + slot];
                // Only assembly writes nonzero blocks, and only between valid neighbors.
                if *block == [0.; 9] { continue; }
                let j = i + self.edges[k];
                Self::clamp(block, self.inverse[i], self.inverse[j]);
                if *block != [0.; 9] {
                    self.masks[i][0] |= 1 << k;
                    self.masks[j][1] |= 1 << k;
                }
            }
        }
    }

    #[inline]
    fn diagonal(&self, i: usize) -> [Real; 9] {
        let mut block = self.blocks[i * self.stride];
        block[3] = block[1];
        block[6] = block[2];
        block[7] = block[5];
        block
    }

    #[inline]
    fn solve_diagonal(&self, i: usize, [a, b, c]: [Real; 3]) -> [Real; 3] {
        let [ix, iy, iz] = self.inverse[i];
        let k = &self.blocks[i * self.stride];
        let y = b - k[3] * a;
        let z = (c - k[6] * a - k[7] * y) * iz;
        let y = y * iy - k[7] * z;
        [a * ix - k[3] * y - k[6] * z, y, z]
    }

    #[inline]
    fn clamp(block: &mut [Real; 9], row: [Real; 3], col: [Real; 3]) {
        if row.iter().chain(&col).all(|&v| v != 0.) { return; }
        for b in 0..3 {
            for a in 0..3 {
                if row[a] == 0. || col[b] == 0. { block[3 * b + a] = 0.; }
            }
        }
    }

    fn factor(&self, direct: &mut Cholesky) {
        direct.clear();
        for (i, [upper, _]) in self.masks.iter().copied().enumerate() {
            for k in 0..14 {
                if k != 0 && upper & (1 << (k - 1)) == 0 { continue; }
                let j = if k == 0 { i } else { i + self.edges[k - 1] };
                let block = if k == 0 { self.diagonal(i) } else { self.blocks[i * self.stride + self.slots[k - 1]] };
                for b in 0..3 {
                    for a in 0..3 {
                        let row = 3 * i + a;
                        let col = 3 * j + b;
                        let mut value = block[3 * b + a] as f64;
                        if row == col {
                            value = if self.inverse[i][a] == 0. { 1. } else { value * (1. + 1e-8) };
                        }
                        direct.set(row, col, value);
                        if row != col { direct.set(col, row, value); }
                    }
                }
            }
        }
        direct.factor();
    }

    #[inline]
    fn off_diagonal<const LOWER: bool, const UPPER: bool>(&self, i: usize, u: &[Real]) -> [Real; 3] {
        let [upper, lower] = self.masks[i];
        let mut sums = RowProduct::new();
        if LOWER {
            let mut active = lower;
            while active != 0 {
                let k = active.trailing_zeros() as usize;
                active &= active - 1;
                let j = i - self.edges[k];
                // The mask certifies the neighbor, and k is in the stencil.
                unsafe {
                    sums.add_lower(self.blocks.get_unchecked(j * self.stride + self.slots[k]), u.as_ptr().add(3 * j));
                }
            }
        }
        if UPPER {
            let mut active = upper;
            while active != 0 {
                let k = active.trailing_zeros() as usize;
                active &= active - 1;
                let j = i + self.edges[k];
                unsafe {
                    sums.add_upper(self.blocks.get_unchecked(i * self.stride + self.slots[k]), u.as_ptr().add(3 * j));
                }
            }
        }
        sums.result()
    }

    fn forward_zero(&self, rhs: &[Real], u: &mut [Real]) {
        for (i, &[ix, iy, iz]) in self.inverse.iter().enumerate() {
            let d = 3 * i;
            if ix == 0. && iy == 0. && iz == 0. {
                u[d..d + 3].fill(0.);
                continue;
            }
            let [a, b, c] = self.off_diagonal::<true, false>(i, u);
            u[d..d + 3].copy_from_slice(&self.solve_diagonal(i, [rhs[d] - a, rhs[d + 1] - b, rhs[d + 2] - c]));
        }
    }

    // The forward sweep's update solves (D / omega + L) delta = r_before.
    // Then r_after = ((1 / omega - 1) D - U) delta.
    #[inline]
    fn forward_residual(&self, i: usize, delta: &[Real]) -> [Real; 3] {
        let d = 3 * i;
        let [a, b, c] = self.off_diagonal::<false, true>(i, delta);
        let k = self.diagonal(i);
        let diagonal = OMEGA.recip() - 1.;
        let [x, y, z] = [delta[d], delta[d + 1], delta[d + 2]];
        [diagonal * (k[0] * x + k[3] * y + k[6] * z) - a,
            diagonal * (k[1] * x + k[4] * y + k[7] * z) - b,
            diagonal * (k[2] * x + k[5] * y + k[8] * z) - c]
    }

    fn relax<const FORWARD: bool>(&self, rhs: &[Real], u: &mut [Real], mut update: Option<&mut [Real]>) {
        let n = self.inverse.len();
        for i in 0..n {
            let i = if FORWARD { i } else { n - i - 1 };
            let [ix, iy, iz] = self.inverse[i];
            let d = 3 * i;
            if ix == 0. && iy == 0. && iz == 0. {
                if let Some(delta) = update.as_deref_mut() { delta[d..d + 3].fill(0.); }
                continue;
            }
            let [a, b, c] = self.off_diagonal::<true, true>(i, u);
            let proposal = self.solve_diagonal(i, [rhs[d] - a, rhs[d + 1] - b, rhs[d + 2] - c]);
            for axis in 0..3 {
                let value = (1. - OMEGA) * u[d + axis] + proposal[axis];
                if let Some(delta) = update.as_deref_mut() { delta[d + axis] = value - u[d + axis]; }
                u[d + axis] = value;
            }
        }
    }
}

struct RowProduct {
    upper: v128,
    lower: [v128; 3],
}

impl RowProduct {
    #[inline]
    fn new() -> Self {
        let zero = f32x4_splat(0.);
        Self { upper: zero, lower: [zero; 3] }
    }

    #[inline(always)]
    fn columns(k: &[Real; 9]) -> [v128; 3] {
        // Load groups of three with an unused fourth lane. The final group
        // shuffles an overlapping load to stay within the nine coefficients.
        unsafe {
            let p = k.as_ptr();
            let last = v128_load(p.add(5).cast());
            [v128_load(p.cast()), v128_load(p.add(3).cast()), i32x4_shuffle::<1, 2, 3, 0>(last, last)]
        }
    }

    #[inline(always)]
    unsafe fn add_lower(&mut self, k: &[Real; 9], p: *const Real) {
        // A lower neighbor is always before the current node, so reading a
        // fourth input lane remains within the input. That lane is ignored.
        let value = unsafe { v128_load(p.cast()) };
        let [a, b, c] = Self::columns(k);
        self.lower[0] = f32x4_add(self.lower[0], f32x4_mul(a, value));
        self.lower[1] = f32x4_add(self.lower[1], f32x4_mul(b, value));
        self.lower[2] = f32x4_add(self.lower[2], f32x4_mul(c, value));
    }

    #[inline(always)]
    unsafe fn add_upper(&mut self, k: &[Real; 9], p: *const Real) {
        let [a, b, c] = Self::columns(k);
        unsafe {
            self.upper = f32x4_add(self.upper, f32x4_add(f32x4_add(f32x4_mul(a, f32x4_splat(*p)),
                f32x4_mul(b, f32x4_splat(*p.add(1)))), f32x4_mul(c, f32x4_splat(*p.add(2)))));
        }
    }

    #[inline(always)]
    fn result(self) -> [Real; 3] {
        let [a, b, c] = self.lower;
        let sum = |v| f32x4_extract_lane::<0>(v) + f32x4_extract_lane::<1>(v) + f32x4_extract_lane::<2>(v);
        [f32x4_extract_lane::<0>(self.upper) + sum(a), f32x4_extract_lane::<1>(self.upper) + sum(b),
            f32x4_extract_lane::<2>(self.upper) + sum(c)]
    }
}


#[derive(Clone, Copy)]
struct Interpolation {
    low: usize,
    high: usize,
    fraction: Real,
}

/// Trilinear prolongation and its transpose, stored as three 1-D stencils.
struct Transfer {
    fine: Grid,
    coarse: Grid,
    axes: [Vec<Interpolation>; 3],
}

impl Transfer {
    fn new(fine: Grid, coarse: Grid, fine_fixed: &[u8], fixed: &mut [u8]) -> Self {
        let axes = std::array::from_fn(|d| {
            (0..=fine.0[d]).map(|x| {
                let product = x as u64 * coarse.0[d] as u64;
                let low = (product / fine.0[d] as u64) as usize;
                let fraction = (product % fine.0[d] as u64) as Real / fine.0[d] as Real;
                Interpolation { low, high: (low + 1).min(coarse.0[d]), fraction }
            }).collect::<Vec<_>>()
        });
        let transfer = Self { fine, coarse, axes };
        for (i, mask) in fine_fixed.chunks_exact(3).enumerate() {
            if mask == [0, 0, 0] { continue; }
            let p = transfer.coordinates(i);
            let [x, y, z] = std::array::from_fn(|d| {
                let t = transfer.axes[d][p[d]];
                if t.fraction < 0.5 { t.low } else { t.high }
            });
            let j = 3 * coarse.node(x, y, z);
            for d in 0..3 { fixed[j + d] |= mask[d]; }
        }
        transfer
    }

    fn bytes(&self) -> usize {
        self.axes.iter().map(|axis| axis.capacity() * size_of::<Interpolation>()).sum()
    }

    #[inline]
    fn coordinates(&self, i: usize) -> [usize; 3] {
        let stride = self.fine.0[0] + 1;
        let y = self.fine.0[1] + 1;
        [i % stride, i / stride % y, i / (stride * y)]
    }

    #[inline]
    fn points(&self, p: [usize; 3]) -> [(usize, Real); 8] {
        let [x, y, z] = std::array::from_fn(|d| self.axes[d][p[d]]);
        let nx = [x.low, x.high];
        let ny = [y.low, y.high];
        let nz = [z.low, z.high];
        let wx = [1. - x.fraction, x.fraction];
        let wy = [1. - y.fraction, y.fraction];
        let wz = [1. - z.fraction, z.fraction];
        CORNERS.map(|[a, b, c]| (self.coarse.node(nx[a], ny[b], nz[c]), wx[a] * wy[b] * wz[c]))
    }

    fn restrict(&self, smoother: &Stencil, delta: &[Real], out: &mut [Real], inverse: &[[Real; 3]]) {
        out.fill(0.);
        let [nx, ny, nz] = self.fine.0;
        for z in 0..=nz {
            for y in 0..=ny {
                for x in 0..=nx {
                    let i = self.fine.node(x, y, z);
                    if smoother.inverse[i] == [0.; 3] { continue; }
                    let [a, b, c] = smoother.forward_residual(i, delta);
                    for (j, w) in self.points([x, y, z]) {
                        if w == 0. { continue; }
                        out[3 * j] += w * a;
                        out[3 * j + 1] += w * b;
                        out[3 * j + 2] += w * c;
                    }
                }
            }
        }
        for (rhs, inv) in out.chunks_exact_mut(3).zip(inverse) {
            for d in 0..3 {
                if inv[d] == 0. { rhs[d] = 0.; }
            }
        }
    }

    fn prolong(&self, coarse: &[Real], inverse: &[[Real; 3]], out: &mut [Real]) {
        let [nx, ny, nz] = self.fine.0;
        for z in 0..=nz {
            for y in 0..=ny {
                for x in 0..=nx {
                    let i = self.fine.node(x, y, z);
                    let active = inverse[i];
                    if active == [0.; 3] { continue; }
                    let mut delta = [0.; 3];
                    for (j, w) in self.points([x, y, z]) {
                        if w == 0. { continue; }
                        for d in 0..3 { delta[d] += w * coarse[3 * j + d]; }
                    }
                    for d in 0..3 {
                        if active[d] != 0. { out[3 * i + d] += delta[d]; }
                    }
                }
            }
        }
    }
}

struct Overlap {
    start: usize,
    weights: [f64; 4],
}

struct Aggregation {
    fine: Grid,
    axes: [Vec<Overlap>; 3],
}

impl Aggregation {
    fn new(fine: Grid, coarse: Grid) -> Self {
        let axes = std::array::from_fn(|d| {
            let ratio = fine.0[d] as f64 / coarse.0[d] as f64;
            (0..coarse.0[d]).map(|i| {
                let lo = i as f64 * ratio;
                let hi = ((i + 1) as f64 * ratio).min(fine.0[d] as f64);
                let start = lo.floor() as usize;
                // A step from n to floor(n/2) touches at most four cells.
                let weights = std::array::from_fn(|j| {
                    let cell = (start + j) as f64;
                    (hi.min(cell + 1.) - lo.max(cell)).max(0.) / ratio
                });
                Overlap { start, weights }
            }).collect()
        });
        Self { fine, axes }
    }

    fn bytes(&self) -> usize {
        self.axes.iter().map(|axis| axis.capacity() * size_of::<Overlap>()).sum()
    }

    fn apply(&self, fine: &[f64], coarse: &mut [f64]) {
        let [nx, ny, _] = self.fine.0;
        let [xs, ys, zs] = &self.axes;
        let mut output = coarse.iter_mut();
        for z in zs {
            for y in ys {
                for x in xs {
                    let mut sum = 0.;
                    for (k, &wz) in z.weights.iter().enumerate().take_while(|(_, w)| **w > 0.) {
                        for (j, &wy) in y.weights.iter().enumerate().take_while(|(_, w)| **w > 0.) {
                            let row = ((z.start + k) * ny + y.start + j) * nx + x.start;
                            for (i, &wx) in x.weights.iter().enumerate().take_while(|(_, w)| **w > 0.) {
                                sum += fine[row + i] * wx * wy * wz;
                            }
                        }
                    }
                    *output.next().unwrap() = sum;
                }
            }
        }
    }
}

struct Level {
    transfer: Transfer,
    aggregation: Aggregation,
    fixed: Vec<u8>,
    elements: Elements,
    smoother: Stencil,
    modulus: Vec<f64>,
    rhs: Vec<Real>,
    solution: Vec<Real>,
    galerkin: bool,
}

pub struct Multigrid {
    fine: Stencil,
    fine_rhs: Vec<Real>,
    fine_solution: Vec<Real>,
    fine_delta: Vec<Real>,
    brick_modulus: Vec<f64>,
    levels: Vec<Level>,
    children: Option<Box<[[f64; 576]; 8]>>,
    direct: Option<Cholesky>,
}

fn child_weights(child: usize) -> [[f64; 8]; 8] {
    CORNERS.map(|corner| CORNERS.map(|parent| {
        (0..3).map(|d| {
            let t = (CORNERS[child][d] + corner[d]) as f64 * 0.5;
            if parent[d] == 0 { 1. - t } else { t }
        }).product()
    }))
}

fn project_child(ke: &[f64], weights: &[[f64; 8]; 8], fixed: [bool; 24]) -> [f64; 576] {
    let mut kp = [[0.; 24]; 24];
    for (i, row) in kp.iter_mut().enumerate() {
        if fixed[i] { continue; }
        for j in 0..24 {
            if fixed[j] { continue; }
            for (p, &w) in weights[j / 3].iter().enumerate() {
                row[3 * p + j % 3] += w * ke[24 * i + j];
            }
        }
    }
    let mut result = [0.; 576];
    for (i, row) in kp.iter().enumerate() {
        for (p, &w) in weights[i / 3].iter().enumerate() {
            let offset = 24 * (3 * p + i % 3);
            for (dst, &value) in result[offset..offset + 24].iter_mut().zip(row) {
                *dst += w * value;
            }
        }
    }
    result
}

impl Stencil {
    fn project_children(
        &mut self, coarse: &Elements, fine: &Elements, grid: Grid, fixed: &[u8],
        modulus: &[f64], children: &[[f64; 576]; 8],
    ) {
        let [nx, ny, _] = grid.0;
        let [cx, cy, cz] = self.grid.0;
        let weights: [_; 8] = std::array::from_fn(child_weights);
        for z in 0..cz {
            for y in 0..cy {
                for x in 0..cx {
                    let parent = (z * cy + y) * cx + x;
                    let nodes = coarse.connectivity(parent);
                    for (i, [dx, dy, dz]) in CORNERS.into_iter().enumerate() {
                        let child = ((2 * z + dz) * ny + 2 * y + dy) * nx + 2 * x + dx;
                        let scale = modulus[child];
                        if scale == 0. { continue; }
                        let corners = fine.connectivity(child);
                        let constrained = std::array::from_fn(|d| fixed[3 * corners[d / 3] as usize + d % 3] != 0);
                        if constrained.iter().any(|&v| v) {
                            let projected = project_child(fine.matrix(child), &weights[i], constrained);
                            self.assemble(nodes, &projected, scale);
                        } else {
                            self.assemble(nodes, &children[i], scale);
                        }
                    }
                }
            }
        }
    }

    fn project_blocks(&mut self, fine: &Self, transfer: &Transfer) {
        for (i, [mask, _]) in fine.masks.iter().copied().enumerate() {
            if fine.inverse[i] == [0.; 3] { continue; }
            let rows = transfer.points(transfer.coordinates(i));
            for k in 0..14 {
                if k != 0 && mask & (1 << (k - 1)) == 0 { continue; }
                let j = if k == 0 { i } else { i + fine.edges[k - 1] };
                if fine.inverse[j] == [0.; 3] { continue; }
                let cols = if k == 0 { rows } else { transfer.points(transfer.coordinates(j)) };
                let block = if k == 0 { fine.diagonal(i) } else { fine.blocks[i * fine.stride + fine.slots[k - 1]] };
                for (row, wr) in rows {
                    if wr == 0. { continue; }
                    for (col, wc) in cols {
                        if wc == 0. || (k == 0 && col < row) { continue; }
                        let (lo, hi) = (row.min(col), row.max(col));
                        let slot = self.slot(lo, hi);
                        let out = &mut self.blocks[slot];
                        let weight = wr * wc;
                        if row <= col {
                            for (dst, value) in out.iter_mut().zip(block) { *dst += weight * value; }
                        }
                        if row > col || (row == col && k != 0) {
                            for b in 0..3 {
                                for a in 0..3 {
                                    out[3 * b + a] += weight * block[3 * a + b];
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

impl Multigrid {
    pub fn stats(&self) -> (usize, usize, usize, bool) {
        let bytes = self.fine.bytes() + (self.fine_rhs.capacity() + self.fine_solution.capacity() + self.fine_delta.capacity()) * size_of::<Real>()
            + self.brick_modulus.capacity() * size_of::<f64>()
            + self.children.as_ref().map_or(0, |_| size_of::<[[f64; 576]; 8]>())
            + self.direct.as_ref().map_or(0, Cholesky::bytes)
            + self.levels.capacity() * size_of::<Level>()
            + self.levels.iter().map(|l| {
                l.transfer.bytes() + l.aggregation.bytes() + l.fixed.capacity() + l.elements.bytes() + l.smoother.bytes()
                    + l.modulus.capacity() * size_of::<f64>() + (l.rhs.capacity() + l.solution.capacity()) * size_of::<Real>()
            }).sum::<usize>();
        (self.levels.len() + 1, bytes, self.levels.last().map_or(0, |l| l.rhs.len()), self.levels.iter().any(|l| l.galerkin))
    }

    pub fn new(mut grid: Grid, elements: &Elements, fixed: &[u8], coarse_ke: &[f64]) -> Self {
        let fine = Stencil::new(grid, elements.per_brick == 5);
        let brick_modulus = if elements.per_brick == 5 { vec![0.; grid.cells()] } else { Vec::new() };
        let mut levels = Vec::<Level>::with_capacity(coarse_ke.len() / 576);
        let mut nested = true;
        for ke in coarse_ke.chunks_exact(576) {
            let coarse = grid.coarse().unwrap();
            nested &= grid.0.iter().all(|n| n % 2 == 0);
            let galerkin = nested && (elements.per_brick == 1 || !levels.is_empty());
            let n = coarse.nodes() * 3;
            let mut clamped = vec![0; n];
            let transfer = Transfer::new(grid, coarse, levels.last().map_or(fixed, |l| &l.fixed), &mut clamped);
            levels.push(Level {
                transfer, aggregation: Aggregation::new(grid, coarse), fixed: clamped,
                elements: Elements::structured(coarse, ke, &[]), smoother: Stencil::new(coarse, false),
                modulus: vec![0.; coarse.cells()], rhs: vec![0.; n], solution: vec![0.; n], galerkin,
            });
            grid = coarse;
            // A banded solve on a larger coarse grid can replace another
            // approximate correction when its fill fits the memory budget.
            if levels.len() >= 2 && Cholesky::bytes_for(grid)
                .is_some_and(|bytes| bytes / fine.grid.nodes() <= EARLY_FACTOR_BYTES_PER_NODE) {
                break;
            }
        }
        levels.shrink_to_fit();
        let children = levels.first().filter(|l| l.galerkin).map(|_| Box::new(std::array::from_fn(|i| {
            project_child(elements.matrix(0), &child_weights(i), [false; 24])
        })));
        Self { fine, fine_rhs: vec![0.; fixed.len()], fine_solution: vec![0.; fixed.len()], fine_delta: vec![0.; fixed.len()],
            brick_modulus, levels, children, direct: Cholesky::new(grid) }
    }

    pub fn prepare(&mut self, elements: &Elements, fixed: &[u8], modulus: &[f64]) {
        self.fine.blocks.fill([0.; 9]);
        for (e, &scale) in modulus.iter().enumerate() {
            if scale != 0. { self.fine.assemble(elements.connectivity(e), elements.matrix(e), scale); }
        }
        self.fine.finish(fixed);
        let mut modulus = if self.brick_modulus.is_empty() {
            modulus
        } else {
            for (value, tets) in self.brick_modulus.iter_mut().zip(modulus.chunks_exact(5)) {
                *value = tets[0] / 3. + tets[1] / 6. + tets[2] / 6. + tets[3] / 6. + tets[4] / 6.;
            }
            &self.brick_modulus[..]
        };
        let mut levels = self.levels.as_mut_slice();
        let mut previous: Option<&Stencil> = None;
        while let Some((level, rest)) = levels.split_first_mut() {
            let smoother = &mut level.smoother;
            level.aggregation.apply(modulus, &mut level.modulus);
            smoother.blocks.fill([0.; 9]);
            if level.galerkin {
                if let Some(fine) = previous {
                    smoother.project_blocks(fine, &level.transfer);
                } else {
                    smoother.project_children(&level.elements, elements, self.fine.grid, fixed, modulus, self.children.as_ref().unwrap());
                }
            } else {
                for (e, &scale) in level.modulus.iter().enumerate() {
                    if scale != 0. { smoother.assemble(level.elements.connectivity(e), level.elements.matrix(e), scale); }
                }
            }
            smoother.finish(&level.fixed);
            previous = Some(smoother);
            modulus = &level.modulus;
            levels = rest;
        }
        if let (Some(last), Some(direct)) = (self.levels.last(), self.direct.as_mut()) {
            last.smoother.factor(direct);
        }
    }

    pub fn apply(&mut self, rhs: &[f64], output: &mut [f64]) {
        for (value, &r) in self.fine_rhs.iter_mut().zip(rhs) { *value = r as Real; }
        Self::cycle(&mut self.levels, &self.fine, &self.fine_rhs, &mut self.fine_solution, self.direct.as_mut(), &mut self.fine_delta);
        for (out, &value) in output.iter_mut().zip(&self.fine_solution) { *out = value as f64; }
    }

    fn cycle(levels: &mut [Level], smoother: &Stencil, rhs: &[Real], output: &mut [Real], direct: Option<&mut Cholesky>, scratch: &mut [Real]) {
        if let Some((coarse, rest)) = levels.split_first_mut() {
            smoother.forward_zero(rhs, output);
            let delta = &mut scratch[..rhs.len()];
            smoother.relax::<true>(rhs, output, Some(delta));
            coarse.transfer.restrict(smoother, delta, &mut coarse.rhs, &coarse.smoother.inverse);
            Self::cycle(rest, &coarse.smoother, &coarse.rhs, &mut coarse.solution, direct, scratch);
            coarse.transfer.prolong(&coarse.solution, &smoother.inverse, output);
            smoother.relax::<false>(rhs, output, None);
            smoother.relax::<false>(rhs, output, None);
        } else if !direct.is_some_and(|factor| factor.solve(rhs, output)) {
            smoother.forward_zero(rhs, output);
            smoother.relax::<false>(rhs, output, None);
            for _ in 1..32 {
                smoother.relax::<true>(rhs, output, None);
                smoother.relax::<false>(rhs, output, None);
            }
        }
    }
}
