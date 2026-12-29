//! Three full-resolution GrabCut updates. Fixed labels cost 450 to flip, more
//! than all eight incident links combined (at most 342). Their links become
//! unary costs on the undecided band. The full crop still determines contrast
//! and both color models.
use anyhow::{ensure, Result};
use opencv::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering};

#[repr(C)]
struct Edge {
    i: i32,
    j: i32,
    weight: f64,
}
extern "C" {
    fn hopbox_cluster_draws(first: *mut u32, fractions: *mut f64);
    fn hopbox_solve_band(n: i32, t: *const f64, m: i32, e: *const Edge, out: *mut u8) -> i32;
}

#[derive(Default, Clone, Copy)]
struct Sum {
    n: u32,
    x: [f64; 3],
    pairs: [f64; 6],
}
impl Sum {
    fn add(&mut self, [x, y, z]: [f64; 3], n: u32) {
        self.n += n;
        for (a, v) in self.x.iter_mut().zip([x, y, z]) {
            *a += v * n as f64;
        }
        for (a, v) in self
            .pairs
            .iter_mut()
            .zip([x * x, x * y, x * z, y * y, y * z, z * z])
        {
            *a += v * n as f64;
        }
    }
}
#[derive(Default, Clone, Copy)]
struct Gaussian {
    mu: [f64; 3],
    inv: [f64; 6],
    scale: f64,
    mix: f64,
}
impl Gaussian {
    fn new(mu: [f64; 3], [mut a, b, c, mut d, e, mut f]: [f64; 6], mix: f64) -> Result<Self> {
        if mix == 0. {
            return Ok(Self::default());
        }
        let det = |a: f64, d: f64, f: f64| {
            a * (d * f - e * e) - b * (b * f - e * c) + c * (b * e - d * c)
        };
        if det(a, d, f) <= 1e-6 {
            a += 0.01;
            d += 0.01;
            f += 0.01;
        }
        let vol = det(a, d, f);
        ensure!(vol.is_finite() && vol > f64::EPSILON, "Invalid covariance");
        let inv = [
            d * f - e * e,
            c * e - b * f,
            b * e - c * d,
            a * f - c * c,
            b * c - a * e,
            a * d - b * b,
        ]
        .map(|v| v * (1. / vol));
        Ok(Self {
            mu,
            inv,
            scale: vol.sqrt().recip(),
            mix,
        })
    }
    #[inline(always)]
    fn probability(&self, p: [f64; 3]) -> f64 {
        let [a, b, c, d, e, f] = self.inv;
        let (x, y, z) = (p[0] - self.mu[0], p[1] - self.mu[1], p[2] - self.mu[2]);
        let dist =
            x * (a * x + b * y + c * z) + y * (b * x + d * y + e * z) + z * (c * x + e * y + f * z);
        self.scale * (-0.5 * dist).exp()
    }
}
type Model = [Gaussian; 5];
struct Color {
    rgb: [f64; 3],
    counts: [u32; 2],
    cost: [f64; 2],
    band: bool,
}
fn learn(colors: &[Color], old: &Model, side: usize) -> Result<Model> {
    let mut group = [Sum::default(); 5];
    let mut total = 0;
    for c in colors {
        let n = c.counts[side];
        if n == 0 {
            continue;
        }
        let mut best = 0;
        let mut top = 0.;
        for (k, g) in old.iter().enumerate() {
            let v = g.probability(c.rgb);
            if v > top {
                best = k;
                top = v;
            }
        }
        group[best].add(c.rgb, n);
        total += n;
    }
    ensure!(total > 0, "Empty model");
    from_moments(group, total)
}
fn from_moments(group: [Sum; 5], total: u32) -> Result<Model> {
    let mut model = Model::default();
    for (g, s) in model.iter_mut().zip(group) {
        if s.n == 0 {
            continue;
        }
        let r = 1. / s.n as f64;
        let mu = s.x.map(|v| v * r);
        let [x, y, z] = mu;
        let outer = [x * x, x * y, x * z, y * y, y * z, z * z];
        let cov = std::array::from_fn(|k| s.pairs[k] * r - outer[k]);
        *g = Gaussian::new(mu, cov, s.n as f64 / total as f64)?;
    }
    Ok(model)
}

#[inline(always)]
fn distance(img: &[u8], i: usize, j: usize) -> u32 {
    let a = 3 * i;
    let b = 3 * j;
    let d = |k: usize| img[a + k] as i32 - img[b + k] as i32;
    (d(0) * d(0) + d(1) * d(1) + d(2) * d(2)) as u32
}
fn beta(img: &[u8], w: usize, h: usize) -> f64 {
    let mut sum = 0u64;
    for x in 1..w {
        sum += distance(img, x, x - 1) as u64;
    }
    for y in 1..h {
        let j = y * w;
        sum += (distance(img, j, j - w) + distance(img, j, j - w + 1)) as u64;
        for i in j + 1..j + w {
            sum += (distance(img, i, i - 1) + distance(img, i, i - w - 1) + distance(img, i, i - w))
                as u64;
            if i + 1 < j + w {
                sum += distance(img, i, i - w + 1) as u64;
            }
        }
    }
    if sum == 0 {
        0.
    } else {
        1. / (2. * sum as f64 / (4 * w * h - 3 * (w + h) + 2) as f64)
    }
}

// Reuse the distance of each colour but preserve the original row-major
// sequence for random draws and the single-precision centroid reductions.
fn seed(colors: &[Color], order: &[u32], side: usize, first: u32, draws: &[f64]) -> Result<Model> {
    ensure!(order.len() >= 5, "Insufficient samples");
    let points: Vec<_> = colors.iter().map(|c| c.rgb.map(|v| v as f32)).collect();
    let counts: Vec<_> = colors.iter().map(|c| c.counts[side]).collect();
    let dist = |p: [f32; 3], q: [f32; 3]| {
        let [x, y, z] = [p[0] - q[0], p[1] - q[1], p[2] - q[2]];
        x * x + y * y + z * z
    };
    let mut centers = [points[order[first as usize % order.len()] as usize]; 5];
    let mut min_d: Vec<_> = points.iter().map(|&p| dist(p, centers[0]) as u32).collect();
    let mut sum: u64 = min_d
        .iter()
        .zip(&counts)
        .map(|(&d, &n)| d as u64 * n as u64)
        .sum();
    let mut next = vec![0; colors.len()];
    let mut winner = next.clone();
    for k in 1..5 {
        let mut best = u64::MAX;
        for z in &draws[3 * (k - 1)..3 * k] {
            let mut target = (*z * sum as f64).ceil() as i64;
            let mut index = order[order.len() - 1];
            for &i in order {
                target -= min_d[i as usize] as i64;
                if target <= 0 {
                    index = i;
                    break;
                }
            }
            let q = points[index as usize];
            let mut score = 0u64;
            for (((o, &n), &p), &d) in next.iter_mut().zip(&counts).zip(&points).zip(&min_d) {
                *o = d.min(dist(p, q) as u32);
                score += *o as u64 * n as u64;
            }
            if score < best {
                best = score;
                centers[k] = q;
                std::mem::swap(&mut winner, &mut next);
            }
        }
        sum = best;
        std::mem::swap(&mut min_d, &mut winner);
    }
    let mut labels = vec![0u8; points.len()];
    for _ in 0..9 {
        for (i, &p) in points.iter().enumerate() {
            if counts[i] == 0 {
                continue;
            }
            let mut d = dist(p, centers[0]);
            let mut index = 0;
            for (k, &q) in centers.iter().enumerate().skip(1) {
                let s = dist(p, q);
                if s < d {
                    index = k;
                    d = s;
                }
            }
            labels[i] = index as u8;
        }
        let mut sums = [[0f32; 3]; 5];
        let mut n = [0usize; 5];
        for &i in order {
            let k = labels[i as usize] as usize;
            let p = points[i as usize];
            n[k] += 1;
            for j in 0..3 {
                sums[k][j] += p[j];
            }
        }
        ensure!(!n.contains(&0), "Empty cluster");
        let updated = std::array::from_fn(|k| sums[k].map(|v| v * (1f32 / n[k] as f32)));
        if updated == centers {
            break;
        }
        centers = updated;
    }
    let mut sums = [Sum::default(); 5];
    for (i, c) in colors.iter().enumerate() {
        sums[labels[i] as usize].add(c.rgb, counts[i]);
    }
    from_moments(sums, order.len() as u32)
}

pub(super) fn solve(img: &Mat, labels: &mut Mat, stop: &AtomicBool) -> Result<()> {
    let (w, h) = (img.cols() as usize, img.rows() as usize);
    let src = img.data_bytes()?;
    let seeds = labels.data_bytes_mut()?;
    ensure!(
        w >= 2 && h >= 2 && seeds.len() == w * h && src.len() == 3 * w * h,
        "Invalid input"
    );
    let b = beta(src, w, h);
    let cap = (w * h * 2).next_power_of_two();
    let mut slots = vec![0u32; cap];
    let mut colors = Vec::<Color>::with_capacity(w * h / 6);
    let mut index = vec![-1i32; w * h];
    let mut ordered = [Vec::new(), Vec::new()];
    let mut pixels = Vec::with_capacity(w * h / 7);
    for (i, &kind) in seeds.iter().enumerate() {
        ensure!(kind <= 3, "Invalid GrabCut label");
        let p = &src[i * 3..i * 3 + 3];
        let key = u32::from_le_bytes([p[0], p[1], p[2], 0]);
        let mut bucket = (key.wrapping_mul(2654435769) >> (32 - cap.trailing_zeros())) as usize;
        let rgb = [p[0] as f64, p[1] as f64, p[2] as f64];
        while slots[bucket] != 0 && colors[slots[bucket] as usize - 1].rgb != rgb {
            bucket = (bucket + 1) & (cap - 1);
        }
        if slots[bucket] == 0 {
            colors.push(Color {
                rgb,
                counts: [0; 2],
                cost: [0.; 2],
                band: false,
            });
            slots[bucket] = colors.len() as u32;
        }
        let k = slots[bucket] as usize - 1;
        colors[k].counts[(kind & 1) as usize] += 1;
        ordered[(kind & 1) as usize].push(k as u32);
        if kind >= 2 {
            colors[k].band = true;
            index[i] = pixels.len() as i32;
            pixels.push((i, k));
        }
    }
    drop(slots);
    let mut models = {
        let mut first = [0u32; 2];
        let mut draws = [0f64; 24];
        // SAFETY: the native RNG writes two indices and exactly 24 fractions.
        unsafe { hopbox_cluster_draws(first.as_mut_ptr(), draws.as_mut_ptr()) };
        [
            seed(&colors, &ordered[0], 0, first[0], &draws[..12])?,
            seed(&colors, &ordered[1], 1, first[1], &draws[12..])?,
        ]
    };
    drop(ordered);
    let n = pixels.len();
    let mut bias = vec![[0.; 2]; n];
    let mut edges = Vec::with_capacity(n * 4);
    for (node, &(i, _)) in pixels.iter().enumerate() {
        let (x, y) = (i % w, i / w);
        for dy in -1isize..=1 {
            for dx in -1isize..=1 {
                let a = x.wrapping_add_signed(dx);
                let c = y.wrapping_add_signed(dy);
                if a >= w || c >= h {
                    continue;
                }
                let j = c * w + a;
                let other = index[j];
                if other >= node as i32 {
                    continue;
                }
                let mult = if dx == 0 || dy == 0 {
                    50.
                } else {
                    50. / (2f32.sqrt() as f64)
                };
                let weight = mult * (-b * distance(src, i, j) as f64).exp();
                if other < 0 {
                    // A fixed foreground neighbour penalises background, and vice versa.
                    bias[node][seeds[j] as usize] += weight;
                } else {
                    edges.push(Edge {
                        i: node as i32,
                        j: other,
                        weight,
                    });
                }
            }
        }
    }
    ensure!(
        n > 0 && !edges.is_empty() && edges.len() < i32::MAX as usize / 2,
        "Invalid graph"
    );
    drop(index);
    let mut costs = vec![[0.; 2]; n];
    let mut mask = vec![0u8; n];
    for _ in 0..super::ITERATIONS {
        ensure!(!stop.load(Ordering::Relaxed), "Stopped");
        for (side, model) in models.iter_mut().enumerate() {
            *model = learn(&colors, model, side)?;
        }
        for c in &mut colors {
            if c.band {
                for (side, model) in models.iter().enumerate() {
                    let p = model
                        .iter()
                        .map(|g| g.mix * g.probability(c.rgb))
                        .sum::<f64>();
                    ensure!(p.is_finite() && p > 0., "Degenerate color probability");
                    c.cost[side] = -p.ln();
                }
            }
        }
        for (term, (&(.., k), prior)) in costs.iter_mut().zip(pixels.iter().zip(&bias)) {
            *term = [colors[k].cost[0] + prior[1], colors[k].cost[1] + prior[0]];
        }
        // SAFETY: costs has two doubles and mask has one byte per vertex.
        // Edge uses C layout and only indexes this dense vertex array. The
        // native solver borrows all three arrays only for this call.
        let result = unsafe {
            hopbox_solve_band(
                n as i32,
                costs.as_ptr().cast(),
                edges.len() as i32,
                edges.as_ptr(),
                mask.as_mut_ptr(),
            )
        };
        ensure!(result != -2, "Out of memory in GrabCut");
        ensure!(result == 0, "Graph solve failed");
        for (&(i, k), &value) in pixels.iter().zip(&mask) {
            let from = (seeds[i] & 1) as usize;
            let to = value as usize;
            if from != to {
                colors[k].counts[from] -= 1;
                colors[k].counts[to] += 1;
                seeds[i] = value + 2;
            }
        }
    }
    Ok(())
}
