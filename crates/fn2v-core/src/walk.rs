use std::sync::Arc;
use std::thread;

use crate::graph::{Graph, build_alias, sample_alias};
use crate::rng::Rng;

// Precomputed 2nd-order tables cost 8 bytes per entry; one entry per (edge t -> v, neighbor x of v).
const PRECOMP_MAX_ENTRIES: u64 = 32 << 20;
// A global n x n adjacency bitset, used for the membership test on dense graphs.
const BITSET_MAX_BYTES: u64 = 16 << 20;
const BITSET_MIN_AVG_DEGREE: f64 = 32.0;

#[derive(Clone, Copy)]
pub struct Bias {
    pub inv_p: f32,
    pub inv_q: f32,
}

enum Membership {
    Sorted,
    Bitset(Vec<u64>),
}

enum Mode {
    // p = q = 1: the walk is first order.
    FirstOrder,
    // Per edge slot e = (t -> v), an alias table over v's neighbors at offsets[e]..offsets[e + 1].
    PreComp {
        offsets: Vec<u64>,
        prob: Vec<f32>,
        alias: Vec<u32>,
    },
    // Propose from the first-order distribution, accept with probability alpha / envelope. Every
    // neighbor but the previous node t has floor <= alpha <= envelope; t's bias 1/p may exceed the
    // envelope by `excess`, and that extra mass w(v, t) * excess is drawn directly instead of raising
    // the envelope for all neighbors.
    Rejection {
        membership: Membership,
        envelope: f32,
        floor: f32,
        excess: f32,
        // Sum of each node's out-edge weights; None on unweighted graphs, where it is the degree.
        row_weight: Option<Vec<f32>>,
    },
}

pub struct Sampler {
    pub graph: Arc<Graph>,
    bias: Bias,
    // node2vec+ (Liu et al. 2023): per-node noise thresholds, mean + gamma * std of the node's edge weights.
    thresholds: Option<Vec<f32>>,
    mode: Mode,
}

impl Sampler {
    // `forced` names a mode to use instead of the automatic choice (for tests and benchmarks).
    pub fn new(
        graph: Arc<Graph>,
        p: f32,
        q: f32,
        extend: bool,
        gamma: f32,
        forced: Option<&str>,
    ) -> Result<Self, String> {
        let bias = Bias {
            inv_p: 1.0 / p,
            inv_q: 1.0 / q,
        };
        let thresholds = extend.then(|| noise_thresholds(&graph, gamma));
        let mut sampler = Self {
            graph,
            bias,
            thresholds,
            mode: Mode::FirstOrder,
        };
        let csr = &sampler.graph.csr;
        let entries: u64 = csr.indices.iter().map(|&v| csr.degree(v) as u64).sum();
        let n = csr.n() as u64;
        let dense = csr.m() as f64 / n.max(1) as f64 >= BITSET_MIN_AVG_DEGREE;
        let bitset_fits = sampler.thresholds.is_none() && n * n / 8 <= BITSET_MAX_BYTES;
        let name = match forced {
            Some(name) => name,
            None if p == 1.0 && q == 1.0 => "first_order",
            None if entries <= PRECOMP_MAX_ENTRIES => "precomp",
            None if dense && bitset_fits => "rejection_bitset",
            None => "rejection",
        };
        let envelope = bias.inv_q.max(1.0);
        let floor = bias.inv_q.min(1.0);
        let excess = (bias.inv_p - envelope).max(0.0);
        let rejection = |membership| Mode::Rejection {
            membership,
            envelope,
            floor,
            excess,
            row_weight: row_weights(&sampler.graph),
        };
        sampler.mode = match name {
            "first_order" if p == 1.0 && q == 1.0 => Mode::FirstOrder,
            "precomp" => sampler.precompute(entries),
            "rejection" => rejection(Membership::Sorted),
            "rejection_bitset" if bitset_fits => {
                rejection(Membership::Bitset(adjacency_bitset(&sampler.graph)))
            }
            _ => {
                return Err(format!(
                    "mode {name:?} is unknown or does not apply to this graph and parameters"
                ));
            }
        };
        Ok(sampler)
    }

    pub fn mode_name(&self) -> &'static str {
        match &self.mode {
            Mode::FirstOrder => "first_order",
            Mode::PreComp { .. } => "precomp",
            Mode::Rejection {
                membership: Membership::Sorted,
                ..
            } => "rejection",
            Mode::Rejection {
                membership: Membership::Bitset(_),
                ..
            } => "rejection_bitset",
        }
    }

    fn has_edge(&self, membership: &Membership, t: u32, x: u32) -> bool {
        match membership {
            Membership::Sorted => self.graph.csr.find(t, x).is_some(),
            Membership::Bitset(bits) => {
                let i = t as usize * self.graph.csr.n() + x as usize;
                bits[i / 64] >> (i % 64) & 1 == 1
            }
        }
    }

    // Unnormalized 2nd-order bias for stepping t -> v -> x, where x is reached through slot vx.
    #[inline(always)]
    fn alpha(&self, membership: &Membership, t: u32, v: u32, x: u32, vx: usize) -> f32 {
        let Bias { inv_p, inv_q } = self.bias;
        if x == t {
            return inv_p;
        }
        let Some(th) = &self.thresholds else {
            return if self.has_edge(membership, t, x) {
                1.0
            } else {
                inv_q
            };
        };
        // Same rules as PecanPy's node2vec+ (`isnotin_extended`, `get_extended_normalized_probs`).
        let csr = &self.graph.csr;
        let w_tx = csr.find(t, x).map_or(0.0, |s| csr.weight(s));
        if w_tx > 0.0 && w_tx >= th[x as usize] {
            return 1.0;
        }
        if csr.weight(vx) < th[v as usize] {
            return inv_q.min(1.0);
        }
        let ratio = if w_tx > 0.0 {
            w_tx / th[x as usize]
        } else {
            0.0
        };
        inv_q + (1.0 - inv_q) * ratio
    }

    fn precompute(&self, entries: u64) -> Mode {
        let csr = &self.graph.csr;
        let mut offsets = Vec::with_capacity(csr.m() + 1);
        offsets.push(0u64);
        for &v in csr.indices.iter() {
            offsets.push(offsets.last().unwrap() + csr.degree(v) as u64);
        }
        let mut prob = vec![0f32; entries as usize];
        let mut alias = vec![0u32; entries as usize];

        // Split the nodes into contiguous chunks of about equal table size, one per thread.
        let threads = thread::available_parallelism().map_or(1, |n| n.get());
        let target = entries / threads as u64 + 1;
        let mut chunks = Vec::new();
        let (mut prob_rest, mut alias_rest) = (&mut prob[..], &mut alias[..]);
        let mut t0 = 0u32;
        for t in 0..csr.n() as u32 {
            let start = offsets[csr.indptr[t0 as usize] as usize];
            let end = offsets[csr.indptr[t as usize + 1] as usize];
            if end - start >= target || t as usize + 1 == csr.n() {
                let len = (end - start) as usize;
                let (p, pr) = prob_rest.split_at_mut(len);
                let (a, ar) = alias_rest.split_at_mut(len);
                chunks.push((t0..t + 1, start, p, a));
                prob_rest = pr;
                alias_rest = ar;
                t0 = t + 1;
            }
        }

        let membership = Membership::Sorted;
        thread::scope(|s| {
            for (nodes, base, prob, alias) in chunks {
                let (offsets, membership) = (&offsets, &membership);
                s.spawn(move || {
                    let mut weights = Vec::new();
                    for t in nodes {
                        for tv in csr.range(t) {
                            let v = csr.indices[tv];
                            weights.clear();
                            for vx in csr.range(v) {
                                let x = csr.indices[vx];
                                weights.push(csr.weight(vx) * self.alpha(membership, t, v, x, vx));
                            }
                            let lo = (offsets[tv] - base) as usize;
                            let hi = (offsets[tv + 1] - base) as usize;
                            build_alias(&weights, &mut prob[lo..hi], &mut alias[lo..hi]);
                        }
                    }
                });
            }
        });
        Mode::PreComp {
            offsets,
            prob,
            alias,
        }
    }

    // Fills `out` with a walk of at most `len` nodes. It stops early at a node without out-edges.
    pub fn walk(&self, start: u32, len: usize, rng: &mut Rng, out: &mut Vec<u32>) {
        let csr = &self.graph.csr;
        out.clear();
        if len == 0 {
            return;
        }
        out.push(start);
        if len == 1 || csr.degree(start) == 0 {
            return;
        }
        let mut slot = self.graph.first_order_slot(start, rng);
        out.push(csr.indices[slot]);
        while out.len() < len {
            let v = csr.indices[slot];
            let r = csr.range(v);
            if r.is_empty() {
                return;
            }
            slot = match &self.mode {
                Mode::FirstOrder => self.graph.first_order_slot(v, rng),
                Mode::PreComp {
                    offsets,
                    prob,
                    alias,
                } => {
                    let t = (offsets[slot] as usize)..(offsets[slot + 1] as usize);
                    r.start + sample_alias(&prob[t.clone()], &alias[t], rng)
                }
                Mode::Rejection {
                    membership,
                    envelope,
                    floor,
                    excess,
                    row_weight,
                } => {
                    let t = out[out.len() - 2];
                    let (back, back_mass) = match (*excess > 0.0).then(|| csr.find(v, t)).flatten()
                    {
                        Some(vt) => (vt, csr.weight(vt) * excess),
                        None => (0, 0.0),
                    };
                    let row = row_weight
                        .as_ref()
                        .map_or(r.len() as f32, |w| w[v as usize]);
                    let mass = back_mass + envelope * row;
                    loop {
                        if back_mass > 0.0 && rng.next_f32() * mass < back_mass {
                            break back;
                        }
                        let vx = self.graph.first_order_slot(v, rng);
                        let x = csr.indices[vx];
                        let u = rng.next_f32() * envelope;
                        let accept = if x == t {
                            u < self.bias.inv_p
                        } else {
                            u < *floor || u < self.alpha(membership, t, v, x, vx)
                        };
                        if accept {
                            break vx;
                        }
                    }
                }
            };
            out.push(csr.indices[slot]);
        }
    }
}

fn noise_thresholds(graph: &Graph, gamma: f32) -> Vec<f32> {
    let csr = &graph.csr;
    (0..csr.n() as u32)
        .map(|v| {
            let r = csr.range(v);
            if r.is_empty() {
                return 0.0;
            }
            let k = r.len() as f64;
            let mean = r.clone().map(|s| csr.weight(s) as f64).sum::<f64>() / k;
            let var = r
                .map(|s| (csr.weight(s) as f64 - mean).powi(2))
                .sum::<f64>()
                / k;
            (mean + gamma as f64 * var.sqrt()).max(0.0) as f32
        })
        .collect()
}

fn row_weights(graph: &Graph) -> Option<Vec<f32>> {
    let csr = &graph.csr;
    csr.weights.as_ref()?;
    Some(
        (0..csr.n() as u32)
            .map(|v| csr.range(v).map(|s| csr.weight(s) as f64).sum::<f64>() as f32)
            .collect(),
    )
}

fn adjacency_bitset(graph: &Graph) -> Vec<u64> {
    let csr = &graph.csr;
    let n = csr.n();
    let mut bits = vec![0u64; (n * n).div_ceil(64)];
    for t in 0..n as u32 {
        for s in csr.range(t) {
            let i = t as usize * n + csr.indices[s] as usize;
            bits[i / 64] |= 1 << (i % 64);
        }
    }
    bits
}
