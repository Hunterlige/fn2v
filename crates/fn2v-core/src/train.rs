use std::sync::LazyLock;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use crate::graph::{AliasEntry, Csr, build_alias, sample_alias};
use crate::kernel::{add_into, axpy_pair, dots, update};
use crate::rng::Rng;
use crate::walk::Sampler;

pub struct Config {
    pub walk_length: usize,
    pub window: usize,
    pub negative: usize,
    pub ns_exponent: f32,
    pub shared_negatives: bool,
    pub alpha: f32,
    pub min_alpha: f32,
    pub epochs: usize,
    pub chunk: usize,
}

// Negatives are drawn with probability proportional to in_strength^exponent, word2vec's count^0.75 with
// the expected walk visits of a node standing in for its count: a walk enters v along an edge into v, so
// visits scale with the weighted in-degree (exactly so on undirected graphs, where it is the stationary
// distribution). Nodes no edge enters are never drawn unless the exponent is 0.
pub enum Negatives {
    Uniform(u32),
    Alias(Vec<AliasEntry>),
}

impl Negatives {
    pub fn new(csr: &Csr, exponent: f32) -> Self {
        let n = csr.n();
        if exponent == 0.0 {
            return Self::Uniform(n as u32);
        }
        let strength = in_strength(csr);
        if strength.iter().all(|&s| s == 0.0) {
            return Self::Uniform(n as u32);
        }
        let weights: Vec<f32> = strength
            .iter()
            .map(|&s| {
                if s > 0.0 {
                    s.powf(exponent as f64) as f32
                } else {
                    0.0
                }
            })
            .collect();
        let mut table = vec![AliasEntry::default(); n];
        build_alias(&weights, &mut table);
        Self::Alias(table)
    }

    #[inline(always)]
    pub fn sample(&self, rng: &mut Rng) -> u32 {
        match self {
            Self::Uniform(n) => rng.below(*n),
            Self::Alias(table) => sample_alias(table, rng) as u32,
        }
    }
}

fn in_strength(csr: &Csr) -> Vec<f64> {
    let mut strength = vec![0f64; csr.n()];
    for (slot, &v) in csr.indices.iter().enumerate() {
        strength[v as usize] += csr.weight(slot) as f64;
    }
    strength
}

#[derive(Default, Clone, Copy)]
pub struct Work {
    pub walks: u64,
    pub tokens: u64,
}

// Hogwild (Recht et al. 2011): threads update shared rows without locks. Races are benign by design, so
// rows are only touched through raw pointers, never through references that would claim exclusivity.
#[derive(Clone, Copy)]
struct Rows {
    ptr: *mut f32,
    stride: usize,
}

unsafe impl Send for Rows {}
unsafe impl Sync for Rows {}

impl Rows {
    #[inline(always)]
    fn row(self, i: u32) -> *mut f32 {
        unsafe { self.ptr.add(i as usize * self.stride) }
    }
}

// Per-thread copies of the most visited syn1neg rows. On skewed weighted graphs a few nodes take most
// negative draws and most centers, and with every thread writing their rows the cache lines bounce
// between cores: POS stopped scaling at 4 workers. Each thread trains its own copy and adds its delta to
// the shared row after every walk. Flushing every 8 walks instead already cost 0.027 micro-F1 on POS.
const HOT_ROWS: usize = 16;

struct Hot {
    slot: Vec<u32>,
    nodes: Vec<u32>,
}

impl Hot {
    fn new(csr: &Csr, count: usize) -> Self {
        let strength = in_strength(csr);
        let mut nodes: Vec<u32> = (0..csr.n() as u32).collect();
        nodes.sort_by(|&a, &b| strength[b as usize].total_cmp(&strength[a as usize]));
        nodes.truncate(count);
        let mut slot = vec![u32::MAX; csr.n()];
        for (k, &v) in nodes.iter().enumerate() {
            slot[v as usize] = k as u32;
        }
        Self { slot, nodes }
    }
}

struct HotCopy {
    local: Vec<f32>,
    base: Vec<f32>,
}

impl HotCopy {
    fn new(hot: &Hot, syn1: Rows, width: usize) -> Self {
        let len = hot.nodes.len() * syn1.stride;
        let mut copy = Self {
            local: vec![0.0; len],
            base: vec![0.0; len],
        };
        copy.flush(hot, syn1, width, 0);
        copy
    }

    // Writes back the rows in `dirty` and reloads every row, so untouched copies pick up other threads'
    // updates too.
    fn flush(&mut self, hot: &Hot, syn1: Rows, width: usize, dirty: u16) {
        for (k, &v) in hot.nodes.iter().enumerate() {
            let shared = syn1.row(v);
            let written = dirty & (1 << k) != 0;
            let local = &mut self.local[k * syn1.stride..][..width];
            let base = &mut self.base[k * syn1.stride..][..width];
            for d in 0..width {
                let mut x = unsafe { *shared.add(d) };
                if written {
                    x += local[d] - base[d];
                    unsafe { *shared.add(d) = x };
                }
                local[d] = x;
                base[d] = x;
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Syn1<'a> {
    shared: Rows,
    slot: &'a [u32],
    local: *mut f32,
}

impl Syn1<'_> {
    #[inline(always)]
    fn row(self, i: u32) -> *mut f32 {
        match self.slot[i as usize] {
            u32::MAX => self.shared.row(i),
            k => unsafe { self.local.add(k as usize * self.shared.stride) },
        }
    }
}

struct Buffers {
    targets: Vec<(u32, f32)>,
    rows: Vec<*mut f32>,
    dots: Vec<f32>,
    // Rows with a nonzero gradient and their step g = alpha * (label - sigmoid).
    steps: Vec<(*mut f32, f32)>,
    // Whether the draw holds some negative more than once.
    repeats: bool,
    group: usize,
    neu1e: Vec<f32>,
    // Hot rows this walk wrote, as bits of their slots.
    dirty: u16,
    // The center's reduced window, drawn along with its shared negatives.
    reduced: usize,
}

impl Buffers {
    fn new(negative: usize, width: usize) -> Self {
        Self {
            targets: Vec::with_capacity(negative + 1),
            rows: Vec::with_capacity(negative + 1),
            dots: Vec::with_capacity(negative + 1),
            steps: Vec::with_capacity(negative + 1),
            repeats: false,
            group: 1,
            neu1e: vec![0.0; width],
            dirty: 0,
            reduced: 0,
        }
    }

    // Under shared negatives the targets serve every pair of the center's window, so their rows and the
    // dot product groups are set up here once instead of per pair.
    fn draw(
        &mut self,
        center: u32,
        negative: usize,
        negatives: &Negatives,
        syn1: Syn1,
        rng: &mut Rng,
    ) {
        self.targets.clear();
        self.targets.push((center, 1.0));
        self.repeats = false;
        for _ in 0..negative {
            let t = negatives.sample(rng);
            if t != center {
                self.repeats |= self.targets.iter().any(|&(u, _)| u == t);
                self.targets.push((t, 0.0));
            }
        }
        for &(t, _) in &self.targets {
            let k = syn1.slot[t as usize];
            if k != u32::MAX {
                self.dirty |= 1 << k;
            }
        }
        self.rows.clear();
        self.rows
            .extend(self.targets.iter().map(|&(t, _)| syn1.row(t)));
        self.dots.resize(self.rows.len(), 0.0);
        self.group = group_size(self.rows.len());
    }

    fn prefetch(&self, width: usize) {
        for &row in &self.rows {
            prefetch_row(row, width);
        }
    }
}

// Asks for a row's cache lines ahead of use. A hint only: it never faults and changes no result.
#[inline(always)]
fn prefetch_row(row: *const f32, width: usize) {
    for i in (0..width).step_by(16) {
        let p = row.wrapping_add(i);
        #[cfg(target_arch = "aarch64")]
        unsafe {
            std::arch::asm!("prfm pldl1keep, [{0}]", in(reg) p, options(nostack, readonly, preserves_flags));
        }
        #[cfg(target_arch = "x86_64")]
        unsafe {
            use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
            _mm_prefetch::<_MM_HINT_T0>(p as *const i8);
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        let _ = p;
    }
}

// NEON takes even groups of at most 4 for draws other than the default 6 rows, which `dots_all` scores in one
// pass. The portable kernel keeps 4 + 2: its 3-row pass runs at half speed, which made training 2x slower.
fn group_size(rows: usize) -> usize {
    if cfg!(target_arch = "aarch64") {
        rows.div_ceil(rows.div_ceil(4).max(1)).max(1)
    } else {
        4
    }
}

#[inline(always)]
unsafe fn dots_all(l1: *const f32, rows: &[*mut f32], width: usize, size: usize, out: &mut [f32]) {
    // The default draw: the center and 5 negatives, all distinct.
    if let (Ok(r), Ok(o)) = (
        <&[_; 6]>::try_from(rows),
        <&mut [_; 6]>::try_from(&mut *out),
    ) {
        unsafe {
            if cfg!(target_arch = "aarch64") {
                // One pass loads l1 once; its 24 accumulators still fit NEON's 32 registers. 8% faster
                // than 3 + 3 in isolation, with each row's sum in the same order.
                dots::<6>(l1, r, width, o);
            } else {
                dots::<4>(l1, &r[..4], width, &mut o[..4]);
                dots::<2>(l1, &r[4..], width, &mut o[4..]);
            }
        }
        return;
    }
    for (r, o) in rows.chunks(size).zip(out.chunks_mut(size)) {
        unsafe {
            match r.len() {
                4 => dots::<4>(l1, r, width, o),
                3 => dots::<3>(l1, r, width, o),
                2 => dots::<2>(l1, r, width, o),
                _ => dots::<1>(l1, r, width, o),
            }
        }
    }
}

const MAX_EXP: f32 = 6.0;
const SIGMOID_SIZE: usize = 1000;

// word2vec's sigmoid table, clamped to 0 and 1 outside (-MAX_EXP, MAX_EXP).
static SIGMOID: LazyLock<[f32; SIGMOID_SIZE]> = LazyLock::new(|| {
    std::array::from_fn(|i| {
        let e = ((i as f32 / SIGMOID_SIZE as f32 * 2.0 - 1.0) * MAX_EXP).exp();
        e / (e + 1.0)
    })
});

#[inline(always)]
fn sigmoid(table: &[f32; SIGMOID_SIZE], f: f32) -> f32 {
    if f >= MAX_EXP {
        1.0
    } else if f <= -MAX_EXP {
        0.0
    } else {
        let i = ((f + MAX_EXP) * (SIGMOID_SIZE as f32 / MAX_EXP / 2.0)) as usize;
        table[i.min(SIGMOID_SIZE - 1)]
    }
}

// Skip-gram with negative sampling, the same update as gensim's `fast_sentence_sg_neg`: the context row of
// syn0 predicts the center node against syn1neg.
#[allow(clippy::too_many_arguments)]
pub fn train(
    sampler: &Sampler,
    cfg: &Config,
    syn0: &mut [f32],
    syn1neg: &mut [f32],
    stride: usize,
    width: usize,
    thread_states: &mut [&mut [u64]],
    shuffle_state: &mut [u64],
) -> Work {
    let n = sampler.graph.csr.n();
    let syn0 = Rows {
        ptr: syn0.as_mut_ptr(),
        stride,
    };
    let syn1 = Rows {
        ptr: syn1neg.as_mut_ptr(),
        stride,
    };
    let total = n * cfg.epochs;
    let mut shuffle_rng = Rng::from_words(shuffle_state);
    let mut order: Vec<u32> = (0..n as u32).collect();
    let mut schedule: Vec<u32> = Vec::with_capacity(total);
    for _ in 0..cfg.epochs {
        for i in (1..n).rev() {
            order.swap(i, shuffle_rng.below(i as u32 + 1) as usize);
        }
        schedule.extend_from_slice(&order);
    }
    shuffle_rng.store(shuffle_state);
    drop(order);
    let negatives = &Negatives::new(&sampler.graph.csr, cfg.ns_exponent);
    let next = AtomicUsize::new(0);
    let threads = thread_states.len().max(1);
    // A single thread has no contention, and skipping the copies keeps seeded runs bit-identical.
    let hot = &Hot::new(&sampler.graph.csr, if threads > 1 { HOT_ROWS } else { 0 });
    let (schedule, next) = (&schedule, &next);

    // All epochs form one queue, so threads never wait at an epoch boundary, and chunks shrink to
    // remaining / (2 * threads) near the end (guided scheduling) so the last ones finish together.
    let claim = move || -> Option<(usize, usize)> {
        let mut lo = next.load(Ordering::Relaxed);
        loop {
            if lo >= total {
                return None;
            }
            let size = ((total - lo) / (2 * threads)).clamp(1, cfg.chunk);
            match next.compare_exchange_weak(lo, lo + size, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => return Some((lo, lo + size)),
                Err(cur) => lo = cur,
            }
        }
    };

    let results: Vec<Work> = thread::scope(|s| {
        let handles: Vec<_> = thread_states
            .iter_mut()
            .map(|state| {
                s.spawn(move || {
                    let mut rng = Rng::from_words(state);
                    let mut walk = Vec::with_capacity(cfg.walk_length);
                    let mut buf = Buffers::new(cfg.negative, width);
                    let mut ahead = Buffers::new(cfg.negative, width);
                    let mut w = Work::default();
                    let mut copy = HotCopy::new(hot, syn1, width);
                    while let Some((lo, hi)) = claim() {
                        let rows1 = Syn1 {
                            shared: syn1,
                            slot: &hot.slot,
                            local: copy.local.as_mut_ptr(),
                        };
                        for (pos, &start) in (lo..hi).zip(&schedule[lo..hi]) {
                            // The learning rate depends only on the walk's place in the schedule.
                            let progress = pos as f32 / total as f32;
                            let alpha = (cfg.alpha - (cfg.alpha - cfg.min_alpha) * progress)
                                .max(cfg.min_alpha);
                            sampler.walk(start, cfg.walk_length, &mut rng, &mut walk);
                            w.walks += 1;
                            w.tokens += walk.len() as u64;
                            train_walk(
                                &walk, cfg, alpha, negatives, syn0, rows1, width, &mut buf,
                                &mut ahead, &mut rng,
                            );
                            copy.flush(hot, syn1, width, buf.dirty | ahead.dirty);
                            buf.dirty = 0;
                            ahead.dirty = 0;
                        }
                    }
                    rng.store(state);
                    w
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    results.into_iter().fold(Work::default(), |a, r| Work {
        walks: a.walks + r.walks,
        tokens: a.tokens + r.tokens,
    })
}

// Shared negatives (Ji et al. 2016): the contexts in a center's window share one draw of negatives, so
// the window's pairs reuse K cached syn1neg rows instead of fetching K random rows per pair. Rows are
// still updated after every pair: summing a window's updates into one write was no faster here and cost
// accuracy, because every context pushed a negative before any of them had moved it. Without sharing,
// each pair draws its own, in the RNG order of gensim's per-pair loop.
#[allow(clippy::too_many_arguments)]
fn train_walk(
    walk: &[u32],
    cfg: &Config,
    alpha: f32,
    negatives: &Negatives,
    syn0: Rows,
    syn1: Syn1,
    width: usize,
    buf: &mut Buffers,
    ahead: &mut Buffers,
    rng: &mut Rng,
) {
    let table = &*SIGMOID;
    let draw_window = |rng: &mut Rng| cfg.window - rng.below(cfg.window as u32) as usize;
    if cfg.shared_negatives && !walk.is_empty() {
        buf.reduced = draw_window(rng);
        buf.draw(walk[0], cfg.negative, negatives, syn1, rng);
    }
    for (i, &center) in walk.iter().enumerate() {
        let reduced = if cfg.shared_negatives {
            buf.reduced
        } else {
            draw_window(rng)
        };
        let lo = i.saturating_sub(reduced);
        let hi = (i + reduced + 1).min(walk.len());
        // The next center's draw comes right after this one's in the RNG stream, as it would after this
        // window trains, so drawing it now changes nothing but gives its rows a window's time to arrive.
        if cfg.shared_negatives && i + 1 < walk.len() {
            ahead.reduced = draw_window(rng);
            ahead.draw(walk[i + 1], cfg.negative, negatives, syn1, rng);
            ahead.prefetch(width);
            prefetch_row(
                syn0.row(walk[(i + 1 + ahead.reduced).min(walk.len() - 1)]),
                width,
            );
        }
        for (j, &context) in walk.iter().enumerate().take(hi).skip(lo) {
            if j == i {
                continue;
            }
            if !cfg.shared_negatives {
                buf.draw(center, cfg.negative, negatives, syn1, rng);
            }
            let l1 = syn0.row(context);
            if buf.repeats {
                unsafe { train_pair_in_order(l1, syn1, width, alpha, buf) };
                continue;
            }
            unsafe { dots_all(l1, &buf.rows, width, buf.group, &mut buf.dots) };
            buf.steps.clear();
            for ((&(_, label), &row), &f) in buf.targets.iter().zip(&buf.rows).zip(&buf.dots) {
                // word2vec skips every saturated pair, which also drops the largest corrections: a
                // negative scored above MAX_EXP. Only pairs whose clamped gradient is zero are skipped.
                let err = label - sigmoid(table, f);
                if err != 0.0 {
                    buf.steps.push((row, err * alpha));
                }
            }
            if !buf.steps.is_empty() {
                unsafe { update(l1, &buf.steps, width) };
            }
        }
        if cfg.shared_negatives {
            std::mem::swap(buf, ahead);
        }
    }
}

// gensim's order, for draws that repeat a negative: each dot product sees the updates of the targets before
// it, so a repeated row is scored after its first push. The fused path would score both copies first. This
// keeps results bit-identical to the unfused kernel and costs under 1%.
#[inline(never)]
unsafe fn train_pair_in_order(
    l1: *mut f32,
    syn1: Syn1,
    width: usize,
    alpha: f32,
    buf: &mut Buffers,
) {
    let table = &*SIGMOID;
    let e = buf.neu1e.as_mut_ptr();
    buf.neu1e.fill(0.0);
    let mut f = [0f32];
    for &(target, label) in &buf.targets {
        let l2 = syn1.row(target);
        unsafe { dots::<1>(l1, &[l2], width, &mut f) };
        let err = label - sigmoid(table, f[0]);
        if err == 0.0 {
            continue;
        }
        unsafe { axpy_pair(l1, l2, e, err * alpha, width) };
    }
    unsafe { add_into(l1, e, width) };
}
