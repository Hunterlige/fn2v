use std::ops::{Deref, Range};
use std::sync::Arc;

use memmap2::Mmap;

use crate::rng::Rng;

// Element types a mapped cache file may hold: any bit pattern is a valid value.
pub trait Pod: Copy + Send + Sync + 'static {}
impl Pod for u8 {}
impl Pod for u32 {}
impl Pod for u64 {}
impl Pod for i64 {}
impl Pod for f32 {}
impl Pod for AliasEntry {}

// An array owned in memory or borrowed from a mapped cache file (see `cache.rs`). Deref is a plain
// pointer read so the walk loops see no difference between the two.
pub struct Buf<T: Pod> {
    ptr: *const T,
    len: usize,
    _owner: Owner<T>,
}

// Held only to keep the memory behind `ptr` alive.
#[allow(dead_code)]
enum Owner<T> {
    Vec(Vec<T>),
    Map(Arc<Mmap>),
}

unsafe impl<T: Pod> Send for Buf<T> {}
unsafe impl<T: Pod> Sync for Buf<T> {}

impl<T: Pod> Buf<T> {
    // Caller guarantees `offset` is aligned for T and `offset + len * size_of::<T>()` lies inside `map`.
    pub unsafe fn mapped(map: Arc<Mmap>, offset: usize, len: usize) -> Self {
        let ptr = unsafe { map.as_ptr().add(offset).cast() };
        Self {
            ptr,
            len,
            _owner: Owner::Map(map),
        }
    }
}

impl<T: Pod> Deref for Buf<T> {
    type Target = [T];

    #[inline(always)]
    fn deref(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl<T: Pod> From<Vec<T>> for Buf<T> {
    fn from(v: Vec<T>) -> Self {
        Self {
            ptr: v.as_ptr(),
            len: v.len(),
            _owner: Owner::Vec(v),
        }
    }
}

// Rows are sorted by neighbor id with duplicate edges merged (weights summed), like scipy's tocsr.
pub struct Csr {
    pub indptr: Buf<u64>,
    pub indices: Buf<u32>,
    pub weights: Option<Buf<f32>>,
}

impl Csr {
    pub fn n(&self) -> usize {
        self.indptr.len() - 1
    }

    pub fn m(&self) -> usize {
        self.indices.len()
    }

    #[inline(always)]
    pub fn range(&self, v: u32) -> Range<usize> {
        self.indptr[v as usize] as usize..self.indptr[v as usize + 1] as usize
    }

    #[inline(always)]
    pub fn degree(&self, v: u32) -> usize {
        (self.indptr[v as usize + 1] - self.indptr[v as usize]) as usize
    }

    #[inline(always)]
    pub fn weight(&self, slot: usize) -> f32 {
        self.weights.as_ref().map_or(1.0, |w| w[slot])
    }

    // Slot of the edge t -> x, if any.
    #[inline(always)]
    pub fn find(&self, t: u32, x: u32) -> Option<usize> {
        let r = self.range(t);
        let row = &self.indices[r.clone()];
        let pos = if row.len() <= 16 {
            row.iter().position(|&y| y == x)
        } else {
            row.binary_search(&x).ok()
        };
        pos.map(|i| r.start + i)
    }
}

// One column of an alias table. The probability and the alias sit side by side, so a draw from a table
// too large for the cache misses once instead of once per array.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct AliasEntry {
    pub prob: f32,
    pub alias: u32,
}

// Walker's alias method, one table per CSR row, aligned with `indices`. Aliases are row-local positions.
pub struct Alias {
    pub table: Buf<AliasEntry>,
}

impl Alias {
    pub fn for_rows(csr: &Csr, weights: &[f32]) -> Self {
        let mut table = vec![AliasEntry::default(); csr.m()];
        for v in 0..csr.n() as u32 {
            let r = csr.range(v);
            build_alias(&weights[r.clone()], &mut table[r]);
        }
        Self {
            table: table.into(),
        }
    }
}

// Vose's alias method. Weights must be non-negative with a positive sum.
pub fn build_alias(weights: &[f32], table: &mut [AliasEntry]) {
    let k = weights.len();
    if k == 0 {
        return;
    }
    let total: f64 = weights.iter().map(|&w| w as f64).sum();
    let mut scaled: Vec<f64> = weights
        .iter()
        .map(|&w| w as f64 * k as f64 / total)
        .collect();
    let mut small = Vec::new();
    let mut large = Vec::new();
    for (i, &s) in scaled.iter().enumerate() {
        if s < 1.0 {
            small.push(i)
        } else {
            large.push(i)
        }
    }
    while let (Some(&s), Some(&l)) = (small.last(), large.last()) {
        small.pop();
        table[s] = AliasEntry {
            prob: scaled[s] as f32,
            alias: l as u32,
        };
        scaled[l] -= 1.0 - scaled[s];
        if scaled[l] < 1.0 {
            large.pop();
            small.push(l);
        }
    }
    for i in small.into_iter().chain(large) {
        table[i] = AliasEntry {
            prob: 1.0,
            alias: i as u32,
        };
    }
}

#[inline(always)]
pub fn sample_alias(table: &[AliasEntry], rng: &mut Rng) -> usize {
    let i = rng.below(table.len() as u32) as usize;
    let e = table[i];
    if rng.next_f32() < e.prob {
        i
    } else {
        e.alias as usize
    }
}

pub struct Graph {
    pub csr: Csr,
    // First-order alias tables, present for weighted graphs.
    pub alias: Option<Alias>,
    // order[new_id] = input id. Nodes are relabeled by descending degree, ties in input order.
    pub order: Buf<u32>,
}

impl Graph {
    pub fn build(
        src: &[u32],
        dst: &[u32],
        weights: Option<&[f32]>,
        n: usize,
        directed: bool,
    ) -> Self {
        let mut degree = vec![0u64; n];
        for (&a, &b) in src.iter().zip(dst) {
            degree[a as usize] += 1;
            if !directed {
                degree[b as usize] += 1;
            }
        }
        let mut order: Vec<u32> = (0..n as u32).collect();
        order.sort_by_key(|&v| std::cmp::Reverse(degree[v as usize]));
        let mut rank = vec![0u32; n];
        for (new, &old) in order.iter().enumerate() {
            rank[old as usize] = new as u32;
        }

        let mut indptr = vec![0u64; n + 1];
        for (old, &d) in degree.iter().enumerate() {
            indptr[rank[old] as usize + 1] = d;
        }
        for i in 0..n {
            indptr[i + 1] += indptr[i];
        }
        let mut cursor = indptr.clone();
        let mut entries = vec![(0u32, 0f32); indptr[n] as usize];
        let mut push = |a: u32, b: u32, w: f32| {
            let c = &mut cursor[a as usize];
            entries[*c as usize] = (b, w);
            *c += 1;
        };
        for (i, (&a, &b)) in src.iter().zip(dst).enumerate() {
            let w = weights.map_or(1.0, |w| w[i]);
            let (a, b) = (rank[a as usize], rank[b as usize]);
            push(a, b, w);
            if !directed {
                push(b, a, w);
            }
        }

        let mut indices = Vec::with_capacity(entries.len());
        let mut merged_weights = Vec::with_capacity(entries.len());
        let mut new_indptr = vec![0u64; n + 1];
        for v in 0..n {
            let row = &mut entries[indptr[v] as usize..indptr[v + 1] as usize];
            row.sort_unstable_by_key(|e| e.0);
            for &(x, w) in row.iter() {
                if indices.len() as u64 > new_indptr[v] && *indices.last().unwrap() == x {
                    *merged_weights.last_mut().unwrap() += w;
                } else {
                    indices.push(x);
                    merged_weights.push(w);
                }
            }
            new_indptr[v + 1] = indices.len() as u64;
        }

        let csr = Csr {
            indptr: new_indptr.into(),
            indices: indices.into(),
            weights: weights.map(|_| merged_weights.into()),
        };
        let alias = csr.weights.as_ref().map(|w| Alias::for_rows(&csr, w));
        Self {
            csr,
            alias,
            order: order.into(),
        }
    }

    #[inline(always)]
    pub fn first_order_slot(&self, v: u32, rng: &mut Rng) -> usize {
        let r = self.csr.range(v);
        match &self.alias {
            None => r.start + rng.below(r.len() as u32) as usize,
            Some(a) => r.start + sample_alias(&a.table[r], rng),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merges_duplicates_and_relabels_by_degree() {
        // Node 2 has the highest degree, so it becomes 0.
        let g = Graph::build(
            &[0, 1, 2, 2, 0],
            &[2, 2, 3, 0, 2],
            Some(&[1.0, 2.0, 3.0, 4.0, 5.0]),
            4,
            false,
        );
        assert_eq!(*g.order, [2, 0, 1, 3]);
        assert_eq!(*g.csr.indptr, [0, 3, 4, 5, 6]);
        assert_eq!(*g.csr.indices, [1, 2, 3, 0, 0, 0]);
        assert_eq!(*g.csr.weights.unwrap(), [10.0, 2.0, 3.0, 10.0, 2.0, 3.0]);
    }

    #[test]
    fn alias_matches_weights() {
        let w = [1.0f32, 2.0, 3.0, 0.5, 3.5];
        let mut table = [AliasEntry::default(); 5];
        build_alias(&w, &mut table);
        let mut rng = Rng::from_words(&[1, 2, 3, 4]);
        let mut counts = [0u32; 5];
        let n = 1_000_000;
        for _ in 0..n {
            counts[sample_alias(&table, &mut rng)] += 1;
        }
        for (c, w) in counts.iter().zip(w) {
            let expected = w as f64 / 10.0;
            assert!((*c as f64 / n as f64 - expected).abs() < 0.003);
        }
    }
}
