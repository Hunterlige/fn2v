use std::collections::HashMap;
use std::hash::Hash;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

use ahash::RandomState;

use crate::par;

pub trait Id: Copy + Ord + Hash + Send + Sync {
    fn to_i128(self) -> i128;
    fn from_i128(v: i128) -> Self;
}

macro_rules! id {
    ($($t:ty),*) => {$(
        impl Id for $t {
            fn to_i128(self) -> i128 { self as i128 }
            fn from_i128(v: i128) -> Self { v as $t }
        }
    )*};
}
id!(i32, i64, u32, u64);

pub struct Interned<T> {
    pub names: Vec<T>,
    pub src: Vec<u32>,
    pub dst: Vec<u32>,
}

// Dense ids in sorted order of the names, as np.unique(..., return_inverse=True) gives.
pub fn intern_sorted<T: Id>(src: &[T], dst: &[T]) -> Result<Interned<T>, &'static str> {
    let (Some(min), Some(max)) = (
        src.iter().chain(dst).copied().min(),
        src.iter().chain(dst).copied().max(),
    ) else {
        return Ok(Interned {
            names: Vec::new(),
            src: Vec::new(),
            dst: Vec::new(),
        });
    };
    let (lo, range) = (min.to_i128(), max.to_i128() - min.to_i128() + 1);
    let total = (src.len() + dst.len()) as i128;
    if range <= (4 * total).max(1 << 16) {
        dense(src, dst, lo, range as usize)
    } else {
        sparse(src, dst)
    }
}

fn dense<T: Id>(src: &[T], dst: &[T], lo: i128, range: usize) -> Result<Interned<T>, &'static str> {
    let slot = |v: &T| (v.to_i128() - lo) as usize;
    let lut: Vec<AtomicU32> = (0..range).map(|_| AtomicU32::new(0)).collect();
    for side in [src, dst] {
        par::for_chunks(side, |c| {
            c.iter().for_each(|v| lut[slot(v)].store(1, Relaxed))
        });
    }
    let mut lut: Vec<u32> = lut.into_iter().map(AtomicU32::into_inner).collect();
    let mut names = Vec::new();
    for (i, x) in lut.iter_mut().enumerate() {
        if *x == 1 {
            *x = names.len() as u32;
            names.push(T::from_i128(lo + i as i128));
        }
    }
    if names.len() > u32::MAX as usize {
        return Err("more than 2**32 nodes");
    }
    let src = par::map(src, |v| lut[slot(v)]);
    let dst = par::map(dst, |v| lut[slot(v)]);
    Ok(Interned { names, src, dst })
}

fn sparse<T: Id>(src: &[T], dst: &[T]) -> Result<Interned<T>, &'static str> {
    let state = RandomState::with_seeds(3, 1, 4, 1);
    let mut ids: HashMap<T, u32, RandomState> = HashMap::with_hasher(state);
    for &v in src.iter().chain(dst) {
        ids.entry(v).or_insert(0);
    }
    if ids.len() > u32::MAX as usize {
        return Err("more than 2**32 nodes");
    }
    let mut names: Vec<T> = ids.keys().copied().collect();
    names.sort_unstable();
    for (i, v) in names.iter().enumerate() {
        *ids.get_mut(v).unwrap() = i as u32;
    }
    let src = par::map(src, |v| ids[v]);
    let dst = par::map(dst, |v| ids[v]);
    Ok(Interned { names, src, dst })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dense_and_sparse_agree() {
        let src = [7i64, -3, 7, 1_000_000_000_000];
        let dst = [-3i64, 42, 5, 7];
        let s = sparse(&src, &dst).unwrap();
        assert_eq!(s.names, [-3, 5, 7, 42, 1_000_000_000_000]);
        assert_eq!(s.src, [2, 0, 2, 4]);
        assert_eq!(s.dst, [0, 3, 1, 2]);
        let (a, b) = ([7i64, -3, 7], [-3i64, 42, 5]);
        let d = intern_sorted(&a, &b).unwrap();
        let s = sparse(&a, &b).unwrap();
        assert_eq!((d.names, d.src, d.dst), (s.names, s.src, s.dst));
    }
}
