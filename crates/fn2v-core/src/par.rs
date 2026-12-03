use std::thread;

pub fn threads() -> usize {
    thread::available_parallelism().map_or(1, |n| n.get())
}

// out[i] = f(input[i]), split over threads.
pub fn map<T: Sync, U: Copy + Default + Send>(input: &[T], f: impl Fn(&T) -> U + Sync) -> Vec<U> {
    let mut out = vec![U::default(); input.len()];
    let size = input.len().div_ceil(threads()).max(1 << 16);
    thread::scope(|s| {
        for (i, o) in input.chunks(size).zip(out.chunks_mut(size)) {
            let f = &f;
            s.spawn(move || {
                for (x, y) in i.iter().zip(o) {
                    *y = f(x);
                }
            });
        }
    });
    out
}

// Calls f on each chunk of `input` in parallel.
pub fn for_chunks<T: Sync>(input: &[T], f: impl Fn(&[T]) + Sync) {
    let size = input.len().div_ceil(threads()).max(1 << 16);
    thread::scope(|s| {
        for chunk in input.chunks(size) {
            let f = &f;
            s.spawn(move || f(chunk));
        }
    });
}
