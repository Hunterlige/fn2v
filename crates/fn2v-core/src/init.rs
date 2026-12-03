use std::sync::Mutex;
use std::thread;

use crate::rng::Rng;

const BLOCK_FLOATS: usize = 1 << 16;

// word2vec's initial vectors, (u - 0.5) / dim with u uniform in [0, 1), in the first `dim` of every `stride`
// floats. The matrix is cut into fixed blocks, block i drawing from the seed state jumped i times, so the
// result depends on neither the thread count nor the stride.
pub fn init_vectors(out: &mut [f32], dim: usize, stride: usize, seed: Rng, threads: usize) {
    let rows_per_block = (BLOCK_FLOATS / dim).max(1);
    let blocks: Vec<&mut [f32]> = out.chunks_mut(rows_per_block * stride).collect();
    let mut rng = seed;
    let work: Vec<(&mut [f32], Rng)> = blocks
        .into_iter()
        .map(|block| {
            let start = rng;
            rng.jump();
            (block, start)
        })
        .collect();
    let threads = threads.clamp(1, work.len().max(1));
    let queue = Mutex::new(work.into_iter());
    let scale = 1.0 / dim as f32;
    thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                loop {
                    let Some((block, mut rng)) = queue.lock().unwrap().next() else {
                        break;
                    };
                    fill(block, dim, stride, &mut rng, scale);
                }
            });
        }
    });
}

// Two 24-bit uniforms per 64-bit draw, taken in row-major order over the unpadded values.
fn fill(block: &mut [f32], dim: usize, stride: usize, rng: &mut Rng, scale: f32) {
    const UNIT: f32 = 1.0 / 16777216.0;
    let mut values = block.chunks_mut(stride).flat_map(|row| &mut row[..dim]);
    while let Some(a) = values.next() {
        match values.next() {
            Some(b) => {
                let x = rng.next_u64();
                *a = ((x >> 40) as f32 * UNIT - 0.5) * scale;
                *b = (((x >> 16) & 0xFF_FFFF) as f32 * UNIT - 0.5) * scale;
            }
            None => *a = (rng.next_f32() - 0.5) * scale,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn independent_of_thread_count() {
        let (n, dim) = (3000, 100);
        let seed = Rng::from_words(&[1, 2, 3, 4]);
        let mut one = vec![0.0; n * dim];
        let mut many = vec![0.0; n * dim];
        init_vectors(&mut one, dim, dim, seed, 1);
        init_vectors(&mut many, dim, dim, seed, 7);
        assert_eq!(one, many);
        let bound = 0.5 / dim as f32;
        assert!(one.iter().all(|&x| (-bound..bound).contains(&x)));
    }

    #[test]
    fn padding_keeps_values() {
        let (n, dim, stride) = (3000, 101, 128);
        let seed = Rng::from_words(&[1, 2, 3, 4]);
        let mut dense = vec![0.0; n * dim];
        let mut padded = vec![0.0; n * stride];
        init_vectors(&mut dense, dim, dim, seed, 3);
        init_vectors(&mut padded, dim, stride, seed, 5);
        for (d, p) in dense.chunks(dim).zip(padded.chunks(stride)) {
            assert_eq!(d, &p[..dim]);
            assert!(p[dim..].iter().all(|&x| x == 0.0));
        }
    }
}
