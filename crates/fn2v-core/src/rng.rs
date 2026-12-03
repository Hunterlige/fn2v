// xoshiro256++ (Blackman & Vigna). The state is seeded on the Python side (fn2v/rng.py).
#[derive(Clone, Copy)]
pub struct Rng {
    s: [u64; 4],
}

impl Rng {
    pub fn from_words(words: &[u64]) -> Self {
        Self {
            s: [words[0], words[1], words[2], words[3]],
        }
    }

    pub fn store(&self, words: &mut [u64]) {
        words[..4].copy_from_slice(&self.s);
    }

    #[inline(always)]
    pub fn next_u64(&mut self) -> u64 {
        let s = &mut self.s;
        let result = s[0].wrapping_add(s[3]).rotate_left(23).wrapping_add(s[0]);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        result
    }

    #[inline(always)]
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / 9007199254740992.0)
    }

    #[inline(always)]
    pub fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 * (1.0 / 16777216.0)
    }

    // Advances 2**128 steps, so states that differ by jumps give non-overlapping streams.
    pub fn jump(&mut self) {
        const JUMP: [u64; 4] = [
            0x180ec6d33cfd0aba,
            0xd5a61266f0c9392c,
            0xa9582618e03fc9aa,
            0x39abdc4529b1661c,
        ];
        let mut t = [0u64; 4];
        for word in JUMP {
            for b in 0..64 {
                if word & (1 << b) != 0 {
                    for (t, s) in t.iter_mut().zip(self.s) {
                        *t ^= s;
                    }
                }
                self.next_u64();
            }
        }
        self.s = t;
    }

    // Lemire's nearly divisionless bounded integer on the top 32 bits; n must be in [1, 2**32).
    #[inline(always)]
    pub fn below(&mut self, n: u32) -> u32 {
        let bound = n as u64;
        let mut m = (self.next_u64() >> 32) * bound;
        let mut low = m & 0xFFFF_FFFF;
        if low < bound {
            let threshold = (0x1_0000_0000 - bound) % bound;
            while low < threshold {
                m = (self.next_u64() >> 32) * bound;
                low = m & 0xFFFF_FFFF;
            }
        }
        (m >> 32) as u32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_value() {
        let mut r = Rng::from_words(&[1, 2, 3, 4]);
        assert_eq!(r.next_u64(), 41943041);
    }

    #[test]
    fn below_in_range() {
        let mut r = Rng::from_words(&[5, 6, 7, 8]);
        for n in [1u32, 2, 3, 1000, u32::MAX] {
            for _ in 0..10_000 {
                assert!(r.below(n) < n);
            }
        }
    }
}
