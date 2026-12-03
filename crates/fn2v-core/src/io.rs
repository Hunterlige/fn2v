use std::collections::HashMap;
use std::fs::File;
use std::io::{self, Read};
use std::ops::Deref;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::thread;

use ahash::RandomState;
use flate2::read::MultiGzDecoder;
use memchr::memchr;
use memmap2::Mmap;

use crate::par;

pub enum Input {
    Map(Mmap),
    Vec(Vec<u8>),
}

impl Deref for Input {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match self {
            Input::Map(m) => m,
            Input::Vec(v) => v,
        }
    }
}

// Plain files are mapped; gzip files (name ends in .gz) are inflated into memory.
pub fn open(path: &Path) -> io::Result<Input> {
    let file = File::open(path)?;
    if path.extension().is_some_and(|e| e == "gz") {
        let mut buf = Vec::new();
        MultiGzDecoder::new(io::BufReader::with_capacity(1 << 20, file)).read_to_end(&mut buf)?;
        return Ok(Input::Vec(buf));
    }
    // Mapping an empty file fails on some platforms.
    if file.metadata()?.len() == 0 {
        return Ok(Input::Vec(Vec::new()));
    }
    Ok(Input::Map(unsafe { Mmap::map(&file)? }))
}

pub struct EdgeList<'a> {
    pub names: Vec<&'a [u8]>,
    pub src: Vec<u32>,
    pub dst: Vec<u32>,
    pub weights: Option<Vec<f32>>,
}

struct BadLine {
    offset: usize,
    msg: String,
}

// Fixed seeds: shard choice only has to agree between threads of one call.
fn hasher(k: u64) -> RandomState {
    RandomState::with_seeds(
        k,
        0x243f_6a88_85a3_08d3,
        0x1319_8a2e_0370_7344,
        0xa409_3822_299f_31d0,
    )
}

struct Chunk<'a> {
    names: Vec<&'a [u8]>,
    // Local ids of `names`, bucketed by the shard that owns their hash.
    by_shard: Vec<Vec<u32>>,
    src: Vec<u32>,
    dst: Vec<u32>,
    weights: Vec<f32>,
}

fn shard_of(hash: u64, shards: usize) -> usize {
    (((hash >> 32) * shards as u64) >> 32) as usize
}

// Same rules as the sequential parser this replaced: lines split on '\n', a line whose first byte is '#'
// is a comment, tokens split on ASCII whitespace, blank lines skipped, exactly `cols` tokens otherwise.
fn parse_chunk<'a>(
    text: &'a [u8],
    base: usize,
    weighted: bool,
    shards: usize,
) -> Result<Chunk<'a>, BadLine> {
    let cols = if weighted { 3 } else { 2 };
    let state = hasher(1);
    let mut ids: HashMap<&[u8], u32, RandomState> = HashMap::with_hasher(state.clone());
    let mut chunk = Chunk {
        names: Vec::new(),
        by_shard: vec![Vec::new(); shards],
        src: Vec::with_capacity(text.len() / 16),
        dst: Vec::with_capacity(text.len() / 16),
        weights: Vec::new(),
    };
    let mut intern = |tok: &'a [u8], chunk: &mut Chunk<'a>| -> u32 {
        let next = chunk.names.len() as u32;
        *ids.entry(tok).or_insert_with(|| {
            chunk.names.push(tok);
            chunk.by_shard[shard_of(state.hash_one(tok), shards)].push(next);
            next
        })
    };
    let mut pos = 0;
    while pos <= text.len() {
        let end = memchr(b'\n', &text[pos..]).map_or(text.len(), |e| pos + e);
        let line = &text[pos..end];
        let start = pos;
        pos = end + 1;
        if line.first() == Some(&b'#') {
            continue;
        }
        let mut row: [&[u8]; 3] = [&[]; 3];
        let mut k = 0;
        let mut i = 0;
        while k <= cols {
            while i < line.len() && line[i].is_ascii_whitespace() {
                i += 1;
            }
            if i == line.len() {
                break;
            }
            let t = i;
            while i < line.len() && !line[i].is_ascii_whitespace() {
                i += 1;
            }
            if k < cols {
                row[k] = &line[t..i];
            }
            k += 1;
        }
        if k == 0 {
            continue;
        }
        if k != cols {
            return Err(BadLine {
                offset: base + start,
                msg: format!("expected {cols} columns, got {k}"),
            });
        }
        let a = intern(row[0], &mut chunk);
        let b = intern(row[1], &mut chunk);
        chunk.src.push(a);
        chunk.dst.push(b);
        if weighted {
            let w: f32 = std::str::from_utf8(row[2])
                .ok()
                .and_then(|s| s.parse().ok())
                .ok_or_else(|| BadLine {
                    offset: base + start,
                    msg: "weight is not a number".into(),
                })?;
            chunk.weights.push(w);
        }
    }
    Ok(chunk)
}

// Chunk boundaries fall just after a '\n', so no line is split.
fn split_lines(text: &[u8], parts: usize) -> Vec<(usize, &[u8])> {
    let mut out = Vec::with_capacity(parts);
    let mut start = 0;
    for i in 1..=parts {
        let mut end = text.len() * i / parts;
        if i < parts && end > start {
            end = memchr(b'\n', &text[end..]).map_or(text.len(), |e| end + e + 1);
        }
        let end = end.max(start);
        if i == parts || end > start {
            out.push((start, &text[start..end]));
        }
        start = end;
    }
    out
}

// Whitespace-separated `src dst` or `src dst weight` rows; lines starting with '#' are comments.
// Node names are interned in order of first appearance, whatever the thread count.
pub fn parse(text: &[u8], weighted: bool) -> io::Result<EdgeList<'_>> {
    let threads = par::threads().min(text.len() / (1 << 20)).max(1);
    let shards = threads;
    let parts = split_lines(text, threads);
    let results: Vec<_> = thread::scope(|s| {
        let handles: Vec<_> = parts
            .iter()
            .map(|&(base, t)| s.spawn(move || parse_chunk(t, base, weighted, shards)))
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut chunks = Vec::with_capacity(results.len());
    for r in results {
        match r {
            Ok(c) => chunks.push(c),
            Err(e) => {
                let line = 1 + memchr::memchr_iter(b'\n', &text[..e.offset]).count();
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("line {line}: {}", e.msg),
                ));
            }
        }
    }
    let weights = weighted.then(|| {
        chunks
            .iter()
            .flat_map(|c| c.weights.iter().copied())
            .collect()
    });
    if chunks.len() == 1 {
        let c = chunks.pop().unwrap();
        return Ok(EdgeList {
            names: c.names,
            src: c.src,
            dst: c.dst,
            weights,
        });
    }
    let (names, global) = merge(&chunks, shards);
    let total: usize = chunks.iter().map(|c| c.src.len()).sum();
    let mut src = vec![0u32; total];
    let mut dst = vec![0u32; total];
    thread::scope(|s| {
        let (mut src_rest, mut dst_rest) = (&mut src[..], &mut dst[..]);
        for (c, g) in chunks.iter().zip(&global) {
            let (src_out, sr) = std::mem::take(&mut src_rest).split_at_mut(c.src.len());
            let (dst_out, dr) = std::mem::take(&mut dst_rest).split_at_mut(c.dst.len());
            (src_rest, dst_rest) = (sr, dr);
            s.spawn(move || {
                for (o, &l) in src_out.iter_mut().zip(&c.src) {
                    *o = g[l as usize];
                }
                for (o, &l) in dst_out.iter_mut().zip(&c.dst) {
                    *o = g[l as usize];
                }
            });
        }
    });
    Ok(EdgeList {
        names,
        src,
        dst,
        weights,
    })
}

// Global ids in order of first appearance: a name's first sighting is the smallest (chunk, local id)
// holding it, since local ids are themselves in order of first appearance within a chunk.
fn merge<'a>(chunks: &[Chunk<'a>], shards: usize) -> (Vec<&'a [u8]>, Vec<Vec<u32>>) {
    let key = |c: usize, l: u32| (c as u64) << 32 | l as u64;
    let first: Vec<Vec<AtomicU64>> = chunks
        .iter()
        .map(|c| (0..c.names.len()).map(|_| AtomicU64::new(0)).collect())
        .collect();
    thread::scope(|s| {
        for shard in 0..shards {
            let first = &first;
            s.spawn(move || {
                let mut seen: HashMap<&[u8], u64, RandomState> = HashMap::with_hasher(hasher(2));
                for (c, chunk) in chunks.iter().enumerate() {
                    for &l in &chunk.by_shard[shard] {
                        let k = *seen.entry(chunk.names[l as usize]).or_insert(key(c, l));
                        first[c][l as usize].store(k, Relaxed);
                    }
                }
            });
        }
    });

    let owned: Vec<usize> = thread::scope(|s| {
        let handles: Vec<_> = first
            .iter()
            .enumerate()
            .map(|(c, f)| {
                s.spawn(move || {
                    f.iter()
                        .enumerate()
                        .filter(|&(l, k)| k.load(Relaxed) == key(c, l as u32))
                        .count()
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut base = 0u32;
    let bases: Vec<u32> = owned
        .iter()
        .map(|&k| {
            let b = base;
            base += k as u32;
            b
        })
        .collect();

    // Ids of names first seen in their own chunk; u32::MAX marks names seen earlier.
    let own_ids: Vec<Vec<u32>> = thread::scope(|s| {
        let handles: Vec<_> = first
            .iter()
            .zip(&bases)
            .enumerate()
            .map(|(c, (f, &b))| {
                s.spawn(move || {
                    let mut next = b;
                    f.iter()
                        .enumerate()
                        .map(|(l, k)| {
                            if k.load(Relaxed) == key(c, l as u32) {
                                next += 1;
                                next - 1
                            } else {
                                u32::MAX
                            }
                        })
                        .collect::<Vec<u32>>()
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let global: Vec<Vec<u32>> = thread::scope(|s| {
        let own_ids = &own_ids;
        let handles: Vec<_> = first
            .iter()
            .enumerate()
            .map(|(c, f)| {
                s.spawn(move || {
                    f.iter()
                        .enumerate()
                        .map(|(l, k)| {
                            let id = own_ids[c][l];
                            if id != u32::MAX {
                                return id;
                            }
                            let k = k.load(Relaxed);
                            own_ids[(k >> 32) as usize][k as u32 as usize]
                        })
                        .collect::<Vec<u32>>()
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let mut names = Vec::with_capacity(base as usize);
    for (chunk, ids) in chunks.iter().zip(&own_ids) {
        names.extend(
            chunk
                .names
                .iter()
                .zip(ids)
                .filter(|&(_, &id)| id != u32::MAX)
                .map(|(n, _)| *n),
        );
    }
    (names, global)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunks_cover_every_line_once() {
        let text = b"a b\nc d\n\ne f\n# x y\ng h";
        for parts in 1..8 {
            let joined: Vec<u8> = split_lines(text, parts)
                .iter()
                .flat_map(|(_, t)| t.iter().copied())
                .collect();
            assert_eq!(joined, text);
        }
    }

    #[test]
    fn merge_keeps_first_appearance_order() {
        let text = b"c a\nb c\nd a\na e\nf b\n";
        let one = parse_chunk(text, 0, false, 3).ok().unwrap();
        let parts: Vec<_> = split_lines(text, 3)
            .into_iter()
            .map(|(b, t)| parse_chunk(t, b, false, 3).ok().unwrap())
            .collect();
        let (names, global) = merge(&parts, 3);
        assert_eq!(names, one.names);
        let src: Vec<u32> = parts
            .iter()
            .zip(&global)
            .flat_map(|(c, g)| c.src.iter().map(|&l| g[l as usize]))
            .collect();
        assert_eq!(src, one.src);
    }
}
