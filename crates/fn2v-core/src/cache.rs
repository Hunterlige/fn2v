use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::Path;
use std::sync::Arc;

use memmap2::Mmap;

use crate::graph::{Alias, Buf, Csr, Graph, Pod};

// A built graph as one little-endian file that loads by mapping it: a 64-byte header, then sections,
// each starting on a 64-byte boundary, in this order:
//   order u32[n], indptr u64[n+1], indices u32[m],
//   weighted only: weights f32[m], alias prob f32[m], alias u32[m],
//   integer names: i64[n]; string names: offsets u64[n+1] into a UTF-8 blob u8[names_bytes].
// Names are stored in the graph's internal order. Bump VERSION whenever any of this changes.
const MAGIC: &[u8; 8] = b"FN2VGRPH";
pub const VERSION: u32 = 1;
const HEADER: usize = 64;
const ALIGN: usize = 64;

const DIRECTED: u32 = 1;
const WEIGHTED: u32 = 2;
const INT_NAMES: u32 = 4;

#[cfg(target_endian = "big")]
compile_error!("the graph cache format is little-endian");

pub enum Names {
    Ints(Buf<i64>),
    Strs { offsets: Buf<u64>, blob: Buf<u8> },
}

pub enum NamesRef<'a> {
    Ints(&'a [i64]),
    Strs(&'a [String]),
}

struct Header {
    flags: u32,
    n: usize,
    m: usize,
    names_bytes: usize,
}

struct Layout {
    order: usize,
    indptr: usize,
    indices: usize,
    weights: usize,
    prob: usize,
    alias: usize,
    names: usize,
    blob: usize,
    end: usize,
}

impl Header {
    fn layout(&self) -> Layout {
        let mut at = HEADER;
        let mut next = |bytes: usize| {
            let start = at;
            at = (at + bytes).next_multiple_of(ALIGN);
            start
        };
        let (n, m) = (self.n, self.m);
        let weighted = self.flags & WEIGHTED != 0;
        let wm = if weighted { m } else { 0 };
        let order = next(4 * n);
        let indptr = next(8 * (n + 1));
        let indices = next(4 * m);
        let weights = next(4 * wm);
        let prob = next(4 * wm);
        let alias = next(4 * wm);
        let (names, blob) = if self.flags & INT_NAMES != 0 {
            (next(8 * n), next(0))
        } else {
            (next(8 * (n + 1)), next(self.names_bytes))
        };
        Layout {
            order,
            indptr,
            indices,
            weights,
            prob,
            alias,
            names,
            blob,
            end: at,
        }
    }
}

fn bytes<T: Pod>(s: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr().cast(), std::mem::size_of_val(s)) }
}

struct Out {
    w: BufWriter<File>,
    at: usize,
}

impl Out {
    // Zero-pads up to `start`, then writes `data` there.
    fn put(&mut self, start: usize, data: &[u8]) -> io::Result<()> {
        self.w.write_all(&vec![0u8; start - self.at])?;
        self.w.write_all(data)?;
        self.at = start + data.len();
        Ok(())
    }
}

fn invalid(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

// Written to a temporary file and renamed, so a reader never maps a half-written cache and an existing
// mapping of the old file stays valid.
pub fn save(path: &Path, graph: &Graph, directed: bool, names: NamesRef) -> io::Result<()> {
    let (n, m) = (graph.csr.n(), graph.csr.m());
    let mut flags = if directed { DIRECTED } else { 0 };
    if graph.csr.weights.is_some() {
        flags |= WEIGHTED;
    }
    let names_bytes = match names {
        NamesRef::Ints(v) => {
            flags |= INT_NAMES;
            if v.len() != n {
                return Err(invalid("one name per node expected"));
            }
            0
        }
        NamesRef::Strs(v) => {
            if v.len() != n {
                return Err(invalid("one name per node expected"));
            }
            v.iter().map(String::len).sum()
        }
    };
    let header = Header {
        flags,
        n,
        m,
        names_bytes,
    };
    let layout = header.layout();

    let tmp = path.with_file_name(format!(
        ".{}.{}.tmp",
        path.file_name().unwrap_or_default().to_string_lossy(),
        std::process::id()
    ));
    let result = (|| {
        let mut w = Out {
            w: BufWriter::with_capacity(1 << 20, File::create(&tmp)?),
            at: 0,
        };
        let mut head = [0u8; HEADER];
        head[..8].copy_from_slice(MAGIC);
        head[8..12].copy_from_slice(&VERSION.to_le_bytes());
        head[12..16].copy_from_slice(&flags.to_le_bytes());
        head[16..24].copy_from_slice(&(n as u64).to_le_bytes());
        head[24..32].copy_from_slice(&(m as u64).to_le_bytes());
        head[32..40].copy_from_slice(&(names_bytes as u64).to_le_bytes());
        w.put(0, &head)?;
        w.put(layout.order, bytes(&graph.order))?;
        w.put(layout.indptr, bytes(&graph.csr.indptr))?;
        w.put(layout.indices, bytes(&graph.csr.indices))?;
        if let (Some(wt), Some(a)) = (&graph.csr.weights, &graph.alias) {
            w.put(layout.weights, bytes(wt))?;
            w.put(layout.prob, bytes(&a.prob))?;
            w.put(layout.alias, bytes(&a.alias))?;
        }
        match names {
            NamesRef::Ints(v) => w.put(layout.names, bytes(v))?,
            NamesRef::Strs(v) => {
                let mut offsets = Vec::with_capacity(n + 1);
                let mut off = 0u64;
                offsets.push(0);
                for s in v {
                    off += s.len() as u64;
                    offsets.push(off);
                }
                w.put(layout.names, bytes(&offsets))?;
                w.put(layout.blob, b"")?;
                for s in v {
                    w.put(w.at, s.as_bytes())?;
                }
            }
        }
        w.put(layout.end, b"")?;
        w.w.into_inner().map_err(|e| e.into_error())?.sync_all()
    })();
    match result {
        Ok(()) => fs::rename(&tmp, path),
        Err(e) => {
            let _ = fs::remove_file(&tmp);
            Err(e)
        }
    }
}

pub struct Loaded {
    pub graph: Graph,
    pub directed: bool,
    pub names: Names,
}

pub fn load(path: &Path) -> io::Result<Loaded> {
    let file = File::open(path)?;
    let map = Arc::new(unsafe { Mmap::map(&file)? });
    let not_cache = || invalid(format!("{} is not an fn2v graph cache", path.display()));
    if map.len() < HEADER || &map[..8] != MAGIC {
        return Err(not_cache());
    }
    let word = |at: usize| u64::from_le_bytes(map[at..at + 8].try_into().unwrap()) as usize;
    let version = u32::from_le_bytes(map[8..12].try_into().unwrap());
    if version != VERSION {
        return Err(invalid(format!(
            "graph cache version {version}, this build reads version {VERSION}"
        )));
    }
    let header = Header {
        flags: u32::from_le_bytes(map[12..16].try_into().unwrap()),
        n: word(16),
        m: word(24),
        names_bytes: word(32),
    };
    let (n, m) = (header.n, header.m);
    if n > u32::MAX as usize || m > (isize::MAX as usize) / 8 {
        return Err(not_cache());
    }
    let layout = header.layout();
    if map.len() < layout.end {
        return Err(invalid(format!("{} is truncated", path.display())));
    }
    // Every section offset is 64-byte aligned and `layout.end` fits in the file, checked above.
    fn section<T: Pod>(map: &Arc<Mmap>, offset: usize, len: usize) -> Buf<T> {
        unsafe { Buf::mapped(map.clone(), offset, len) }
    }
    let weighted = header.flags & WEIGHTED != 0;
    let csr = Csr {
        indptr: section(&map, layout.indptr, n + 1),
        indices: section(&map, layout.indices, m),
        weights: weighted.then(|| section(&map, layout.weights, m)),
    };
    let alias = weighted.then(|| Alias {
        prob: section(&map, layout.prob, m),
        alias: section(&map, layout.alias, m),
    });
    let graph = Graph {
        csr,
        alias,
        order: section(&map, layout.order, n),
    };
    let names = if header.flags & INT_NAMES != 0 {
        Names::Ints(section(&map, layout.names, n))
    } else {
        Names::Strs {
            offsets: section(&map, layout.names, n + 1),
            blob: section(&map, layout.blob, header.names_bytes),
        }
    };
    validate(&graph, &names).map_err(|what| invalid(format!("{}: {what}", path.display())))?;
    Ok(Loaded {
        graph,
        directed: header.flags & DIRECTED != 0,
        names,
    })
}

// The trainer indexes embedding rows through raw pointers, so every id that reaches it must be < n.
fn validate(g: &Graph, names: &Names) -> Result<(), &'static str> {
    let (n, m) = (g.csr.n(), g.csr.m());
    let p = &g.csr.indptr;
    if p[0] != 0 || p[n] != m as u64 || p.windows(2).any(|w| w[0] > w[1]) {
        return Err("bad row offsets");
    }
    if g.csr.indices.iter().any(|&v| v as usize >= n) || g.order.iter().any(|&v| v as usize >= n) {
        return Err("node id out of range");
    }
    if let Some(a) = &g.alias {
        for v in 0..n as u32 {
            let r = g.csr.range(v);
            if a.alias[r.clone()].iter().any(|&x| x as usize >= r.len()) {
                return Err("bad alias table");
            }
        }
    }
    if let Names::Strs { offsets, blob } = names
        && (offsets[0] != 0
            || offsets[n] != blob.len() as u64
            || offsets.windows(2).any(|w| w[0] > w[1]))
    {
        return Err("bad name offsets");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip() {
        let g = Graph::build(
            &[0, 1, 2, 2],
            &[1, 2, 0, 3],
            Some(&[1.0, 2.0, 3.0, 4.0]),
            4,
            true,
        );
        let names: Vec<String> = ["a", "bb", "", "dddd"].map(String::from).to_vec();
        let path = std::env::temp_dir().join(format!("fn2v-cache-test-{}", std::process::id()));
        save(&path, &g, true, NamesRef::Strs(&names)).unwrap();
        let l = load(&path).unwrap();
        fs::remove_file(&path).unwrap();
        assert!(l.directed);
        assert_eq!(*l.graph.order, *g.order);
        assert_eq!(*l.graph.csr.indptr, *g.csr.indptr);
        assert_eq!(*l.graph.csr.indices, *g.csr.indices);
        assert_eq!(
            **l.graph.csr.weights.as_ref().unwrap(),
            **g.csr.weights.as_ref().unwrap()
        );
        let (a, b) = (l.graph.alias.unwrap(), g.alias.unwrap());
        assert_eq!((&*a.prob, &*a.alias), (&*b.prob, &*b.alias));
        let Names::Strs { offsets, blob } = l.names else {
            panic!()
        };
        assert_eq!(*offsets, [0, 1, 3, 3, 7]);
        assert_eq!(&*blob, b"abbdddd");
    }
}
