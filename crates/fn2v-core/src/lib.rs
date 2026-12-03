mod cache;
mod graph;
mod init;
mod intern;
mod io;
mod kernel;
mod par;
mod rng;
mod train;
mod walk;

use std::path::PathBuf;
use std::sync::Arc;

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadwriteArray1, PyReadwriteArray2};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyList, PyString};

use rng::Rng;

fn value_error(msg: impl Into<String>) -> PyErr {
    PyValueError::new_err(msg.into())
}

fn rng_from(state: &PyReadwriteArray1<u64>) -> PyResult<Rng> {
    let s = state.as_slice()?;
    if s.len() < 4 {
        return Err(value_error("rng state needs at least 4 words"));
    }
    Ok(Rng::from_words(s))
}

#[pyclass(frozen, name = "Graph")]
struct PyGraph(Arc<graph::Graph>);

#[pymethods]
impl PyGraph {
    #[new]
    #[pyo3(signature = (src, dst, weights, n, directed))]
    fn new(
        py: Python<'_>,
        src: PyReadonlyArray1<u32>,
        dst: PyReadonlyArray1<u32>,
        weights: Option<PyReadonlyArray1<f32>>,
        n: usize,
        directed: bool,
    ) -> PyResult<Self> {
        let (src, dst) = (src.as_slice()?, dst.as_slice()?);
        let weights = weights.as_ref().map(|w| w.as_slice()).transpose()?;
        if src.len() != dst.len() || weights.is_some_and(|w| w.len() != src.len()) {
            return Err(value_error(
                "src, dst and weights must have the same length",
            ));
        }
        if n > u32::MAX as usize || src.iter().chain(dst).any(|&v| v as usize >= n) {
            return Err(value_error("node ids must be below n, and n below 2**32"));
        }
        if weights.is_some_and(|w| w.iter().any(|&x| !(x.is_finite() && x > 0.0))) {
            return Err(value_error("edge weights must be finite and positive"));
        }
        Ok(Self(Arc::new(py.detach(|| {
            graph::Graph::build(src, dst, weights, n, directed)
        }))))
    }

    #[getter]
    fn weighted(&self) -> bool {
        self.0.csr.weights.is_some()
    }

    #[pyo3(signature = (path, directed, int_names=None, str_names=None))]
    fn save(
        &self,
        py: Python<'_>,
        path: PathBuf,
        directed: bool,
        int_names: Option<PyReadonlyArray1<i64>>,
        str_names: Option<Vec<String>>,
    ) -> PyResult<()> {
        let names = match (&int_names, &str_names) {
            (Some(v), None) => cache::NamesRef::Ints(v.as_slice()?),
            (None, Some(v)) => cache::NamesRef::Strs(v),
            _ => return Err(value_error("pass exactly one of int_names and str_names")),
        };
        let graph = &self.0;
        py.detach(|| cache::save(&path, graph, directed, names))?;
        Ok(())
    }

    #[getter]
    fn order<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u32>> {
        PyArray1::from_slice(py, &self.0.order)
    }

    #[getter]
    fn indptr<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u64>> {
        PyArray1::from_slice(py, &self.0.csr.indptr)
    }

    #[getter]
    fn indices<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u32>> {
        PyArray1::from_slice(py, &self.0.csr.indices)
    }

    #[getter]
    fn weights<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f32>>> {
        self.0
            .csr
            .weights
            .as_ref()
            .map(|w| PyArray1::from_slice(py, w))
    }

    #[pyo3(signature = (p, q, extend, gamma, mode=None))]
    fn sampler(
        &self,
        py: Python<'_>,
        p: f32,
        q: f32,
        extend: bool,
        gamma: f32,
        mode: Option<&str>,
    ) -> PyResult<PySampler> {
        if !(p.is_finite() && p > 0.0 && q.is_finite() && q > 0.0) {
            return Err(value_error("p and q must be finite and positive"));
        }
        let graph = self.0.clone();
        let sampler = py
            .detach(|| walk::Sampler::new(graph, p, q, extend, gamma, mode))
            .map_err(value_error)?;
        Ok(PySampler(Arc::new(sampler)))
    }
}

#[pyclass(frozen, name = "Sampler")]
struct PySampler(Arc<walk::Sampler>);

#[pymethods]
impl PySampler {
    #[getter]
    fn mode(&self) -> &'static str {
        self.0.mode_name()
    }

    fn walk<'py>(
        &self,
        py: Python<'py>,
        start: u32,
        length: usize,
        mut state: PyReadwriteArray1<u64>,
    ) -> PyResult<Bound<'py, PyArray1<u32>>> {
        if start as usize >= self.0.graph.csr.n() {
            return Err(value_error("start node out of range"));
        }
        let mut rng = rng_from(&state)?;
        let mut out = Vec::with_capacity(length);
        self.0.walk(start, length, &mut rng, &mut out);
        rng.store(state.as_slice_mut()?);
        Ok(out.into_pyarray(py))
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (syn0, syn1neg, states, *, dim, walk_length, window, negative, ns_exponent, shared_negatives, alpha, min_alpha, epochs, chunk))]
    fn train(
        &self,
        py: Python<'_>,
        mut syn0: PyReadwriteArray2<f32>,
        mut syn1neg: PyReadwriteArray2<f32>,
        mut states: PyReadwriteArray2<u64>,
        dim: usize,
        walk_length: usize,
        window: usize,
        negative: usize,
        ns_exponent: f32,
        shared_negatives: bool,
        alpha: f32,
        min_alpha: f32,
        epochs: usize,
        chunk: usize,
    ) -> PyResult<(u64, u64)> {
        let n = self.0.graph.csr.n();
        let shape = syn0.as_array().shape().to_vec();
        if shape[0] != n || syn1neg.as_array().shape() != shape.as_slice() {
            return Err(value_error(
                "syn0 and syn1neg must both have shape (n_nodes, stride)",
            ));
        }
        let (stride, width) = (shape[1], dim.next_multiple_of(kernel::LANES));
        if dim == 0 || width > stride {
            return Err(value_error(format!(
                "dim must be positive and rows padded to at least {width} floats"
            )));
        }
        let rows = states.as_array().shape()[0];
        if rows < 2 || states.as_array().shape()[1] < 4 {
            return Err(value_error(
                "states needs one row per worker plus one, each of at least 4 words",
            ));
        }
        if walk_length == 0 || window == 0 || chunk == 0 {
            return Err(value_error(
                "walk_length, window and chunk must be positive",
            ));
        }
        if !ns_exponent.is_finite() {
            return Err(value_error("ns_exponent must be finite"));
        }
        let cfg = train::Config {
            walk_length,
            window,
            negative,
            ns_exponent,
            shared_negatives,
            alpha,
            min_alpha,
            epochs,
            chunk,
        };
        let words = states.as_array().shape()[1];
        let (syn0, syn1neg) = (syn0.as_slice_mut()?, syn1neg.as_slice_mut()?);
        let mut rows: Vec<&mut [u64]> = states.as_slice_mut()?.chunks_mut(words).collect();
        let shuffle = rows.pop().unwrap();
        let sampler = &self.0;
        let work = py.detach(|| {
            train::train(
                sampler, &cfg, syn0, syn1neg, stride, width, &mut rows, shuffle,
            )
        });
        Ok((work.walks, work.tokens))
    }
}

type EdgeArrays<'py> = (
    Bound<'py, PyList>,
    Bound<'py, PyArray1<u32>>,
    Bound<'py, PyArray1<u32>>,
    Option<Bound<'py, PyArray1<f32>>>,
);

fn str_list<'py, 'a>(
    py: Python<'py>,
    names: impl ExactSizeIterator<Item = &'a [u8]>,
) -> PyResult<Bound<'py, PyList>> {
    let names: Vec<Bound<'py, PyString>> = names
        .map(|n| {
            std::str::from_utf8(n)
                .map(|s| PyString::new(py, s))
                .map_err(|_| value_error("node name is not UTF-8"))
        })
        .collect::<PyResult<_>>()?;
    PyList::new(py, names)
}

#[pyfunction]
fn read_edge_list<'py>(
    py: Python<'py>,
    path: PathBuf,
    weighted: bool,
) -> PyResult<EdgeArrays<'py>> {
    let input = py.detach(|| io::open(&path))?;
    let e = py.detach(|| io::parse(&input, weighted))?;
    Ok((
        str_list(py, e.names.into_iter())?,
        e.src.into_pyarray(py),
        e.dst.into_pyarray(py),
        e.weights.map(|w| w.into_pyarray(py)),
    ))
}

type InternedArrays<'py> = (
    Bound<'py, PyAny>,
    Bound<'py, PyArray1<u32>>,
    Bound<'py, PyArray1<u32>>,
);

fn interned<'py, T: intern::Id + numpy::Element>(
    py: Python<'py>,
    src: &Bound<'py, PyAny>,
    dst: &Bound<'py, PyAny>,
) -> PyResult<Option<InternedArrays<'py>>> {
    let (Ok(src), Ok(dst)) = (
        src.extract::<PyReadonlyArray1<T>>(),
        dst.extract::<PyReadonlyArray1<T>>(),
    ) else {
        return Ok(None);
    };
    let (src, dst) = (src.as_slice()?, dst.as_slice()?);
    let i = py
        .detach(|| intern::intern_sorted(src, dst))
        .map_err(value_error)?;
    Ok(Some((
        i.names.into_pyarray(py).into_any(),
        i.src.into_pyarray(py),
        i.dst.into_pyarray(py),
    )))
}

// Sorted unique names and dense ids for two contiguous integer arrays of one dtype, read in place.
#[pyfunction]
fn intern_ids<'py>(
    py: Python<'py>,
    src: &Bound<'py, PyAny>,
    dst: &Bound<'py, PyAny>,
) -> PyResult<InternedArrays<'py>> {
    if let Some(r) = interned::<i64>(py, src, dst)? {
        return Ok(r);
    }
    if let Some(r) = interned::<i32>(py, src, dst)? {
        return Ok(r);
    }
    if let Some(r) = interned::<u64>(py, src, dst)? {
        return Ok(r);
    }
    if let Some(r) = interned::<u32>(py, src, dst)? {
        return Ok(r);
    }
    Err(PyTypeError::new_err(
        "src and dst must be 1-d contiguous arrays of one dtype: int32, int64, uint32 or uint64",
    ))
}

#[pyfunction]
fn load_graph<'py>(py: Python<'py>, path: PathBuf) -> PyResult<(PyGraph, Bound<'py, PyAny>, bool)> {
    let l = py
        .detach(|| cache::load(&path))
        .map_err(|e| match e.kind() {
            std::io::ErrorKind::InvalidData => value_error(e.to_string()),
            _ => e.into(),
        })?;
    let names = match &l.names {
        cache::Names::Ints(v) => PyArray1::from_slice(py, v).into_any(),
        cache::Names::Strs { offsets, blob } => str_list(
            py,
            offsets
                .windows(2)
                .map(|w| &blob[w[0] as usize..w[1] as usize]),
        )?
        .into_any(),
    };
    Ok((PyGraph(Arc::new(l.graph)), names, l.directed))
}

// Fills out[:, :dim] and leaves the padding columns as they are.
#[pyfunction]
fn init_vectors(
    py: Python<'_>,
    state: PyReadwriteArray1<u64>,
    mut out: PyReadwriteArray2<f32>,
    dim: usize,
    threads: usize,
) -> PyResult<()> {
    let stride = out.as_array().shape()[1];
    if dim == 0 || dim > stride {
        return Err(value_error(
            "dim must be positive and at most the row length",
        ));
    }
    let seed = rng_from(&state)?;
    let slice = out.as_slice_mut()?;
    py.detach(|| init::init_vectors(slice, dim, stride, seed, threads));
    Ok(())
}

// Test hooks for the generator and the negative sampler; the walk and training code never call them.
#[pyfunction]
fn _rng_u64<'py>(
    py: Python<'py>,
    mut state: PyReadwriteArray1<u64>,
    count: usize,
) -> PyResult<Bound<'py, PyArray1<u64>>> {
    let mut rng = rng_from(&state)?;
    let out: Vec<u64> = (0..count).map(|_| rng.next_u64()).collect();
    rng.store(state.as_slice_mut()?);
    Ok(out.into_pyarray(py))
}

#[pyfunction]
fn _rng_below<'py>(
    py: Python<'py>,
    mut state: PyReadwriteArray1<u64>,
    bound: u32,
    count: usize,
) -> PyResult<Bound<'py, PyArray1<u32>>> {
    if bound == 0 {
        return Err(value_error("bound must be positive"));
    }
    let mut rng = rng_from(&state)?;
    let out: Vec<u32> = (0..count).map(|_| rng.below(bound)).collect();
    rng.store(state.as_slice_mut()?);
    Ok(out.into_pyarray(py))
}

#[pyfunction]
fn _rng_f64<'py>(
    py: Python<'py>,
    mut state: PyReadwriteArray1<u64>,
    count: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let mut rng = rng_from(&state)?;
    let out: Vec<f64> = (0..count).map(|_| rng.next_f64()).collect();
    rng.store(state.as_slice_mut()?);
    Ok(out.into_pyarray(py))
}

#[pyfunction]
fn _negatives<'py>(
    py: Python<'py>,
    graph: &PyGraph,
    exponent: f32,
    mut state: PyReadwriteArray1<u64>,
    count: usize,
) -> PyResult<Bound<'py, PyArray1<u32>>> {
    let mut rng = rng_from(&state)?;
    let negatives = train::Negatives::new(&graph.0.csr, exponent);
    let out: Vec<u32> = (0..count).map(|_| negatives.sample(&mut rng)).collect();
    rng.store(state.as_slice_mut()?);
    Ok(out.into_pyarray(py))
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyGraph>()?;
    m.add_class::<PySampler>()?;
    m.add_function(wrap_pyfunction!(read_edge_list, m)?)?;
    m.add_function(wrap_pyfunction!(intern_ids, m)?)?;
    m.add_function(wrap_pyfunction!(load_graph, m)?)?;
    m.add_function(wrap_pyfunction!(init_vectors, m)?)?;
    m.add_function(wrap_pyfunction!(_rng_u64, m)?)?;
    m.add_function(wrap_pyfunction!(_rng_below, m)?)?;
    m.add_function(wrap_pyfunction!(_rng_f64, m)?)?;
    m.add_function(wrap_pyfunction!(_negatives, m)?)?;
    Ok(())
}
