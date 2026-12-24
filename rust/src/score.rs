//! Scoring stage of a recall: seeds, spreading, similarity, ranking.
//!
//! One `Scorer` per recall, over the live read caches of a SQLite view (`_adj`, `_kinds()` and the
//! ids of the vector matrix): nothing is kept between recalls, so there is nothing to invalidate.
//! The dot products stay in numpy; their results come in as buffers. Every step does the float
//! operations of `archive/limbo/limbo.py` in its order. A panic is returned as an ordinary error,
//! and the caller then does the recall in Python.

use std::cmp::Ordering;
use std::collections::{BTreeSet, HashMap};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::rc::Rc;

use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyString, PyTuple};

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Scorer>()?;
    m.add_function(wrap_pyfunction!(backfill, m)?)
}

fn guard<T>(f: impl FnOnce() -> PyResult<T>) -> PyResult<T> {
    catch_unwind(AssertUnwindSafe(f))
        .unwrap_or_else(|_| Err(PyRuntimeError::new_err("panic in the compiled scoring")))
}

fn text<'a>(obj: &'a Bound<'_, PyAny>) -> PyResult<&'a str> {
    obj.cast::<PyString>()?.to_str()
}

/// Order by score, best first; equal scores are left to the caller's tie-break.
fn descending<T: PartialOrd>(a: T, b: T) -> Ordering {
    b.partial_cmp(&a).unwrap_or(Ordering::Equal)
}

/// Rows of the k best scores among `mask`, ordered by (-score, row). Rows are in id order, so
/// this is the order of `top_k` in memory_store.py.
fn top_k(
    py: Python<'_>,
    scores: &PyBuffer<f32>,
    mask: &PyBuffer<u8>,
    skip: Option<usize>,
    k: i64,
) -> PyResult<Vec<(usize, f32)>> {
    let scores = scores.to_vec(py)?;
    let mask = mask.to_vec(py)?;
    if scores.len() != mask.len() {
        return Err(PyValueError::new_err("scores and mask differ in length"));
    }
    let mut hits = Vec::with_capacity(scores.len());
    for (row, (&score, &ok)) in scores.iter().zip(&mask).enumerate() {
        if ok != 0 && skip != Some(row) {
            if !score.is_finite() {
                return Err(PyValueError::new_err("score is not finite"));
            }
            hits.push((row, score));
        }
    }
    let k = usize::try_from(k).unwrap_or(0);
    let order = |a: &(usize, f32), b: &(usize, f32)| descending(a.1, b.1).then(a.0.cmp(&b.0));
    if k == 0 {
        hits.clear();
    } else if k < hits.len() {
        hits.select_nth_unstable_by(k - 1, order);
        hits.truncate(k);
    }
    hits.sort_unstable_by(order);
    Ok(hits)
}

#[derive(Clone, Copy)]
enum Reason {
    Named(usize),
    Edge(usize, usize), // relation, node it came from
    Near(usize),
}

struct State {
    id: Rc<str>,
    act: Option<f64>,
    sim: Option<f64>,
    txt: Option<f64>,
    is_ref: bool,
    hops: i64,
    reasons: Vec<Reason>,
}

struct Weights {
    sim: f64,
    graph: f64,
    text: f64,
    gate: f64,
    bonus: f64,
    penalty: f64,
}

#[pyclass(unsendable)]
struct Scorer {
    adj: Py<PyDict>,
    kinds: Py<PyDict>,
    ids: Py<PyList>, // of the vector matrix, sorted
    edges_of: Py<PyAny>,
    prefix: usize, // bytes of the user prefix, cut from every id that leaves
    weights: Weights,
    target: Option<String>,
    speakers: Py<PyDict>,
    nodes: Vec<State>,
    index: HashMap<Rc<str>, usize>,
    names: Vec<String>,     // reasons given by the caller
    relations: Vec<String>, // edge relations
    pending: Vec<usize>,    // nodes whose similarity was asked for
    top: f64,
}

impl Scorer {
    fn node(&mut self, id: &str) -> usize {
        if let Some(&n) = self.index.get(id) {
            return n;
        }
        let n = self.nodes.len();
        let id: Rc<str> = Rc::from(id);
        self.index.insert(id.clone(), n);
        self.nodes.push(State {
            id,
            act: None,
            sim: None,
            txt: None,
            is_ref: false,
            hops: 0,
            reasons: Vec::new(),
        });
        n
    }

    fn name(&mut self, reason: &str) -> Reason {
        let at = self.names.iter().position(|r| r == reason);
        Reason::Named(at.unwrap_or_else(|| {
            self.names.push(reason.to_owned());
            self.names.len() - 1
        }))
    }

    fn bump(&mut self, n: usize, a: f64, reason: Reason, hops: i64) -> bool {
        let s = &mut self.nodes[n];
        if a <= s.act.unwrap_or(0.0) {
            return false;
        }
        if s.act.is_none() {
            s.hops = hops;
        }
        s.act = Some(a);
        s.reasons.push(reason);
        true
    }

    /// Nodes with activation, in id order.
    fn active(&self) -> Vec<usize> {
        let mut out: Vec<usize> = (0..self.nodes.len())
            .filter(|&n| self.nodes[n].act.is_some())
            .collect();
        out.sort_unstable_by(|&a, &b| self.nodes[a].id.cmp(&self.nodes[b].id));
        out
    }

    fn row(&self, py: Python<'_>, id: &str) -> PyResult<Option<usize>> {
        let ids = self.ids.bind(py);
        let (mut lo, mut hi) = (0, ids.len());
        while lo < hi {
            let mid = (lo + hi) / 2;
            match text(&ids.get_item(mid)?)?.cmp(id) {
                Ordering::Less => lo = mid + 1,
                Ordering::Greater => hi = mid,
                Ordering::Equal => return Ok(Some(mid)),
            }
        }
        Ok(None)
    }

    fn external<'a>(&self, id: &'a str) -> PyResult<&'a str> {
        id.get(self.prefix..)
            .ok_or_else(|| PyValueError::new_err("id without its user prefix"))
    }

    fn total(&self, py: Python<'_>, n: usize) -> PyResult<f64> {
        let w = &self.weights;
        let s = &self.nodes[n];
        let sim = s.sim.unwrap_or(0.0);
        let mut act = s.act.unwrap_or(0.0);
        if w.gate > 0.0 && self.top > 0.0 && s.act.is_some() && s.hops > 0 {
            let scale = sim / (w.gate * self.top);
            act *= if scale < 1.0 { scale } else { 1.0 };
        }
        let mut total = w.sim * sim
            + w.graph * act
            + w.text * s.txt.unwrap_or(0.0)
            + (if s.is_ref { 1.0 } else { 0.0 });
        if let Some(target) = &self.target {
            if let Some(who) = self.speakers.bind(py).get_item(self.external(&s.id)?)? {
                if !who.is_none() {
                    if text(&who)? == target {
                        total += w.bonus;
                    } else {
                        total -= w.penalty;
                    }
                }
            }
        }
        Ok(total)
    }

    /// (total, node) of every active node, best first, ties by id.
    fn ranked(&self, py: Python<'_>) -> PyResult<Vec<(f64, usize)>> {
        let mut out = Vec::with_capacity(self.nodes.len());
        for (n, s) in self.nodes.iter().enumerate() {
            if s.act.is_some() {
                out.push((self.total(py, n)?, n));
            }
        }
        out.sort_unstable_by(|a, b| {
            descending(a.0, b.0).then_with(|| self.nodes[a.1].id.cmp(&self.nodes[b.1].id))
        });
        Ok(out)
    }

    fn reason<'py>(&self, py: Python<'py>, reason: Reason) -> PyResult<Bound<'py, PyString>> {
        Ok(match reason {
            Reason::Named(i) => PyString::new(py, &self.names[i]),
            Reason::Edge(rel, from) => {
                let from = self.external(&self.nodes[from].id)?;
                PyString::new(py, &format!("edge:{}:{from}", self.relations[rel]))
            }
            Reason::Near(from) => {
                let from = self.external(&self.nodes[from].id)?;
                PyString::new(py, &format!("near:{from}"))
            }
        })
    }

    /// (other end, weight, relation) of the current edges of `u`.
    fn edges(&mut self, py: Python<'_>, u: usize) -> PyResult<Vec<(Py<PyString>, f64, usize)>> {
        let id = self.nodes[u].id.clone();
        let list = match self.adj.bind(py).get_item(&*id)? {
            Some(cached) => cached,
            None => self.edges_of.bind(py).call1((&*id, "both"))?,
        };
        let list = list.cast::<PyList>()?;
        let mut out = Vec::with_capacity(list.len());
        for edge in list.iter() {
            let src = edge.getattr("src")?;
            let other = if text(&src)? == &*id {
                edge.getattr("dst")?
            } else {
                src
            };
            let relation = edge.getattr("relation")?;
            let relation = relation.cast_exact::<PyString>()?.to_str()?;
            let at = self.relations.iter().position(|r| r == relation);
            let rel = at.unwrap_or_else(|| {
                self.relations.push(relation.to_owned());
                self.relations.len() - 1
            });
            let weight: f64 = edge.getattr("weight")?.extract()?;
            out.push((other.cast_into::<PyString>()?.unbind(), weight, rel));
        }
        Ok(out)
    }

    fn loadable(&self, py: Python<'_>, id: &str) -> PyResult<bool> {
        Ok(match self.kinds.bind(py).get_item(id)? {
            Some(kind) => text(&kind)? != "task",
            None => false,
        })
    }
}

#[pymethods]
impl Scorer {
    /// `weights`: w_sim, w_graph, w_text, graph_gate, speaker_bonus, speaker_penalty.
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        adj: Py<PyDict>,
        kinds: Py<PyDict>,
        ids: Py<PyList>,
        edges_of: Py<PyAny>,
        prefix: usize,
        weights: (f64, f64, f64, f64, f64, f64),
        target: Option<String>,
        speakers: Py<PyDict>,
    ) -> Self {
        let (sim, graph, text, gate, bonus, penalty) = weights;
        Scorer {
            adj,
            kinds,
            ids,
            edges_of,
            prefix,
            weights: Weights {
                sim,
                graph,
                text,
                gate,
                bonus,
                penalty,
            },
            target,
            speakers,
            nodes: Vec::new(),
            index: HashMap::new(),
            names: Vec::new(),
            relations: Vec::new(),
            pending: Vec::new(),
            top: 0.0,
        }
    }

    fn refs(&mut self, ids: Vec<String>) -> PyResult<()> {
        guard(|| {
            let reason = self.name("ref");
            for id in &ids {
                let n = self.node(id);
                self.nodes[n].is_ref = true;
                self.bump(n, 1.0, reason, 0);
            }
            Ok(())
        })
    }

    /// Seeds of one query vector: `scores` is matrix @ query.
    #[allow(clippy::too_many_arguments)]
    fn knn(
        &mut self,
        py: Python<'_>,
        scores: PyBuffer<f32>,
        mask: PyBuffer<u8>,
        k: i64,
        weight: f64,
        reason: &str,
    ) -> PyResult<()> {
        guard(|| {
            let hits = top_k(py, &scores, &mask, None, k)?;
            let reason = self.name(reason);
            for (row, score) in hits {
                let n = self.node(text(&self.ids.bind(py).get_item(row)?)?);
                let score = f64::from(score);
                let score = if score > 0.0 { score } else { 0.0 };
                self.bump(n, weight * score, reason, 0);
            }
            Ok(())
        })
    }

    /// Full-text seeds. `fuse`: a sub-query, whose value only raises what is there.
    fn text_seeds(
        &mut self,
        ids: Vec<String>,
        values: Vec<f64>,
        reason: &str,
        fuse: bool,
    ) -> PyResult<()> {
        guard(|| {
            let reason = self.name(reason);
            for (id, &v) in ids.iter().zip(&values) {
                let n = self.node(id);
                if !fuse || v > self.nodes[n].txt.unwrap_or(0.0) {
                    self.nodes[n].txt = Some(v);
                }
                self.bump(n, v, reason, 0);
            }
            Ok(())
        })
    }

    fn spread(&mut self, py: Python<'_>, max_hops: i64, decay: f64) -> PyResult<()> {
        guard(|| {
            let mut frontier = self.active();
            for h in 1..=max_hops {
                let mut changed = BTreeSet::new();
                for &u in &frontier {
                    let edges = self.edges(py, u)?;
                    let damp = decay / (edges.len().max(1) as f64).sqrt();
                    for (other, weight, rel) in edges {
                        let id = other.bind(py).to_str()?;
                        if !self.loadable(py, id)? {
                            continue;
                        }
                        let x = self.node(id);
                        let act = self.nodes[u].act.unwrap_or(0.0);
                        if self.bump(x, act * weight * damp, Reason::Edge(rel, u), h) {
                            changed.insert((self.nodes[x].id.clone(), x));
                        }
                    }
                }
                frontier = changed.into_iter().map(|(_, n)| n).collect();
                if frontier.is_empty() {
                    break;
                }
            }
            Ok(())
        })
    }

    /// Matrix rows (native int64) of the active nodes that have no similarity yet, for
    /// `set_sims`; those without a vector get 0 here.
    fn sim_rows<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        guard(|| {
            let mut rows: Vec<u8> = Vec::new();
            self.pending.clear();
            for n in 0..self.nodes.len() {
                if self.nodes[n].act.is_none() || self.nodes[n].sim.is_some() {
                    continue;
                }
                match self.row(py, &self.nodes[n].id)? {
                    Some(row) => {
                        rows.extend_from_slice(&(row as i64).to_ne_bytes());
                        self.pending.push(n);
                    }
                    None => self.nodes[n].sim = Some(0.0),
                }
            }
            Ok(PyBytes::new(py, &rows))
        })
    }

    /// The similarities of the rows of `sim_rows` (None: there were none).
    #[pyo3(signature = (sims=None))]
    fn set_sims(&mut self, py: Python<'_>, sims: Option<PyBuffer<f32>>) -> PyResult<()> {
        guard(|| {
            let sims = match &sims {
                Some(buffer) => buffer.to_vec(py)?,
                None => Vec::new(),
            };
            if sims.len() != self.pending.len() {
                return Err(PyValueError::new_err("one similarity per row is needed"));
            }
            for (&n, &s) in self.pending.iter().zip(&sims) {
                if !s.is_finite() {
                    return Err(PyValueError::new_err("similarity is not finite"));
                }
                self.nodes[n].sim = Some(f64::from(s));
            }
            self.pending.clear();
            let sims = self.nodes.iter().filter_map(|s| s.sim);
            self.top = sims.reduce(f64::max).unwrap_or(0.0);
            Ok(())
        })
    }

    /// (node, matrix row) of the `top` best nodes that have a vector, among the `top` best.
    fn expansion(&self, py: Python<'_>, top: usize) -> PyResult<Vec<(usize, usize)>> {
        guard(|| {
            let mut out = Vec::new();
            for (_, u) in self.ranked(py)?.into_iter().take(top) {
                if let Some(row) = self.row(py, &self.nodes[u].id)? {
                    out.push((u, row));
                }
            }
            Ok(out)
        })
    }

    /// The embedding neighbours of node `u` join: `scores` is matrix @ vector of u (at `row`).
    #[allow(clippy::too_many_arguments)]
    fn expand(
        &mut self,
        py: Python<'_>,
        u: usize,
        row: usize,
        scores: PyBuffer<f32>,
        mask: PyBuffer<u8>,
        k: i64,
        decay: f64,
    ) -> PyResult<()> {
        guard(|| {
            let s = &self.nodes[u];
            let (act, sim) = (s.act.unwrap_or(0.0), s.sim.unwrap_or(0.0));
            let base = if sim > act { sim } else { act };
            let hops = s.hops + 1;
            for (at, score) in top_k(py, &scores, &mask, Some(row), k)? {
                let score = f64::from(score);
                if score > 0.0 {
                    let n = self.node(text(&self.ids.bind(py).get_item(at)?)?);
                    self.bump(n, base * score * decay, Reason::Near(u), hops);
                }
            }
            Ok(())
        })
    }

    /// (id, total, reasons, hops) of every candidate, best first.
    fn candidates<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        guard(|| {
            let mut out = Vec::new();
            for (total, n) in self.ranked(py)? {
                let s = &self.nodes[n];
                let mut reasons = Vec::with_capacity(s.reasons.len());
                for &r in &s.reasons {
                    reasons.push(self.reason(py, r)?);
                }
                let id = self.external(&s.id)?;
                out.push((id, total, PyTuple::new(py, reasons)?, s.hops));
            }
            PyList::new(py, out)
        })
    }
}

/// Reciprocal rank fusion of the k best rows of each score vector and of one text ranking
/// (`text_ids`), minus `exclude`: the k best ids, without the user prefix.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn backfill<'py>(
    py: Python<'py>,
    ids: Bound<'py, PyList>,
    prefix: usize,
    scores: Vec<PyBuffer<f32>>,
    mask: Option<PyBuffer<u8>>,
    text_ids: Vec<String>,
    exclude: Vec<String>,
    k: i64,
) -> PyResult<Bound<'py, PyList>> {
    guard(|| {
        let external = |id: &str| -> PyResult<String> {
            let cut = id.get(prefix..);
            cut.map(str::to_owned)
                .ok_or_else(|| PyValueError::new_err("id without its user prefix"))
        };
        let mut lists: Vec<Vec<String>> = Vec::with_capacity(scores.len() + 1);
        for buffer in &scores {
            let Some(mask) = &mask else {
                return Err(PyValueError::new_err("scores need a mask"));
            };
            let mut ranking = Vec::new();
            for (row, _) in top_k(py, buffer, mask, None, k)? {
                ranking.push(external(text(&ids.get_item(row)?)?)?);
            }
            lists.push(ranking);
        }
        lists.push(text_ids);
        let mut fused: HashMap<&str, f64> = HashMap::new();
        for ranking in &lists {
            for (rank, id) in ranking.iter().enumerate() {
                *fused.entry(id).or_insert(0.0) += 1.0 / (60 + rank + 1) as f64;
            }
        }
        for id in &exclude {
            fused.remove(id.as_str());
        }
        let mut ranked: Vec<(&str, f64)> = fused.into_iter().collect();
        ranked.sort_unstable_by(|a, b| descending(a.1, b.1).then(a.0.cmp(b.0)));
        ranked.truncate(usize::try_from(k).unwrap_or(0));
        PyList::new(py, ranked.iter().map(|r| r.0))
    })
}
