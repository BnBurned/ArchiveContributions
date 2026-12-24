//! `archive._native`: the slow parts of Archive in Rust. `archive/native.py` loads it; without it
//! the Python code does the same work with the same results.
use pyo3::prelude::*;

mod score;

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("VERSION", env!("CARGO_PKG_VERSION"))?;
    score::register(m)
}
