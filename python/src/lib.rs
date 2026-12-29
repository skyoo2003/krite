//! `krite._krite`: the extension module; `krite/__init__.py` is the public API.

use pyo3::prelude::*;

#[pymodule]
mod _krite {
    use super::*;

    #[pymodule_init]
    fn init(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add("__version__", env!("CARGO_PKG_VERSION"))
    }
}
