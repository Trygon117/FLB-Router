#include "router.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    py::class_<flb_router::Router>(m, "Router")
        .def(py::init<bool>(), py::arg("debug") = false)
        .def("set_layers", &flb_router::Router::set_layers, py::arg("layers"))
        .def("forward", &flb_router::Router::forward,
             py::call_guard<py::gil_scoped_release>(),
             py::arg("x"), py::arg("seq_dim") = 1, py::arg("keepdim") = true);
}