#include "router.h"

#include <pybind11/stl.h>

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    py::class_<flb_router::Router>(m, "Router")
        .def(py::init<bool>(), py::arg("debug") = false)
        .def("set_layers", &flb_router::Router::set_layers, py::arg("layers"))
        .def("forward", &flb_router::Router::forward,
             py::call_guard<py::gil_scoped_release>(),
             py::arg("x"),
             py::arg("seq_dim") = 1,
             py::arg("keepdim") = true,
             py::arg("init_laterals") = std::vector<torch::Tensor>{},
             py::arg("init_backwards") = std::vector<torch::Tensor>{},
             py::arg("init_vars") = std::vector<std::vector<torch::Tensor>>{},
             py::arg("var_zeros") = std::vector<torch::Tensor>{},
             py::arg("max_iters") = 1,
             py::arg("converge_fraction") = 1.0,
             py::arg("stack_forwards") = false,
             py::arg("stack_laterals") = false,
             py::arg("stack_backwards") = false,
             py::arg("stack_zero") = torch::Tensor())
        .def("last_iters", &flb_router::Router::last_iters)
        .def("last_ticks", &flb_router::Router::last_ticks);
}