#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/buffer_info.h>
#include "ndarray.hpp"
#include "ops.hpp"


#define STRINGIFY(x) #x
#define MACRO_STRINGIFY(x) STRINGIFY(x)


namespace py = pybind11;

PYBIND11_MODULE(hplinalg, m) {
    m.def("sum", &sum, "Sum of all elements");
    m.def("mean", &mean, "Mean of all elements");
    m.def("max", &max, "Maximum element");
    m.def("min", &min, "Minimum element");
    m.def("dot", &dot, "Vector dot product");
    m.def("matvec", &matvec, "Matrix-vector product");

    m.doc() = R"pbdoc(
        Pybind11 example plugin
        -----------------------

        .. currentmodule:: cmake_example

        .. autosummary::
           :toctree: _generate

           add
           subtract
    )pbdoc";

    py::class_<NDArray, std::shared_ptr<NDArray>>(m, "NDArray", py::buffer_protocol())
        .def(py::init([](py::tuple shape) {
            std::vector<size_t> shp;
            for (auto s : shape)
                shp.push_back(s.cast<size_t>());
            return std::make_shared<NDArray>(shp);
        }))
        .def("__len__", &NDArray::size)
        .def("__getitem__", [](const NDArray& a, py::tuple idx)
        {
            std::vector<size_t> indices;
            for (auto i:idx) indices.push_back(i.cast<size_t>());
            return a.at(indices);
        })
        .def("__setitem__", [](NDArray& a, py::tuple idx, double v)
        {
            std::vector<size_t> indices;
            for (auto i:idx) indices.push_back(i.cast<size_t>());
            a.at(indices) = v;
        })
        .def("__getitem__", [](const NDArray& a, size_t i) {
            return a.at(std::vector<size_t>{i});
        })
        .def("__setitem__", [](NDArray& a, size_t i, double v) {
            a.at(std::vector<size_t>{i}) = v;
        })
        .def("__matmul__", [](const NDArray& a, const NDArray& b) -> py::object {
            if (a.ndim() == 1 && b.ndim() == 1) {
                return py::float_(dot(a, b));
            }
            if (a.ndim() == 2 && b.ndim() == 1) {
                return py::cast(matvec(a, b));
            }
            throw std::runtime_error("Unsupported @ operands");
        })
        .def("sum", [](const NDArray& a) {
            return sum(a);
        })
        .def("mean", [](const NDArray& a) {
            return mean(a);
        })
        .def("max", [](const NDArray& a) {
            return max(a);
        })
        .def("min", [](const NDArray& a) {
            return min(a);
        })
        .def("__add__", &add_broadcast)
        .def("__mul__", &mul_broadcast)
        .def("__iadd__", [](NDArray& a, const NDArray& b) -> NDArray& {
            add_broadcast_inplace(a, b);
            return a;
        })
        .def("__imul__", [](NDArray& a, const NDArray& b) -> NDArray& {
            mul_broadcast_inplace(a, b);
            return a;
        })
        .def("__add__", [](const std::shared_ptr<NDArray>& a, double s)
        {
            return add_scalar(a,s);
        })
        .def("__radd__", [](const std::shared_ptr<NDArray>& a, double s)
        {
            return add_scalar(a,s);
        })
        .def("__mul__", [](const std::shared_ptr<NDArray>& a, double s)
        {
            return mul_scalar(a,s);
        })
        .def("__rmul__", [](const std::shared_ptr<NDArray>& a, double s)
        {
            return mul_scalar(a,s);
        })
        .def("__iadd__", [](NDArray& a,double s) -> NDArray& {
            add_scalar_inplace(a,s);
            return a;
        })
        .def("__imul__", [](NDArray& a,double s) -> NDArray& {
            mul_scalar_inplace(a,s);
            return a;
        })
        .def_buffer([](NDArray& a) -> py::buffer_info {
            std::vector<py::ssize_t> shape, strides;
            for (size_t i=0;i<a.ndim();++i)
            {
                shape.push_back(a.shape()[i]);
                strides.push_back(a.strides()[i]*sizeof(double));
            }
            return py::buffer_info(
                a.data(),
                sizeof(double),
                py::format_descriptor<double>::format(),
                a.ndim(),
                shape,
                strides
            );
        });



    m.attr("__version__") = "0.0.1";

}
