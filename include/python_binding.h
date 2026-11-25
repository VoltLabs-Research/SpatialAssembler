#pragma once
//
// python_binding.h - the pybind11 module: buffer readers and the functions it exports.
//
#include <pybind11/pybind11.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "glb_core.h"

namespace py = pybind11;

namespace python_binding {

struct View {
    const uint8_t* data = nullptr;
    size_t items = 0;
    std::string format;
};

View view_of(const py::buffer& buffer);
bool is_float32(const View& view);
std::vector<float> floats_of(const py::buffer& buffer, const char* name);
// RGBA8 bytes (4 per item) or float32 in [0, 1] (3 or 4 per item); None for no colours.
bool colors_of(const py::object& colors, size_t count, std::vector<uint8_t>& rgba);
glbcore::Material material_of(const py::object& source);
py::bytes bytes_of(const std::vector<uint8_t>& value);

py::bytes encode_point_cloud(py::buffer positions, py::object colors);
py::bytes encode_mesh(py::buffer positions, py::buffer normals, py::buffer indices, py::object colors, py::object material);
py::list decode_glb(py::bytes data);
py::bytes colors_by_type(py::buffer types);

}  // namespace python_binding
