#pragma once
//
// node_binding.h - the N-API addon: argument readers, result builders and the functions it exports.
//
#include <node_api.h>

#include <cstddef>
#include <cstdint>
#include <vector>

#include "glb_core.h"

namespace node_binding {

struct Typed {
    napi_typedarray_type type = napi_uint8_array;
    size_t length = 0;
    void* data = nullptr;
};

bool is_nullish(napi_env env, napi_value value);
bool read_typed(napi_env env, napi_value value, Typed& out);
napi_value fail(napi_env env, const char* message);
napi_value to_buffer(napi_env env, const std::vector<uint8_t>& bytes);
template <typename T>
napi_value to_typed(napi_env env, const std::vector<T>& values, napi_typedarray_type type);
// Colours as RGBA8 (Uint8Array, 4 per item) or floats in [0, 1] (Float32Array, 3 or 4 per item).
bool read_colors(napi_env env, napi_value value, size_t count, std::vector<uint8_t>& rgba, bool& present);
double read_number(napi_env env, napi_value object, const char* key, double fallback);
void read_numbers(napi_env env, napi_value object, const char* key, float* out, uint32_t count);
glbcore::Material read_material(napi_env env, napi_value object);
napi_value material_object(napi_env env, const glbcore::Material& material);

// encodePointCloud(positions: Float32Array, colors?: Uint8Array | Float32Array | null): Buffer
napi_value EncodePointCloud(napi_env env, napi_callback_info info);
// encodeMesh(positions, normals, indices, colors?, material?): Buffer
napi_value EncodeMesh(napi_env env, napi_callback_info info);
// decodeGLB(bytes: Uint8Array): Array<{ mode, positions, normals, colors, indices, material }>
napi_value DecodeGLB(napi_env env, napi_callback_info info);
// colorsByType(types: Uint16Array): Uint8Array (RGBA8)
napi_value ColorsByType(napi_env env, napi_callback_info info);
// propertyColors(values: Float32Array, min: number, max: number, gradient: number): Uint8Array (RGBA8)
napi_value PropertyColors(napi_env env, napi_callback_info info);
// taubinSmooth(positions: Float32Array, indices: Uint32Array, iterations: number): void (in place)
napi_value TaubinSmooth(napi_env env, napi_callback_info info);

void define(napi_env env, napi_value exports, const char* name, napi_callback callback);
napi_value Init(napi_env env, napi_value exports);

}  // namespace node_binding
