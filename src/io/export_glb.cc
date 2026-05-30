/*
 *  OpenSCAD (www.openscad.org)
 *  Copyright (C) 2009-2025 Clifford Wolf <clifford@clifford.at> and
 *                          Marius Kintel <marius@kintel.net>
 *
 *  GLB export contributed by Ranch Hand Robotics, LLC (ranchhandrobotics.com)
 *
 *  This program is free software; you can redistribute it and/or modify
 *  it under the terms of the GNU General Public License as published by
 *  the Free Software Foundation; either version 2 of the License, or
 *  (at your option) any later version.
 *
 *  As a special exception, you have permission to link this program
 *  with the CGAL library and distribute executables, as long as you
 *  follow the requirements of the GNU GPL in regard to all of the
 *  software in the executable aside from CGAL.
 *
 *  This program is distributed in the hope that it will be useful,
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *  GNU General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public License
 *  along with this program; if not, write to the Free Software
 *  Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA  02111-1307  USA
 *
 */

// tinygltf is header-only. We use the project's nlohmann/json and disable
// stb_image since we write geometry only (no texture data).
#define TINYGLTF_NO_STB_IMAGE
#define TINYGLTF_NO_STB_IMAGE_WRITE
#define TINYGLTF_NO_INCLUDE_JSON
#define TINYGLTF_IMPLEMENTATION
#include "json/json.hpp"
#include "tiny_gltf.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <ostream>
#include <string>
#include <vector>

#include "Feature.h"
#include "core/CSGNode.h"
#include "geometry/Geometry.h"
#include "geometry/PolySet.h"
#include "geometry/PolySetUtils.h"
#include "geometry/linalg.h"
#include "glview/ColorMap.h"
#include "io/export.h"
#include "utils/printutils.h"

namespace {

// Append raw bytes of a value to a byte vector.
template <typename T>
void append_bytes(std::vector<unsigned char>& buf, T value)
{
  const auto* p = reinterpret_cast<const unsigned char*>(&value);
  buf.insert(buf.end(), p, p + sizeof(T));
}

// Pad a byte buffer to a 4-byte boundary (GLB requirement).
void pad_to_4(std::vector<unsigned char>& buf, unsigned char pad_byte = 0x00)
{
  while (buf.size() % 4 != 0) buf.push_back(pad_byte);
}

struct ColorGroup {
  Color4f color;
  std::vector<size_t> triangle_indices; // indices into ps->indices
};

// Collect triangle groups by color.  Triangles with color_index == -1 use
// defaultColor.  Groups preserve insertion order so output is deterministic.
std::vector<ColorGroup> build_color_groups(const PolySet& ps, const Color4f& defaultColor)
{
  std::map<Color4f, size_t> color_to_group;
  std::vector<ColorGroup> groups;

  for (size_t i = 0; i < ps.indices.size(); ++i) {
    int ci = (i < ps.color_indices.size()) ? ps.color_indices[i] : -1;
    Color4f col = (ci >= 0 && ci < static_cast<int>(ps.colors.size()))
                    ? ps.colors[ci]
                    : defaultColor;

    auto it = color_to_group.find(col);
    if (it == color_to_group.end()) {
      color_to_group[col] = groups.size();
      groups.push_back({col, {i}});
    } else {
      groups[it->second].triangle_indices.push_back(i);
    }
  }
  return groups;
}

// Append one mesh primitive (vertex + index buffers + accessors + material)
// for a single ColorGroup into the tinygltf Model.
void append_primitive(tinygltf::Model& model, tinygltf::Mesh& mesh,
                      const PolySet& ps, const ColorGroup& group, int material_idx)
{
  // Re-index vertices for this group only.
  std::map<size_t, uint32_t> vertex_remap;
  std::vector<uint32_t> local_indices;
  local_indices.reserve(group.triangle_indices.size() * 3);

  for (size_t tri_i : group.triangle_indices) {
    const auto& face = ps.indices[tri_i];
    for (size_t vi = 0; vi < face.size(); ++vi) {
      size_t global_vi = face[vi];
      auto it = vertex_remap.find(global_vi);
      if (it == vertex_remap.end()) {
        uint32_t local = static_cast<uint32_t>(vertex_remap.size());
        vertex_remap[global_vi] = local;
        local_indices.push_back(local);
      } else {
        local_indices.push_back(it->second);
      }
    }
  }

  const uint32_t num_vertices = static_cast<uint32_t>(vertex_remap.size());
  const uint32_t num_indices  = static_cast<uint32_t>(local_indices.size());

  // Build ordered vertex list.
  std::vector<const Vector3d*> ordered_verts(num_vertices);
  for (const auto& [global_vi, local_vi] : vertex_remap) {
    ordered_verts[local_vi] = &ps.vertices[global_vi];
  }

  // Compute bounding box for the position accessor (required by GLTF spec).
  double xmin = std::numeric_limits<double>::max(), xmax = std::numeric_limits<double>::lowest();
  double ymin = xmin, ymax = xmax, zmin = xmin, zmax = xmax;
  for (const auto* v : ordered_verts) {
    xmin = std::min(xmin, (*v)[0]); xmax = std::max(xmax, (*v)[0]);
    ymin = std::min(ymin, (*v)[1]); ymax = std::max(ymax, (*v)[1]);
    zmin = std::min(zmin, (*v)[2]); zmax = std::max(zmax, (*v)[2]);
  }

  // Binary buffer already exists at index 0; we append to it.
  auto& bin = model.buffers[0].data;

  // --- Position buffer view ---
  const size_t pos_byte_offset = bin.size();
  for (const auto* v : ordered_verts) {
    append_bytes(bin, static_cast<float>((*v)[0]));
    append_bytes(bin, static_cast<float>((*v)[1]));
    append_bytes(bin, static_cast<float>((*v)[2]));
  }
  pad_to_4(bin);

  tinygltf::BufferView pos_bv;
  pos_bv.buffer     = 0;
  pos_bv.byteOffset = pos_byte_offset;
  pos_bv.byteLength = num_vertices * 3 * sizeof(float);
  pos_bv.target     = TINYGLTF_TARGET_ARRAY_BUFFER;
  const int pos_bv_idx = static_cast<int>(model.bufferViews.size());
  model.bufferViews.push_back(pos_bv);

  tinygltf::Accessor pos_acc;
  pos_acc.bufferView    = pos_bv_idx;
  pos_acc.byteOffset    = 0;
  pos_acc.componentType = TINYGLTF_COMPONENT_TYPE_FLOAT;
  pos_acc.count         = num_vertices;
  pos_acc.type          = TINYGLTF_TYPE_VEC3;
  pos_acc.minValues     = {xmin, ymin, zmin};
  pos_acc.maxValues     = {xmax, ymax, zmax};
  const int pos_acc_idx = static_cast<int>(model.accessors.size());
  model.accessors.push_back(pos_acc);

  // --- Index buffer view ---
  const size_t idx_byte_offset = bin.size();
  for (uint32_t idx : local_indices) {
    append_bytes(bin, idx);
  }
  pad_to_4(bin);

  tinygltf::BufferView idx_bv;
  idx_bv.buffer     = 0;
  idx_bv.byteOffset = idx_byte_offset;
  idx_bv.byteLength = num_indices * sizeof(uint32_t);
  idx_bv.target     = TINYGLTF_TARGET_ELEMENT_ARRAY_BUFFER;
  const int idx_bv_idx = static_cast<int>(model.bufferViews.size());
  model.bufferViews.push_back(idx_bv);

  tinygltf::Accessor idx_acc;
  idx_acc.bufferView    = idx_bv_idx;
  idx_acc.byteOffset    = 0;
  idx_acc.componentType = TINYGLTF_COMPONENT_TYPE_UNSIGNED_INT;
  idx_acc.count         = num_indices;
  idx_acc.type          = TINYGLTF_TYPE_SCALAR;
  const int idx_acc_idx = static_cast<int>(model.accessors.size());
  model.accessors.push_back(idx_acc);

  // --- Primitive ---
  tinygltf::Primitive prim;
  prim.attributes["POSITION"] = pos_acc_idx;
  prim.indices                = idx_acc_idx;
  prim.material               = material_idx;
  prim.mode                   = TINYGLTF_MODE_TRIANGLES;
  mesh.primitives.push_back(prim);
}

void append_primitive_transformed(tinygltf::Model& model, tinygltf::Mesh& mesh,
                                  const PolySet& ps, const Transform3d& matrix,
                                  const ColorGroup& group, int material_idx)
{
  std::map<size_t, uint32_t> vertex_remap;
  std::vector<uint32_t> local_indices;
  local_indices.reserve(group.triangle_indices.size() * 3);

  for (size_t tri_i : group.triangle_indices) {
    const auto& face = ps.indices[tri_i];
    for (size_t vi = 0; vi < face.size(); ++vi) {
      size_t global_vi = face[vi];
      auto it = vertex_remap.find(global_vi);
      if (it == vertex_remap.end()) {
        uint32_t local = static_cast<uint32_t>(vertex_remap.size());
        vertex_remap[global_vi] = local;
        local_indices.push_back(local);
      } else {
        local_indices.push_back(it->second);
      }
    }
  }

  const uint32_t num_vertices = static_cast<uint32_t>(vertex_remap.size());
  const uint32_t num_indices  = static_cast<uint32_t>(local_indices.size());

  std::vector<Vector3d> ordered_verts(num_vertices);
  for (const auto& [global_vi, local_vi] : vertex_remap) {
    ordered_verts[local_vi] = matrix * ps.vertices[global_vi];
  }

  double xmin = std::numeric_limits<double>::max(), xmax = std::numeric_limits<double>::lowest();
  double ymin = xmin, ymax = xmax, zmin = xmin, zmax = xmax;
  for (const auto& v : ordered_verts) {
    xmin = std::min(xmin, v[0]); xmax = std::max(xmax, v[0]);
    ymin = std::min(ymin, v[1]); ymax = std::max(ymax, v[1]);
    zmin = std::min(zmin, v[2]); zmax = std::max(zmax, v[2]);
  }

  auto& bin = model.buffers[0].data;

  const size_t pos_byte_offset = bin.size();
  for (const auto& v : ordered_verts) {
    append_bytes(bin, static_cast<float>(v[0]));
    append_bytes(bin, static_cast<float>(v[1]));
    append_bytes(bin, static_cast<float>(v[2]));
  }
  pad_to_4(bin);

  tinygltf::BufferView pos_bv;
  pos_bv.buffer     = 0;
  pos_bv.byteOffset = pos_byte_offset;
  pos_bv.byteLength = num_vertices * 3 * sizeof(float);
  pos_bv.target     = TINYGLTF_TARGET_ARRAY_BUFFER;
  const int pos_bv_idx = static_cast<int>(model.bufferViews.size());
  model.bufferViews.push_back(pos_bv);

  tinygltf::Accessor pos_acc;
  pos_acc.bufferView    = pos_bv_idx;
  pos_acc.byteOffset    = 0;
  pos_acc.componentType = TINYGLTF_COMPONENT_TYPE_FLOAT;
  pos_acc.count         = num_vertices;
  pos_acc.type          = TINYGLTF_TYPE_VEC3;
  pos_acc.minValues     = {xmin, ymin, zmin};
  pos_acc.maxValues     = {xmax, ymax, zmax};
  const int pos_acc_idx = static_cast<int>(model.accessors.size());
  model.accessors.push_back(pos_acc);

  const size_t idx_byte_offset = bin.size();
  for (uint32_t idx : local_indices) {
    append_bytes(bin, idx);
  }
  pad_to_4(bin);

  tinygltf::BufferView idx_bv;
  idx_bv.buffer     = 0;
  idx_bv.byteOffset = idx_byte_offset;
  idx_bv.byteLength = num_indices * sizeof(uint32_t);
  idx_bv.target     = TINYGLTF_TARGET_ELEMENT_ARRAY_BUFFER;
  const int idx_bv_idx = static_cast<int>(model.bufferViews.size());
  model.bufferViews.push_back(idx_bv);

  tinygltf::Accessor idx_acc;
  idx_acc.bufferView    = idx_bv_idx;
  idx_acc.byteOffset    = 0;
  idx_acc.componentType = TINYGLTF_COMPONENT_TYPE_UNSIGNED_INT;
  idx_acc.count         = num_indices;
  idx_acc.type          = TINYGLTF_TYPE_SCALAR;
  const int idx_acc_idx = static_cast<int>(model.accessors.size());
  model.accessors.push_back(idx_acc);

  tinygltf::Primitive prim;
  prim.attributes["POSITION"] = pos_acc_idx;
  prim.indices                = idx_acc_idx;
  prim.material               = material_idx;
  prim.mode                   = TINYGLTF_MODE_TRIANGLES;
  mesh.primitives.push_back(prim);
}

tinygltf::Material make_material(const Color4f& col)
{
  float r = 1.0f, g = 1.0f, b = 1.0f, a = 1.0f;
  col.getRgba(r, g, b, a);

  tinygltf::Material mat;
  mat.pbrMetallicRoughness.baseColorFactor = {r, g, b, a};
  mat.pbrMetallicRoughness.metallicFactor  = 0.0;
  mat.pbrMetallicRoughness.roughnessFactor = 1.0;
  mat.doubleSided = true;
  mat.alphaMode   = (a < 1.0f) ? "BLEND" : "OPAQUE";
  return mat;
}

Color4f preview_highlight_color()
{
  return {255, 81, 81, 128};
}

Color4f preview_background_color()
{
  return {180, 180, 180, 128};
}

void append_csg_products(tinygltf::Model& model, tinygltf::Mesh& gltf_mesh,
                         const CSGProducts *products, const Color4f& materialFront,
                         const Color4f& cutoutColor, const Color4f& highlightColor,
                         const Color4f& backgroundColor, bool forceHighlight,
                         bool forceBackground)
{
  if (!products) {
    return;
  }

  for (const auto& product : products->products) {
    for (const auto& csgobj : product.intersections) {
      if (!csgobj.leaf || !csgobj.leaf->polyset) {
        continue;
      }

      auto ps = csgobj.leaf->polyset;
      if (!ps->isTriangular()) {
        ps = PolySetUtils::tessellate_faces(*ps);
      }
      if (!ps || ps->indices.empty()) {
        continue;
      }

      if (forceHighlight || forceBackground) {
        const Color4f forced = forceHighlight ? highlightColor : backgroundColor;
        const int mat_idx = static_cast<int>(model.materials.size());
        model.materials.push_back(make_material(forced));

        ColorGroup group;
        group.color = forced;
        group.triangle_indices.reserve(ps->indices.size());
        for (size_t i = 0; i < ps->indices.size(); ++i) {
          group.triangle_indices.push_back(i);
        }

        append_primitive_transformed(model, gltf_mesh, *ps, csgobj.leaf->matrix, group, mat_idx);
      } else {
        const Color4f defaultColor = csgobj.leaf->color.isValid() ? csgobj.leaf->color : materialFront;
        const std::vector<ColorGroup> groups = build_color_groups(*ps, defaultColor);
        for (const auto& group : groups) {
          const int mat_idx = static_cast<int>(model.materials.size());
          model.materials.push_back(make_material(group.color));
          append_primitive_transformed(model, gltf_mesh, *ps, csgobj.leaf->matrix, group, mat_idx);
        }
      }
    }

    for (const auto& csgobj : product.subtractions) {
      if (!csgobj.leaf || !csgobj.leaf->polyset) {
        continue;
      }

      auto ps = csgobj.leaf->polyset;
      if (!ps->isTriangular()) {
        ps = PolySetUtils::tessellate_faces(*ps);
      }
      if (!ps || ps->indices.empty()) {
        continue;
      }

      const Color4f forced = forceHighlight ? highlightColor : (forceBackground ? backgroundColor : cutoutColor);
      const int mat_idx = static_cast<int>(model.materials.size());
      model.materials.push_back(make_material(forced));

      ColorGroup group;
      group.color = forced;
      group.triangle_indices.reserve(ps->indices.size());
      for (size_t i = 0; i < ps->indices.size(); ++i) {
        group.triangle_indices.push_back(i);
      }

      append_primitive_transformed(model, gltf_mesh, *ps, csgobj.leaf->matrix, group, mat_idx);
    }
  }
}

} // namespace

void export_glb(const std::shared_ptr<const Geometry>& geom, std::ostream& output,
                const ExportInfo& exportInfo)
{
  const bool hasDebugModifierProducts = exportInfo.glbHighlightsProducts ||
                                        exportInfo.glbBackgroundProducts;
  const bool useModifierProducts = hasDebugModifierProducts;

  if (useModifierProducts) {
    tinygltf::Model model;
    model.asset.version   = "2.0";
    model.asset.generator = EXPORT_CREATOR;
    model.buffers.emplace_back();

    tinygltf::Mesh gltf_mesh;
    gltf_mesh.name = "OpenSCAD Model";

    const auto *cs = exportInfo.colorScheme;
    const Color4f materialFront = cs ? ColorMap::getColor(*cs, RenderColor::OPENCSG_FACE_FRONT_COLOR)
                                     : exportInfo.defaultColor;
    const Color4f cutoutColor = cs ? ColorMap::getColor(*cs, RenderColor::OPENCSG_FACE_BACK_COLOR)
                                   : exportInfo.defaultColor;
    const Color4f highlightColor = preview_highlight_color();
    const Color4f backgroundColor = preview_background_color();

    const auto append_polyset_root = [&]() {
      std::shared_ptr<const PolySet> ps = PolySetUtils::getGeometryAsPolySet(geom);
      if (!ps) {
        return;
      }
      if (!ps->isTriangular()) {
        ps = PolySetUtils::tessellate_faces(*ps);
      }
      if (Feature::ExperimentalPredictibleOutput.is_enabled()) {
        ps = createSortedPolySet(*ps);
      }

      const Color4f defaultColor = exportInfo.defaultColor;
      const std::vector<ColorGroup> groups = build_color_groups(*ps, defaultColor);
      for (const auto& group : groups) {
        const int mat_idx = static_cast<int>(model.materials.size());
        model.materials.push_back(make_material(group.color));
        append_primitive(model, gltf_mesh, *ps, group, mat_idx);
      }
    };

    // Always export the base model from finalized PolySet geometry so nested
    // color()/alpha assignments survive complex CSG trees.
    //
    // Debug modifiers (#, %) are then added as transparent overlays below.
    // This avoids leaking raw CSG subtraction operands into the base model,
    // which can otherwise appear as incorrect opaque cutouts.
    append_polyset_root();

    append_csg_products(model, gltf_mesh, exportInfo.glbHighlightsProducts,
                        materialFront, cutoutColor, highlightColor, backgroundColor,
                        true, false);
    append_csg_products(model, gltf_mesh, exportInfo.glbBackgroundProducts,
                        materialFront, cutoutColor, highlightColor, backgroundColor,
                        false, true);

    if (gltf_mesh.primitives.empty()) {
      LOG(message_group::Warning, "GLB export: no primitives generated from CSG products, falling back to PolySet export");
    } else {
      model.buffers[0].name = "geometry";
      model.meshes.push_back(gltf_mesh);

      tinygltf::Node node;
      node.mesh = 0;
      model.nodes.push_back(node);

      tinygltf::Scene scene;
      scene.nodes = {0};
      model.scenes.push_back(scene);
      model.defaultScene = 0;

      tinygltf::TinyGLTF writer;
      if (!writer.WriteGltfSceneToStream(&model, output, /*prettyPrint=*/false, /*writeBinary=*/true)) {
        LOG(message_group::Export_Error, "GLB export: failed to write GLB stream");
      }
      return;
    }
  }

  // Always use the PolySet-based path for root geometry so that per-triangle
  // color_indices (set by color() calls, including transparency) are preserved.
  std::shared_ptr<const PolySet> ps = PolySetUtils::getGeometryAsPolySet(geom);
  if (!ps) {
    LOG(message_group::Export_Error, "GLB export: failed to convert geometry to PolySet");
    return;
  }
  if (!ps->isTriangular()) {
    ps = PolySetUtils::tessellate_faces(*ps);
  }
  if (Feature::ExperimentalPredictibleOutput.is_enabled()) {
    ps = createSortedPolySet(*ps);
  }

  const Color4f defaultColor = exportInfo.defaultColor;
  const std::vector<ColorGroup> groups = build_color_groups(*ps, defaultColor);

  tinygltf::Model model;
  model.asset.version   = "2.0";
  model.asset.generator = EXPORT_CREATOR;

  // Single binary buffer — primitives append into it.
  model.buffers.emplace_back();

  tinygltf::Mesh gltf_mesh;
  gltf_mesh.name = "OpenSCAD Model";

  for (const auto& group : groups) {
    const int mat_idx = static_cast<int>(model.materials.size());
    model.materials.push_back(make_material(group.color));
    append_primitive(model, gltf_mesh, *ps, group, mat_idx);
  }

  model.buffers[0].name = "geometry";

  model.meshes.push_back(gltf_mesh);

  tinygltf::Node node;
  node.mesh = 0;
  model.nodes.push_back(node);

  tinygltf::Scene scene;
  scene.nodes = {0};
  model.scenes.push_back(scene);
  model.defaultScene = 0;

  tinygltf::TinyGLTF writer;
  if (!writer.WriteGltfSceneToStream(&model, output, /*prettyPrint=*/false, /*writeBinary=*/true)) {
    LOG(message_group::Export_Error, "GLB export: failed to write GLB stream");
  }
}
