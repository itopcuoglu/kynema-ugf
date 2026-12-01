// Copyright 2017 National Technology & Engineering Solutions of Sandia, LLC
// (NTESS), National Renewable Energy Laboratory, University of Texas Austin,
// Northwest Research Associates. Under the terms of Contract DE-NA0003525
// with NTESS, the U.S. Government retains certain rights in this software.
//
// This software is released under the BSD 3-clause license. See LICENSE file
// for more details.
//

#include "edge_kernels/RhieChowFlux.h"
#include "ngp_utils/NgpFieldManager.h"
#include "ngp_utils/NgpLoopUtils.h"
#include "Realm.h"
#include "SolutionOptions.h"
#include "utils/StkHelpers.h"

#include "stk_mesh/base/NgpMesh.hpp"

namespace sierra {
namespace kynema_ugf {

RhieChowEdgeFluxOp::RhieChowEdgeFluxOp(Realm& realm)
{
  const auto& meta = realm.meta_data();
  const auto& fieldMgr = realm.ngp_field_manager();
  ndim_ = meta.spatial_dimension();

  const unsigned GpdxID = get_field_ordinal(meta, "dpdx");
  const unsigned densityID =
    get_field_ordinal(meta, "density", stk::mesh::StateNP1);

  coordinates_ = fieldMgr.get_field<double>(
    get_field_ordinal(meta, realm.get_coordinates_name()));
  velocity_ = fieldMgr.get_field<double>(get_field_ordinal(
    meta, realm.does_mesh_move() && !realm.has_mesh_deformation()
            ? "velocity_rtm"
            : "velocity"));
  pressure_ = fieldMgr.get_field<double>(get_field_ordinal(meta, "pressure"));
  density_ = fieldMgr.get_field<double>(densityID);
  Gpdx_ = fieldMgr.get_field<double>(GpdxID);
  udiag_ = fieldMgr.get_field<double>(get_field_ordinal(meta, "momentum_diag"));
  edgeAreaVec_ = fieldMgr.get_field<double>(
    get_field_ordinal(meta, "edge_area_vector", stk::topology::EDGE_RANK));

  // Non-orthogonal correction factor
  nocFac_ = realm.get_noc_usage("pressure") ? 1.0 : 0.0;

  // Interpolation option for rho*U
  interpTogether_ = realm.get_mdot_interp();
  omInterpTogether_ = 1.0 - interpTogether_;

  consistentCoeffs_ = realm.solutionOptions_->rhieChowConsistentCoeffs_;
  if (consistentCoeffs_) {
    gamma1OverDt_ = realm.get_gamma1() / realm.get_time_step();
  }

  fluxHistory_ = realm.solutionOptions_->rhieChowFluxHistory_;
  if (fluxHistory_) {
    const DblType dt = realm.get_time_step();
    gamma2OverDt_ = realm.get_gamma2() / dt;
    gamma3OverDt_ = realm.get_gamma3() / dt;

    qN_ = fieldMgr.get_field<double>(get_field_ordinal(
      meta, rhieChowFluxDefectName, stk::mesh::StateN,
      stk::topology::EDGE_RANK));
    qN_.sync_to_device();

    // BDF1 runs keep only two states, and gamma3 is zero for them
    hasNm1_ = realm.number_of_states() > 2;
    if (hasNm1_) {
      qNm1_ = fieldMgr.get_field<double>(get_field_ordinal(
        meta, rhieChowFluxDefectName, stk::mesh::StateNM1,
        stk::topology::EDGE_RANK));
      qNm1_.sync_to_device();
    }
  }

  addBalancedForcing_ = realm.solutionOptions_->use_balanced_buoyancy_force_;
  if (addBalancedForcing_) {
    const auto& solnOptsGravity =
      realm.solutionOptions_->get_gravity_vector(ndim_);
    for (int d = 0; d < ndim_; ++d) {
      gravity_[d] = solnOptsGravity[d];
    }
  }

  source_ =
    !addBalancedForcing_
      ? fieldMgr.get_field<double>(GpdxID)
      : fieldMgr.get_field<double>(get_field_ordinal(meta, "buoyancy_source"));
  sourceMask_ = !addBalancedForcing_
                  ? fieldMgr.get_field<double>(densityID)
                  : fieldMgr.get_field<double>(
                      get_field_ordinal(meta, "buoyancy_source_mask"));

  if (realm.has_mesh_deformation()) {
    needsGcl_ = true;
    edgeFaceVelMag_ = fieldMgr.get_field<double>(get_field_ordinal(
      meta, "edge_face_velocity_mag", stk::topology::EDGE_RANK));
    edgeFaceVelMag_.sync_to_device();
  }

  coordinates_.sync_to_device();
  velocity_.sync_to_device();
  Gpdx_.sync_to_device();
  density_.sync_to_device();
  pressure_.sync_to_device();
  udiag_.sync_to_device();
  edgeAreaVec_.sync_to_device();
  source_.sync_to_device();
  sourceMask_.sync_to_device();
}

void
record_rhie_chow_flux_defects(Realm& realm)
{
  using EntityInfoType = kynema_ugf_ngp::EntityInfo<stk::mesh::NgpMesh>;
  using MeshIndex =
    kynema_ugf_ngp::NGPMeshTraits<stk::mesh::NgpMesh>::MeshIndex;

  const auto& meta = realm.meta_data();
  const auto& ngpMesh = realm.ngp_mesh();
  const auto& fieldMgr = realm.ngp_field_manager();
  const int ndim = meta.spatial_dimension();

  // Interior edges: q = mdot - (rho u . A - rho w_gcl)
  {
    const RhieChowEdgeFluxOp rhieChow(realm);

    auto mdot = fieldMgr.get_field<double>(
      get_field_ordinal(meta, "mass_flow_rate", stk::topology::EDGE_RANK));
    auto q = fieldMgr.get_field<double>(get_field_ordinal(
      meta, rhieChowFluxDefectName, stk::mesh::StateNP1,
      stk::topology::EDGE_RANK));
    mdot.sync_to_device();
    q.clear_sync_state();

    const stk::mesh::Selector sel =
      meta.locally_owned_part() &
      stk::mesh::selectField(
        *meta.get_field(stk::topology::EDGE_RANK, rhieChowFluxDefectName)) &
      !(realm.get_inactive_selector());

    kynema_ugf_ngp::run_edge_algorithm(
      "record_rhie_chow_flux_defect", ngpMesh, sel,
      KOKKOS_LAMBDA(const EntityInfoType& einfo) {
        const auto& nodes = einfo.entityNodes;
        const auto nodeL = ngpMesh.fast_mesh_index(nodes[0]);
        const auto nodeR = ngpMesh.fast_mesh_index(nodes[1]);

        q.get(einfo.meshIdx, 0) =
          mdot.get(einfo.meshIdx, 0) -
          rhieChow.advective_flux(einfo.meshIdx, nodeL, nodeR);
      });
    q.modify_on_device();
  }

  // Open boundaries: q_b = mdot_b - rho u . A at each face integration point,
  // whose node is the face node with the same ordinal
  const auto sideRank = meta.side_rank();
  const auto* qOpenField = meta.get_field(sideRank, openRhieChowFluxDefectName);
  if (qOpenField == nullptr)
    return;

  auto q = fieldMgr.get_field<double>(get_field_ordinal(
    meta, openRhieChowFluxDefectName, stk::mesh::StateNP1, sideRank));
  auto openMdot = fieldMgr.get_field<double>(
    get_field_ordinal(meta, "open_mass_flow_rate", sideRank));
  auto area = fieldMgr.get_field<double>(
    get_field_ordinal(meta, "exposed_area_vector", sideRank));
  auto velocity = fieldMgr.get_field<double>(get_field_ordinal(
    meta, realm.does_mesh_move() ? "velocity_rtm" : "velocity"));
  auto density = fieldMgr.get_field<double>(
    get_field_ordinal(meta, "density", stk::mesh::StateNP1));
  openMdot.sync_to_device();
  area.sync_to_device();
  velocity.sync_to_device();
  density.sync_to_device();
  q.clear_sync_state();

  const stk::mesh::Selector sel = meta.locally_owned_part() &
                                  stk::mesh::selectField(*qOpenField) &
                                  !(realm.get_inactive_selector());

  kynema_ugf_ngp::run_entity_algorithm(
    "record_open_rhie_chow_flux_defect", ngpMesh, sideRank, sel,
    KOKKOS_LAMBDA(const MeshIndex& mi) {
      const auto nodes = ngpMesh.get_nodes(sideRank, mi);
      const int numIp = nodes.size();
      for (int ip = 0; ip < numIp; ++ip) {
        const auto node = ngpMesh.fast_mesh_index(nodes[ip]);
        double uA = 0.0;
        for (int d = 0; d < ndim; ++d) {
          uA += velocity.get(node, d) * area.get(mi, ip * ndim + d);
        }
        q.get(mi, ip) = openMdot.get(mi, ip) - density.get(node, 0) * uA;
      }
    });
  q.modify_on_device();
}

} // namespace kynema_ugf
} // namespace sierra
