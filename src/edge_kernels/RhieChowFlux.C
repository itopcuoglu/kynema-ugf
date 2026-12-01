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
#include "Realm.h"
#include "SolutionOptions.h"
#include "utils/StkHelpers.h"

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

} // namespace kynema_ugf
} // namespace sierra
