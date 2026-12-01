// Copyright 2017 National Technology & Engineering Solutions of Sandia, LLC
// (NTESS), National Renewable Energy Laboratory, University of Texas Austin,
// Northwest Research Associates. Under the terms of Contract DE-NA0003525
// with NTESS, the U.S. Government retains certain rights in this software.
//
// This software is released under the BSD 3-clause license. See LICENSE file
// for more details.
//

#include "ngp_algorithms/MdotEdgeAlg.h"
#include "edge_kernels/RhieChowFlux.h"
#include "ngp_utils/NgpLoopUtils.h"
#include "ngp_utils/NgpFieldOps.h"
#include "ngp_utils/NgpFieldManager.h"
#include "Realm.h"
#include "SolutionOptions.h"
#include "utils/StkHelpers.h"
#include "stk_mesh/base/NgpMesh.hpp"
#include "stk_mesh/base/NgpField.hpp"

namespace sierra {
namespace kynema_ugf {

MdotEdgeAlg::MdotEdgeAlg(Realm& realm, stk::mesh::Part* part)
  : Algorithm(realm, part),
    massFlowRate_(get_field_ordinal(
      realm.meta_data(), "mass_flow_rate", stk::topology::EDGE_RANK))
{
}

void
MdotEdgeAlg::execute()
{
  using EntityInfoType = kynema_ugf_ngp::EntityInfo<stk::mesh::NgpMesh>;
  const auto& meta = realm_.meta_data();

  auto ngpMesh = realm_.ngp_mesh();
  auto& fieldMgr = realm_.ngp_field_manager();
  auto mdot = fieldMgr.get_field<double>(massFlowRate_);

  // Gathers the fields and syncs them to device
  const RhieChowEdgeFluxOp rhieChow(realm_);

  mdot.clear_sync_state();

  const stk::mesh::Selector sel = meta.locally_owned_part() &
                                  stk::mesh::selectUnion(partVec_) &
                                  !(realm_.get_inactive_selector());

  kynema_ugf_ngp::run_edge_algorithm(
    "compute_mdot_edge_interior", ngpMesh, sel,
    KOKKOS_LAMBDA(const EntityInfoType& einfo) {
      const auto& nodes = einfo.entityNodes;
      const auto nodeL = ngpMesh.fast_mesh_index(nodes[0]);
      const auto nodeR = ngpMesh.fast_mesh_index(nodes[1]);

      mdot.get(einfo.meshIdx, 0) = rhieChow(einfo.meshIdx, nodeL, nodeR).mdot;
    });

  // Flag that the field has been modified on device for future sync
  mdot.modify_on_device();
}

} // namespace kynema_ugf
} // namespace sierra
