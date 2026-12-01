// Copyright 2017 National Technology & Engineering Solutions of Sandia, LLC
// (NTESS), National Renewable Energy Laboratory, University of Texas Austin,
// Northwest Research Associates. Under the terms of Contract DE-NA0003525
// with NTESS, the U.S. Government retains certain rights in this software.
//
// This software is released under the BSD 3-clause license. See LICENSE file
// for more details.
//

#include "edge_kernels/ContinuityEdgeSolverAlg.h"
#include "edge_kernels/RhieChowFlux.h"
#include "utils/StkHelpers.h"
#include "stk_mesh/base/NgpField.hpp"
#include "stk_mesh/base/Types.hpp"
#include "SolutionOptions.h"

namespace sierra {
namespace kynema_ugf {

ContinuityEdgeSolverAlg::ContinuityEdgeSolverAlg(
  Realm& realm, stk::mesh::Part* part, EquationSystem* eqSystem)
  : AssembleEdgeSolverAlgorithm(realm, part, eqSystem)
{
}

void
ContinuityEdgeSolverAlg::execute()
{
  // Classic KynemaUGF projection timescale
  const DblType dt = realm_.get_time_step();
  const DblType gamma1 = realm_.get_gamma1();
  const DblType tauScale = dt / gamma1;

  const DblType solveIncompressibleEqn = realm_.get_incompressible_solve();
  const DblType om_solveIncompressibleEqn = 1.0 - solveIncompressibleEqn;

  // Gathers the fields and syncs them to device
  const RhieChowEdgeFluxOp rhieChow(realm_);

  run_algorithm(
    realm_.bulk_data(),
    KOKKOS_LAMBDA(
      ShmemDataType & smdata, const stk::mesh::FastMeshIndex& edge,
      const stk::mesh::FastMeshIndex& nodeL,
      const stk::mesh::FastMeshIndex& nodeR) {
      const auto flux = rhieChow(edge, nodeL, nodeR);

      const DblType denScale =
        (1.0 / flux.rhoIp) * solveIncompressibleEqn + om_solveIncompressibleEqn;

      DblType tmdot = flux.mdot;
      tmdot /= tauScale;
      tmdot *= denScale;
      const DblType lhsfac =
        -flux.asq * flux.invAxdx * flux.projTimeScale * denScale / tauScale;

      // Left node entries
      smdata.lhs(0, 0) = -lhsfac;
      smdata.lhs(0, 1) = +lhsfac;
      smdata.rhs(0) = -tmdot;

      // Right node entries
      smdata.lhs(1, 0) = +lhsfac;
      smdata.lhs(1, 1) = -lhsfac;
      smdata.rhs(1) = tmdot;
    });
}

} // namespace kynema_ugf
} // namespace sierra
