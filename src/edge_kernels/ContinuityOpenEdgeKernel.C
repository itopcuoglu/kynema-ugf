// Copyright 2017 National Technology & Engineering Solutions of Sandia, LLC
// (NTESS), National Renewable Energy Laboratory, University of Texas Austin,
// Northwest Research Associates. Under the terms of Contract DE-NA0003525
// with NTESS, the U.S. Government retains certain rights in this software.
//
// This software is released under the BSD 3-clause license. See LICENSE file
// for more details.
//

#include "edge_kernels/ContinuityOpenEdgeKernel.h"
#include "edge_kernels/RhieChowFlux.h"
#include "master_element/MasterElement.h"
#include "master_element/MasterElementRepo.h"
#include "SolutionOptions.h"
#include "TimeIntegrator.h"

#include "BuildTemplates.h"
#include "ScratchViews.h"
#include "utils/StkHelpers.h"

#include "stk_mesh/base/Field.hpp"

namespace sierra {
namespace kynema_ugf {

template <typename BcAlgTraits>
ContinuityOpenEdgeKernel<BcAlgTraits>::ContinuityOpenEdgeKernel(
  const stk::mesh::MetaData& meta,
  SolutionOptions* solnOpts,
  ElemDataRequests& faceData,
  ElemDataRequests& elemData)
  : NGPKernel<ContinuityOpenEdgeKernel<BcAlgTraits>>(),
    solnOpts_(solnOpts),
    coordinates_(get_field_ordinal(meta, solnOpts->get_coordinates_name())),
    velocityRTM_(get_field_ordinal(
      meta, solnOpts->does_mesh_move() ? "velocity_rtm" : "velocity")),
    pressure_(get_field_ordinal(meta, "pressure")),
    density_(get_field_ordinal(meta, "density")),
    exposedAreaVec_(
      get_field_ordinal(meta, "exposed_area_vector", meta.side_rank())),
    pressureBC_(get_field_ordinal(
      meta,
      solnOpts->activateOpenMdotCorrection_ ? "pressure" : "pressure_bc")),
    Gpdx_(get_field_ordinal(meta, "dpdx")),
    Udiag_(get_field_ordinal(meta, "momentum_diag")),
    dynPress_(get_field_ordinal(meta, "dynamic_pressure", meta.side_rank())),
    pstabFac_(solnOpts->activateOpenMdotCorrection_ ? 0.0 : 1.0),
    nocFac_(solnOpts_->get_noc_usage("pressure")),
    meFC_(
      sierra::kynema_ugf::MasterElementRepo::get_surface_master_element_on_dev(
        BcAlgTraits::FaceTraits::topo_)),
    meSCS_(
      sierra::kynema_ugf::MasterElementRepo::get_surface_master_element_on_dev(
        BcAlgTraits::ElemTraits::topo_)),
    solveInc_(solnOpts_->solveIncompressibleContinuity_ ? 1.0 : 0.0)
{
  faceData.add_cvfem_face_me(meFC_);
  elemData.add_cvfem_surface_me(meSCS_);

  faceData.add_face_field(
    exposedAreaVec_, BcAlgTraits::numFaceIp_, BcAlgTraits::nDim_);
  faceData.add_face_field(dynPress_, BcAlgTraits::numFaceIp_);

  faceData.add_gathered_nodal_field(velocityRTM_, BcAlgTraits::nDim_);
  faceData.add_gathered_nodal_field(density_, 1);
  faceData.add_gathered_nodal_field(pressureBC_, 1);
  faceData.add_gathered_nodal_field(Udiag_, 1);
  faceData.add_gathered_nodal_field(Gpdx_, BcAlgTraits::nDim_);

  elemData.add_coordinates_field(
    coordinates_, BcAlgTraits::nDim_, CURRENT_COORDINATES);
  elemData.add_gathered_nodal_field(pressure_, 1);

  fluxHistory_ = solnOpts_->rhieChowFluxHistory_;
  if (fluxHistory_) {
    qN_ = get_field_ordinal(
      meta, openRhieChowFluxDefectName, stk::mesh::StateN, meta.side_rank());
    faceData.add_face_field(qN_, BcAlgTraits::numFaceIp_);
    hasNm1_ = meta.get_field(meta.side_rank(), openRhieChowFluxDefectName)
                ->number_of_states() > 2;
    if (hasNm1_) {
      qNm1_ = get_field_ordinal(
        meta, openRhieChowFluxDefectName, stk::mesh::StateNM1,
        meta.side_rank());
      faceData.add_face_field(qNm1_, BcAlgTraits::numFaceIp_);
    }
  }
}

template <typename BcAlgTraits>
void
ContinuityOpenEdgeKernel<BcAlgTraits>::setup(
  const TimeIntegrator& timeIntegrator)
{
  const double dt = timeIntegrator.get_time_step();
  const double gamma1 = timeIntegrator.get_gamma1();
  tauScale_ = dt / gamma1;
  gamma2OverDt_ = timeIntegrator.get_gamma2() / dt;
  gamma3OverDt_ = timeIntegrator.get_gamma3() / dt;

  // FIXME: Remove dependence on SolutionOptions
  mdotCorr_ = solnOpts_->activateOpenMdotCorrection_
                ? solnOpts_->mdotAlgOpenCorrection_
                : 0.0;
}

template <typename BcAlgTraits>
KOKKOS_FUNCTION void
ContinuityOpenEdgeKernel<BcAlgTraits>::execute(
  SharedMemView<DoubleType**, DeviceShmem>& lhs,
  SharedMemView<DoubleType*, DeviceShmem>& rhs,
  ScratchViews<DoubleType, DeviceTeamHandleType, DeviceShmem>& faceScratchViews,
  ScratchViews<DoubleType, DeviceTeamHandleType, DeviceShmem>& elemScratchViews,
  int elemFaceOrdinal)
{
  const auto& v_velocity = faceScratchViews.get_scratch_view_2D(velocityRTM_);
  const auto& v_density = faceScratchViews.get_scratch_view_1D(density_);
  const auto& v_udiag = faceScratchViews.get_scratch_view_1D(Udiag_);
  const auto& v_pbc = faceScratchViews.get_scratch_view_1D(pressureBC_);
  const auto& v_area = faceScratchViews.get_scratch_view_2D(exposedAreaVec_);
  const auto& v_Gpdx = faceScratchViews.get_scratch_view_2D(Gpdx_);
  const auto& v_dyn_press = faceScratchViews.get_scratch_view_1D(dynPress_);

  const auto& v_pressure = elemScratchViews.get_scratch_view_1D(pressure_);
  const auto& v_coord = elemScratchViews.get_scratch_view_2D(coordinates_);

  for (int ip = 0; ip < BcAlgTraits::nodesPerFace_; ++ip) {
    // Mapping of the nodes to the connected element
    const int nodeR =
      meSCS_->side_node_ordinals(elemFaceOrdinal)[ip]; // nearest node
    const int nodeL =
      meSCS_->opposingNodes(elemFaceOrdinal, ip); // opposing node

    const DoubleType rhoFac = solveInc_ + v_density(ip) * (1.0 - solveInc_);
    DoubleType historyFlux = 0.0;
    if (fluxHistory_) {
      historyFlux =
        gamma2OverDt_ * faceScratchViews.get_scratch_view_1D(qN_)(ip);
      if (hasNm1_)
        historyFlux +=
          gamma3OverDt_ * faceScratchViews.get_scratch_view_1D(qNm1_)(ip);
    }

    const auto flux = rhie_chow_open_flux<BcAlgTraits::nDim_>(
      ip, nodeL, nodeR, v_coord, v_pressure, v_pbc, v_dyn_press, v_udiag,
      v_area, v_Gpdx, v_velocity, rhoFac, pstabFac_, nocFac_, mdotCorr_,
      historyFlux);
    const DoubleType tmdot = flux.mdot;

    const DoubleType lhsfac = 0.5 * flux.asq * flux.invAxdx * pstabFac_ *
                              flux.projTimeScale / tauScale_;

    rhs(nodeR) -= tmdot / tauScale_;
    lhs(nodeR, nodeR) += lhsfac;
    lhs(nodeR, nodeL) += lhsfac;
  }
}

INSTANTIATE_KERNEL_FACE_ELEMENT(ContinuityOpenEdgeKernel)

} // namespace kynema_ugf
} // namespace sierra
