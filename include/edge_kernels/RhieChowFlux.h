// Copyright 2017 National Technology & Engineering Solutions of Sandia, LLC
// (NTESS), National Renewable Energy Laboratory, University of Texas Austin,
// Northwest Research Associates. Under the terms of Contract DE-NA0003525
// with NTESS, the U.S. Government retains certain rights in this software.
//
// This software is released under the BSD 3-clause license. See LICENSE file
// for more details.
//

#ifndef RHIECHOWFLUX_H
#define RHIECHOWFLUX_H

#include "KokkosInterface.h"

#include "stk_math/StkMath.hpp"
#include "stk_mesh/base/NgpField.hpp"
#include "stk_mesh/base/Types.hpp"

namespace sierra {
namespace kynema_ugf {

class Realm;

//! Edge field holding the flux defect q = mdot - rho u . A (GCL term excluded)
constexpr const char* rhieChowFluxDefectName = "rhie_chow_flux_defect";
//! Open-boundary counterpart, one value per face integration point
constexpr const char* openRhieChowFluxDefectName = "open_rhie_chow_flux_defect";

/** Rhie-Chow stabilized mass flux through one interior edge
 *
 *  The continuity matrix needs the pieces of the compact pressure term, so
 *  they are returned along with the flux.
 */
struct RhieChowEdgeFlux
{
  double mdot;
  double rhoIp;
  double asq;
  double invAxdx;
  double projTimeScale;
};

/** Interior edge mass flux shared by MdotEdgeAlg and ContinuityEdgeSolverAlg
 *
 *  Construct on host at the start of an execute() call: the constructor
 *  gathers the fields and options and syncs the fields to device. The object
 *  is then captured by value in the edge loop.
 */
class RhieChowEdgeFluxOp
{
public:
  using DblType = double;

  explicit RhieChowEdgeFluxOp(Realm& realm);

  KOKKOS_INLINE_FUNCTION RhieChowEdgeFlux operator()(
    const stk::mesh::FastMeshIndex& edge,
    const stk::mesh::FastMeshIndex& nodeL,
    const stk::mesh::FastMeshIndex& nodeR) const
  {
    constexpr int NDimMax = 3;
    DblType av[NDimMax];

    for (int d = 0; d < ndim_; ++d)
      av[d] = edgeAreaVec_.get(edge, d);

    const DblType pressureL = pressure_.get(nodeL, 0);
    const DblType pressureR = pressure_.get(nodeR, 0);

    const DblType densityL = density_.get(nodeL, 0);
    const DblType densityR = density_.get(nodeR, 0);

    const DblType udiagL = udiag_.get(nodeL, 0);
    const DblType udiagR = udiag_.get(nodeR, 0);

    // With consistent coefficients, tau_f = 1/(s_f + g) where s = d - g is
    // the spatial momentum stiffness at a node and s_f is floored at zero
    const DblType projTimeScale =
      consistentCoeffs_
        ? 1.0 / stk::math::max(0.5 * (udiagL + udiagR), gamma1OverDt_)
        : 0.5 * (1.0 / udiagL + 1.0 / udiagR);
    const DblType rhoIp = 0.5 * (densityL + densityR);

    DblType axdx = 0.0;
    DblType asq = 0.0;
    for (int d = 0; d < ndim_; ++d) {
      const DblType dxj =
        coordinates_.get(nodeR, d) - coordinates_.get(nodeL, d);
      asq += av[d] * av[d];
      axdx += av[d] * dxj;
    }
    const DblType inv_axdx = 1.0 / axdx;

    DblType tmdot = -projTimeScale * (pressureR - pressureL) * asq * inv_axdx;

    if (addBalancedForcing_) {
      const DblType masked_weights =
        0.5 * (sourceMask_.get(nodeL, 0) + sourceMask_.get(nodeR, 0));
      for (int d = 0; d < ndim_; ++d) {
        tmdot += projTimeScale * av[d] * gravity_[d] * rhoIp * masked_weights;
      }
    }

    if (needsGcl_) {
      tmdot -= rhoIp * edgeFaceVelMag_.get(edge, 0);
    }

    for (int d = 0; d < ndim_; ++d) {
      const DblType dxj =
        coordinates_.get(nodeR, d) - coordinates_.get(nodeL, d);
      // non-orthogonal correction
      const DblType kxj = av[d] - asq * inv_axdx * dxj;
      const DblType rhoUjIp = 0.5 * (densityR * velocity_.get(nodeR, d) +
                                     densityL * velocity_.get(nodeL, d));
      const DblType ujIp =
        0.5 * (velocity_.get(nodeR, d) + velocity_.get(nodeL, d));
      DblType GjIp =
        consistentCoeffs_
          ? projTimeScale * 0.5 * (Gpdx_.get(nodeR, d) + Gpdx_.get(nodeL, d))
          : 0.5 * (Gpdx_.get(nodeR, d) / udiagR + Gpdx_.get(nodeL, d) / udiagL);
      if (addBalancedForcing_ && consistentCoeffs_) {
        GjIp -= projTimeScale * 0.5 *
                (sourceMask_.get(nodeR, 0) * source_.get(nodeR, d) +
                 sourceMask_.get(nodeL, 0) * source_.get(nodeL, d));
      } else if (addBalancedForcing_) {
        GjIp -=
          0.5 *
          ((sourceMask_.get(nodeR, 0) * source_.get(nodeR, d)) / (udiagR) +
           (sourceMask_.get(nodeL, 0) * source_.get(nodeL, d)) / (udiagL));
      }

      tmdot +=
        (interpTogether_ * rhoUjIp + omInterpTogether_ * rhoIp * ujIp + GjIp) *
          av[d] -
        kxj * GjIp * nocFac_;
    }

    // BDF flux history, c_n q^n + c_nm1 q^nm1 with c = -gamma tau_f / dt
    if (fluxHistory_) {
      DblType history = gamma2OverDt_ * qN_.get(edge, 0);
      if (hasNm1_)
        history += gamma3OverDt_ * qNm1_.get(edge, 0);
      tmdot -= projTimeScale * history;
    }

    return {tmdot, rhoIp, asq, inv_axdx, projTimeScale};
  }

  //! Interpolated rho u . A minus the GCL term: the part of the flux that is
  //! not stabilization, so mdot minus this is the flux defect q
  KOKKOS_INLINE_FUNCTION DblType advective_flux(
    const stk::mesh::FastMeshIndex& edge,
    const stk::mesh::FastMeshIndex& nodeL,
    const stk::mesh::FastMeshIndex& nodeR) const
  {
    const DblType densityL = density_.get(nodeL, 0);
    const DblType densityR = density_.get(nodeR, 0);
    const DblType rhoIp = 0.5 * (densityL + densityR);

    DblType flux = 0.0;
    for (int d = 0; d < ndim_; ++d) {
      const DblType rhoUjIp = 0.5 * (densityR * velocity_.get(nodeR, d) +
                                     densityL * velocity_.get(nodeL, d));
      const DblType ujIp =
        0.5 * (velocity_.get(nodeR, d) + velocity_.get(nodeL, d));
      flux += (interpTogether_ * rhoUjIp + omInterpTogether_ * rhoIp * ujIp) *
              edgeAreaVec_.get(edge, d);
    }
    if (needsGcl_) {
      flux -= rhoIp * edgeFaceVelMag_.get(edge, 0);
    }
    return flux;
  }

private:
  stk::mesh::NgpField<double> coordinates_;
  stk::mesh::NgpField<double> velocity_;
  stk::mesh::NgpField<double> pressure_;
  stk::mesh::NgpField<double> density_;
  stk::mesh::NgpField<double> Gpdx_;
  stk::mesh::NgpField<double> udiag_;
  stk::mesh::NgpField<double> edgeAreaVec_;
  stk::mesh::NgpField<double> edgeFaceVelMag_;
  stk::mesh::NgpField<double> source_;
  stk::mesh::NgpField<double> sourceMask_;
  stk::mesh::NgpField<double> qN_;
  stk::mesh::NgpField<double> qNm1_;

  DblType gravity_[3]{0.0, 0.0, 0.0};
  DblType nocFac_{0.0};
  DblType interpTogether_{1.0};
  DblType omInterpTogether_{0.0};
  DblType gamma1OverDt_{0.0};
  DblType gamma2OverDt_{0.0};
  DblType gamma3OverDt_{0.0};
  int ndim_{3};
  bool addBalancedForcing_{false};
  bool needsGcl_{false};
  bool consistentCoeffs_{false};
  bool fluxHistory_{false};
  bool hasNm1_{false};
};

/** Store the flux defects q = mdot - rho u . A for the BDF flux history
 *
 *  Call after the velocity projection, so that q pairs the final mdot with
 *  the projected velocity. Writes StateNP1 of the edge and open-boundary
 *  defect fields, which the state rotation turns into q^n for the next step.
 */
void record_rhie_chow_flux_defects(Realm& realm);

/** Rhie-Chow stabilized mass flux at one open-boundary face integration point
 *
 *  Shared by MdotOpenEdgeAlg and ContinuityOpenEdgeKernel. The two differ
 *  only in the density factor on the advective flux (rhoFac) and in the
 *  global open-boundary correction subtracted from the flux (mdotCorr).
 *  pstabFac switches the pressure stabilization on (1) or off (0).
 *  historyFlux is (gamma2 q^n + gamma3 q^nm1)/dt for the BDF flux history,
 *  or zero without it; it is scaled by the time scale like the other
 *  stabilization terms.
 */
template <typename ScalarT>
struct RhieChowOpenFlux
{
  ScalarT mdot;
  ScalarT asq;
  ScalarT invAxdx;
  ScalarT projTimeScale;
};

template <
  int nDim,
  typename ScalarT,
  typename ElemVectorView,
  typename ElemScalarView,
  typename FaceScalarView,
  typename FaceVectorView>
KOKKOS_FORCEINLINE_FUNCTION RhieChowOpenFlux<ScalarT>
rhie_chow_open_flux(
  const int ip,
  const int nodeL,
  const int nodeR,
  const ElemVectorView& v_coord,
  const ElemScalarView& v_pressure,
  const FaceScalarView& v_pbc,
  const FaceScalarView& v_dyn_press,
  const FaceScalarView& v_udiag,
  const FaceVectorView& v_area,
  const FaceVectorView& v_Gpdx,
  const FaceVectorView& v_vel,
  const ScalarT& rhoFac,
  const ScalarT& pstabFac,
  const ScalarT& nocFac,
  const ScalarT& mdotCorr,
  const ScalarT& historyFlux)
{
  const ScalarT projTimeScale = pstabFac / v_udiag(ip);

  ScalarT asq = 0.0;
  ScalarT axdx = 0.0;
  for (int d = 0; d < nDim; ++d) {
    const ScalarT coordIp = 0.5 * (v_coord(nodeR, d) + v_coord(nodeL, d));
    const ScalarT dxj = v_coord(nodeR, d) - coordIp;
    asq += v_area(ip, d) * v_area(ip, d);
    axdx += v_area(ip, d) * dxj;
  }
  const ScalarT inv_axdx = 1.0 / axdx;

  const ScalarT pbc = v_pbc(ip) - v_dyn_press(ip);
  const ScalarT pressureIp = 0.5 * (v_pressure(nodeL) + v_pressure(nodeR));
  ScalarT tmdot =
    -projTimeScale * (pbc - pressureIp) * asq * inv_axdx - mdotCorr;

  for (int d = 0; d < nDim; ++d) {
    const ScalarT coordIp = 0.5 * (v_coord(nodeR, d) + v_coord(nodeL, d));
    const ScalarT axj = v_area(ip, d);
    const ScalarT dxj = v_coord(nodeR, d) - coordIp;
    const ScalarT kxj = axj - asq * inv_axdx * dxj;
    const ScalarT Gjp = v_Gpdx(ip, d);

    tmdot += (rhoFac * v_vel(ip, d) + projTimeScale * Gjp) * axj -
             projTimeScale * kxj * Gjp * nocFac;
  }
  tmdot -= projTimeScale * historyFlux;

  return {tmdot, asq, inv_axdx, projTimeScale};
}

} // namespace kynema_ugf
} // namespace sierra

#endif /* RHIECHOWFLUX_H */
