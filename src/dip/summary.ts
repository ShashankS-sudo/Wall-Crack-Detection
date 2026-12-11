import type {
  CoalescenceAlert,
  CrackMeasurementSummary,
  CrackRegionMetrics,
  IncipientSummaryMetrics,
  MajorCrackBrief,
  PropagationTrajectory,
} from './types';

/** Select the single largest / major crack region by area, max width, arc length, and risk */
export function selectMajorCrack(
  summary: CrackMeasurementSummary
): CrackRegionMetrics | null {
  if (summary.regions.length === 0) return null;
  return summary.regions.reduce((best, curr) => {
    if (curr.pixelCountE !== best.pixelCountE) {
      return curr.pixelCountE > best.pixelCountE ? curr : best;
    }
    if (curr.maxWidthPx !== best.maxWidthPx) {
      return curr.maxWidthPx > best.maxWidthPx ? curr : best;
    }
    if (curr.euclideanLengthPx !== best.euclideanLengthPx) {
      return curr.euclideanLengthPx > best.euclideanLengthPx ? curr : best;
    }
    return curr.developmentRiskScore > best.developmentRiskScore ? curr : best;
  });
}

function compassDirection(tx: number, ty: number): string {
  const deg = (Math.atan2(ty, tx) * 180) / Math.PI;
  if (deg >= -22.5 && deg < 22.5) return 'eastward (right)';
  if (deg >= 22.5 && deg < 67.5) return 'southeast (down-right)';
  if (deg >= 67.5 && deg < 112.5) return 'southward (down)';
  if (deg >= 112.5 && deg < 157.5) return 'southwest (down-left)';
  if (deg >= -67.5 && deg < -22.5) return 'northeast (up-right)';
  if (deg >= -112.5 && deg < -67.5) return 'northward (up)';
  if (deg >= -157.5 && deg < -112.5) return 'northwest (up-left)';
  return 'westward (left)';
}

/**
 * Generate the brief summary after crack detection:
 * - Current crack status covers ONLY the single biggest / major crack.
 * - Potential crack development covers emerging precursors, crazing, spalling,
 *   tip propagation trajectories, and coalescence risk around the surface/major crack.
 */
export function buildMajorCrackSummary(
  summary: CrackMeasurementSummary,
  incipient: IncipientSummaryMetrics,
  trajectories: PropagationTrajectory[],
  coalescenceAlerts: CoalescenceAlert[]
): MajorCrackBrief {
  const unit = summary.calibration.lengthUnit;
  const areaUnit = summary.calibration.areaUnit;
  const major = selectMajorCrack(summary);

  const protoPx = incipient.protoCrackPixelCount;
  const crazingPct = incipient.crazingZonePercent;
  const spallingPct = incipient.spallingHaloPercent;

  if (!major) {
    const hasPrecursors = protoPx >= 24 || crazingPct >= 1.5;
    const statusHeadline = hasPrecursors
      ? 'No confirmed crack — incipient stress precursors flagged'
      : 'No structural wall cracks detected';

    const currentStatusSummary =
      'No confirmed wall crack exceeded the structural contrast and geometry thresholds on this surface. ' +
      'Soft cast shadows, uneven illumination gradients, and non-linear surface stains were filtered out.';

    const potentialDevelopmentSummary = hasPrecursors
      ? `Sub-threshold analysis flagged ${protoPx.toLocaleString()} incipient proto-crack pixels ` +
        `and ${crazingPct.toFixed(1)}% micro-fissure crazing coverage. Although no full fracture has opened yet, ` +
        'these directional stress hairlines mark likely zones for future crack initiation.'
      : 'No incipient proto-crack hairlines, map crazing zones, or active fracture precursors were detected across the inspected wall area.';

    const recommendedAction = hasPrecursors
      ? 'Archive this image as a T1 baseline and re-inspect the flagged precursor regions within 30–60 days.'
      : 'No remedial action needed; maintain routine visual building inspections.';

    return {
      hasConfirmedCrack: false,
      majorCrackId: null,
      majorCrackType: null,
      majorSeverityBand: 'None',
      majorRiskLevel: summary.developmentRiskLevel,
      majorRiskScore: summary.developmentRiskScore,
      majorLengthCalibrated: 0,
      majorAvgWidthCalibrated: 0,
      majorMaxWidthCalibrated: 0,
      majorAreaCalibrated: 0,
      majorMeshAreaCalibrated: 0,
      majorJunctionCount: 0,
      majorBbox: null,
      unit,
      areaUnit,
      statusHeadline,
      currentStatusSummary,
      potentialDevelopmentSummary,
      recommendedAction,
      developmentStatusLabel: hasPrecursors ? '▲ Early Precursor Watch' : '● Surface Stable',
      developmentTone: hasPrecursors ? 'watch' : 'stable',
      majorTipTrajectories: 0,
      majorCoalescenceAlerts: 0,
      protoCrackPixels: protoPx,
      crazingZonePercent: crazingPct,
      spallingHaloPercent: spallingPct,
      totalOtherCracksCount: 0,
    };
  }

  const majorTrajs = trajectories.filter((t) => t.crackId === major.crackId);
  const majorAlerts = coalescenceAlerts.filter(
    (a) => a.crackIdA === major.crackId || a.crackIdB === major.crackId
  );

  const topologyLabel =
    major.crackType === 'network'
      ? `branched network crack (${major.junctionCount} junction${major.junctionCount === 1 ? '' : 's'})`
      : 'continuous linear crack';

  const statusHeadline = `Major Crack #${major.crackId} — ${major.severityBand} ${
    major.crackType === 'network' ? 'Network Fracture' : 'Linear Fracture'
  }`;

  const currentStatusSummary =
    `Major Crack #${major.crackId} is the largest fracture on the wall: a ${major.severityBand.toLowerCase()}-severity ` +
    `${topologyLabel} measuring ${major.euclideanLengthCalibrated.toFixed(1)} ${unit} in arc length ` +
    `with a peak opening width of ${major.maxWidthCalibrated.toFixed(2)} ${unit} ` +
    `(average ${major.avgWidthCalibrated.toFixed(2)} ${unit}) and an actual crack footprint of ` +
    `${major.actualAreaCalibrated.toFixed(1)} ${areaUnit}. ` +
    `Its individual structural development risk is assessed as ${major.developmentRiskLevel} ` +
    `(${Math.round(major.developmentRiskScore)}/100).`;

  const devParts: string[] = [];

  if (majorAlerts.length > 0) {
    const topAlert = majorAlerts.reduce((a, b) => (b.riskScore > a.riskScore ? b : a));
    const partnerId =
      topAlert.crackIdA === major.crackId ? topAlert.crackIdB : topAlert.crackIdA;
    devParts.push(
      `Coalescence risk detected: Crack #${major.crackId} is converging toward Crack #${partnerId} ` +
        `across a ${topAlert.gapCalibrated.toFixed(1)} ${unit} bridge (${Math.round(
          topAlert.riskScore * 100
        )}% merge risk), which could link into a longer combined fracture.`
    );
  }

  if (majorTrajs.length > 0) {
    const topTraj = majorTrajs.reduce((a, b) => (b.confidence > a.confidence ? b : a));
    const dir = compassDirection(topTraj.tangent.x, topTraj.tangent.y);
    devParts.push(
      `Forward-cone tip analysis predicts active growth at ${majorTrajs.length} tip${
        majorTrajs.length === 1 ? '' : 's'
      } of Major Crack #${major.crackId}, led by a projected ${topTraj.predictedLengthCalibrated.toFixed(
        1
      )} ${unit} extension advancing ${dir} (${Math.round(topTraj.confidence * 100)}% confidence).`
    );
  }

  if (protoPx >= 16) {
    devParts.push(
      `${protoPx.toLocaleString()} sub-threshold proto-crack pixels were identified outside confirmed cracks, ` +
        'signaling incipient hairline fissures forming along local stress lines.'
    );
  }

  if (spallingPct >= 2.5) {
    devParts.push(
      `Edge micro-cracking and potential lip spalling cover ${spallingPct.toFixed(
        1
      )}% of the surrounding fracture collar.`
    );
  }

  if (crazingPct >= 1.5) {
    devParts.push(
      `Diffuse surface crazing spans ${crazingPct.toFixed(1)}% of the surrounding wall face.`
    );
  }

  const potentialDevelopmentSummary =
    devParts.length > 0
      ? devParts.join(' ')
      : `No active tip propagation cones, coalescence hazards, or significant incipient proto-cracks were flagged around Major Crack #${major.crackId}. The surrounding wall face currently appears structurally stable.`;

  let developmentTone: MajorCrackBrief['developmentTone'] = 'stable';
  let developmentStatusLabel = '● Low Propagation Activity';

  if (major.developmentRiskLevel === 'Critical' || majorAlerts.some((a) => a.riskScore >= 0.65)) {
    developmentTone = 'critical';
    developmentStatusLabel = '✖ High Coalescence / Growth Risk';
  } else if (major.developmentRiskLevel === 'High' || majorAlerts.length > 0) {
    developmentTone = 'high';
    developmentStatusLabel = '▲ Active Propagation Forecast';
  } else if (
    major.developmentRiskLevel === 'Watch' ||
    majorTrajs.length > 0 ||
    protoPx >= 30
  ) {
    developmentTone = 'watch';
    developmentStatusLabel = '▲ Incipient Development Watch';
  }

  let recommendedAction: string;
  if (major.severityBand === 'Severe' || developmentTone === 'critical') {
    recommendedAction =
      'Arrange a licensed structural engineering inspection promptly and install a calibrated tell-tale gauge across the widest point of Major Crack #' +
      major.crackId +
      '.';
  } else if (major.severityBand === 'Moderate' || developmentTone === 'high') {
    recommendedAction =
      'Capture a follow-up T2 photo within 30 days to track tip elongation and seal the crack opening to prevent moisture-driven widening.';
  } else if (major.severityBand === 'Fine' || developmentTone === 'watch') {
    recommendedAction =
      'Monitor opening width and tip positions quarterly using the Temporal Growth (T1 → T2) comparison view.';
  } else {
    recommendedAction =
      'Record this calibrated baseline measurement and verify stability during routine maintenance checks.';
  }

  return {
    hasConfirmedCrack: true,
    majorCrackId: major.crackId,
    majorCrackType: major.crackType,
    majorSeverityBand: major.severityBand,
    majorRiskLevel: major.developmentRiskLevel,
    majorRiskScore: major.developmentRiskScore,
    majorLengthCalibrated: major.euclideanLengthCalibrated,
    majorAvgWidthCalibrated: major.avgWidthCalibrated,
    majorMaxWidthCalibrated: major.maxWidthCalibrated,
    majorAreaCalibrated: major.actualAreaCalibrated,
    majorMeshAreaCalibrated: major.meshAreaCalibrated,
    majorJunctionCount: major.junctionCount,
    majorBbox: [major.bboxX1, major.bboxY1, major.bboxX2, major.bboxY2],
    unit,
    areaUnit,
    statusHeadline,
    currentStatusSummary,
    potentialDevelopmentSummary,
    recommendedAction,
    developmentStatusLabel,
    developmentTone,
    majorTipTrajectories: majorTrajs.length,
    majorCoalescenceAlerts: majorAlerts.length,
    protoCrackPixels: protoPx,
    crazingZonePercent: crazingPct,
    spallingHaloPercent: spallingPct,
    totalOtherCracksCount: Math.max(0, summary.crackCount - 1),
  };
}
