export type DetectorMethod = 'blackhat' | 'steger';

export type SurfacePreset =
  | 'General'
  | 'Concrete'
  | 'Building Wall / Plaster'
  | 'Road / Asphalt'
  | 'Structural (Beam/Column/Bridge)';

export type SkeletonMethod = 'refined' | 'lantuejoul';

export type CalibrationMode =
  | 'uncalibrated'
  | 'paper_default'
  | 'manual_scale'
  | 'ruler_points'
  | 'perspective_quad';

export type SeverityBand = 'None' | 'Hairline' | 'Fine' | 'Moderate' | 'Severe';
export type RiskLevel = 'Low' | 'Watch' | 'High' | 'Critical';

export interface Point2D {
  x: number;
  y: number;
}

export interface CalibrationConfig {
  mode: CalibrationMode;
  manualMu: number;
  rulerP1: Point2D;
  rulerP2: Point2D;
  rulerDistanceMm: number;
  quadPoints: [Point2D, Point2D, Point2D, Point2D];
  quadWidthMm: number;
  quadHeightMm: number;
}

export interface CalibrationInfo {
  muMmPerPx: number | null;
  scale: number;
  isCalibrated: boolean;
  mode: CalibrationMode;
  lengthUnit: 'mm' | 'px';
  areaUnit: 'mm²' | 'px²';
  rulerP1?: Point2D;
  rulerP2?: Point2D;
  rulerDistanceMm?: number;
  rulerDistancePx?: number;
}

export interface PipelineConfig {
  detectorMethod: DetectorMethod;
  surfacePreset: SurfacePreset;
  skeletonMethod: SkeletonMethod;
  normalizeIllumination: boolean;
  applyClahe: boolean;
  claheClipLimit: number;
  useChromaticStainVeto: boolean;
  suppressSoftShadows: boolean;
  shadowSharpnessRatio: number;
  minCrackContrast: number;
  minCrackArea: number;
  filterRoundBlobs: boolean;
  maxLinkGap: number;
  showSkeleton: boolean;
  showWidthLines: boolean;
  showBboxes: boolean;
}

export interface WidthSample {
  crackId: number;
  skeletonX: number;
  skeletonY: number;
  edgeP1: Point2D;
  edgeP2: Point2D;
  widthPx: number;
  widthCalibrated: number;
}

export interface CrackRegionMetrics {
  crackId: number;
  crackType: 'linear' | 'network';
  pixelCountE: number;
  skeletonPixelsL: number;
  lengthPx: number;
  lengthCalibrated: number;
  euclideanLengthPx: number;
  euclideanLengthCalibrated: number;
  minWidthPx: number;
  maxWidthPx: number;
  avgWidthPx: number;
  minWidthCalibrated: number;
  maxWidthCalibrated: number;
  avgWidthCalibrated: number;
  meanSampledWidthPx: number;
  meanSampledWidthCalibrated: number;
  actualAreaPx2: number;
  actualAreaCalibrated: number;
  bboxX1: number;
  bboxX2: number;
  bboxY1: number;
  bboxY2: number;
  meshAreaPx2: number;
  meshAreaCalibrated: number;
  skeletonIterationsK: number;
  junctionCount: number;
  severityBand: SeverityBand;
  developmentRiskScore: number;
  developmentRiskLevel: RiskLevel;
  widthSamples: WidthSample[];
}

export interface CrackMeasurementSummary {
  crackCount: number;
  imageWidth: number;
  imageHeight: number;
  calibration: CalibrationInfo;
  totalPixelCountE: number;
  totalSkeletonPixelsL: number;
  totalLengthPx: number;
  totalLengthCalibrated: number;
  totalEuclideanLengthPx: number;
  totalEuclideanLengthCalibrated: number;
  minWidthPx: number;
  maxWidthPx: number;
  avgWidthPx: number;
  minWidthCalibrated: number;
  maxWidthCalibrated: number;
  avgWidthCalibrated: number;
  totalActualAreaPx2: number;
  totalActualAreaCalibrated: number;
  overallBbox: [number, number, number, number];
  overallMeshAreaPx2: number;
  overallMeshAreaCalibrated: number;
  crackRatePercent: number;
  skeletonIterationsK: number;
  overallSeverityBand: SeverityBand;
  developmentRiskScore: number;
  developmentRiskLevel: RiskLevel;
  regions: CrackRegionMetrics[];
  widthSamples: WidthSample[];
}

export interface PropagationTrajectory {
  crackId: number;
  tip: Point2D;
  tangent: Point2D;
  predictedPath: Point2D[];
  predictedLengthPx: number;
  predictedLengthCalibrated: number;
  meanPrecursorScore: number;
  tipTaperPx: number;
  confidence: number;
  coalescesWithCrackId: number | null;
}

export interface CoalescenceAlert {
  crackIdA: number;
  crackIdB: number;
  pointA: Point2D;
  pointB: Point2D;
  gapPx: number;
  gapCalibrated: number;
  meanPrecursorScore: number;
  riskScore: number;
}

export interface IncipientSummaryMetrics {
  protoCrackPixelCount: number;
  crazingZonePercent: number;
  spallingHaloRatio: number;
  spallingHaloPercent: number;
}

export interface MajorCrackBrief {
  hasConfirmedCrack: boolean;
  majorCrackId: number | null;
  majorCrackType: 'linear' | 'network' | null;
  majorSeverityBand: SeverityBand;
  majorRiskLevel: RiskLevel;
  majorRiskScore: number;
  majorLengthCalibrated: number;
  majorAvgWidthCalibrated: number;
  majorMaxWidthCalibrated: number;
  majorAreaCalibrated: number;
  majorMeshAreaCalibrated: number;
  majorJunctionCount: number;
  majorBbox: [number, number, number, number] | null;
  unit: 'mm' | 'px';
  areaUnit: 'mm²' | 'px²';
  statusHeadline: string;
  currentStatusSummary: string;
  potentialDevelopmentSummary: string;
  recommendedAction: string;
  developmentStatusLabel: string;
  developmentTone: 'stable' | 'watch' | 'high' | 'critical';
  majorTipTrajectories: number;
  majorCoalescenceAlerts: number;
  protoCrackPixels: number;
  crazingZonePercent: number;
  spallingHaloPercent: number;
  totalOtherCracksCount: number;
}

export interface VisualLayers {
  originalDataUrl: string;
  maskDataUrl: string;
  overlayDataUrl: string;
  devOverlayDataUrl: string;
  protoHeatmapDataUrl: string;
  crazingMapDataUrl: string;
  grayDataUrl: string;
  illuminationDataUrl: string;
  enhancedDataUrl: string;
  responseMapDataUrl: string;
  lantuejoulSkeletonDataUrl: string;
  activeSkeletonDataUrl: string;
}

export interface FullInspectionResult {
  imageName: string;
  processingMs: number;
  summary: CrackMeasurementSummary;
  incipient: IncipientSummaryMetrics;
  trajectories: PropagationTrajectory[];
  coalescenceAlerts: CoalescenceAlert[];
  majorBrief: MajorCrackBrief;
  visuals: VisualLayers;
  /** Raw working buffers for interactive canvas rendering & T1->T2 comparison */
  workingWidth: number;
  workingHeight: number;
  workingImageData: ImageData;
  maskBuffer: Uint8Array;
  skeletonBuffer: Uint8Array;
}

export interface TemporalGrowthResult {
  alignmentMode: 'homography_ransac' | 'identity_fallback';
  inlierMatches: number;
  newCrackPixels: number;
  stableCrackPixels: number;
  growthPercentArea: number;
  deltaLengthCalibrated: number;
  deltaAvgWidthCalibrated: number;
  deltaMaxWidthCalibrated: number;
  unit: 'mm' | 'px';
  baselineDataUrl: string;
  followupDataUrl: string;
  growthOverlayDataUrl: string;
  precursorPixels: number;
}
