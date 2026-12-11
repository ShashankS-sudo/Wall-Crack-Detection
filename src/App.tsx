import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { ControlSidebar } from './components/ControlSidebar';
import { FormulasAndDataPanel } from './components/FormulasAndDataPanel';
import { InspectionViewport } from './components/InspectionViewport';
import { MajorCrackSummaryCard } from './components/MajorCrackSummaryCard';
import { PotentialRiskPanel } from './components/PotentialRiskPanel';
import { SampleFilmstrip } from './components/SampleFilmstrip';
import { TemporalGrowthPanel } from './components/TemporalGrowthPanel';
import { TopBar, type WorkspaceTab } from './components/TopBar';
import {
  createDefaultCalibrationConfig,
  getPresetConfig,
  resolveCalibrationInfo,
} from './dip/calibration';
import { generateCsvReport, runFullCrackInspection } from './dip/engine';
import {
  WALL_SAMPLES,
  generateSyntheticImageData,
  loadImageFileToImageData,
  loadSampleImageData,
  type SampleId,
} from './dip/samples';
import type {
  CalibrationConfig,
  FullInspectionResult,
  PipelineConfig,
  Point2D,
  SurfacePreset,
} from './dip/types';

export function App() {
  const [theme, setTheme] = useState<'dark' | 'light'>('dark');
  const [activeTab, setActiveTab] = useState<WorkspaceTab>('inspection');
  const [sourceMode, setSourceMode] = useState<'sample' | 'upload'>('sample');
  const [selectedSample, setSelectedSample] = useState<SampleId>('photo-concrete');
  const [uploadedFileName, setUploadedFileName] = useState<string | null>(null);
  const [sourceImageData, setSourceImageData] = useState<ImageData>(() =>
    generateSyntheticImageData('Concrete Linear Crack')
  );
  const [config, setConfig] = useState<PipelineConfig>(() => getPresetConfig('Concrete'));
  const [calConfig, setCalConfig] = useState<CalibrationConfig>(() =>
    createDefaultCalibrationConfig(640, 480)
  );
  const [selectedCrackId, setSelectedCrackId] = useState<number | null>(null);
  const [isPickingRuler, setIsPickingRuler] = useState(false);
  const [pendingRulerStart, setPendingRulerStart] = useState<Point2D | null>(null);
  const [isRunning, setIsRunning] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [runNonce, setRunNonce] = useState(0);
  const [scanPulseKey, setScanPulseKey] = useState(1);

  const fileInputRef = useRef<HTMLInputElement>(null);

  // Sync Tailwind v4 dark class on <html>
  useEffect(() => {
    const root = document.documentElement;
    if (theme === 'dark') {
      root.classList.add('dark');
    } else {
      root.classList.remove('dark');
    }
  }, [theme]);

  // Load initial photorealistic concrete wall sample immediately on mount
  useEffect(() => {
    let cancelled = false;
    loadSampleImageData('photo-concrete')
      .then((imgData) => {
        if (cancelled) return;
        setSourceImageData(imgData);
        setCalConfig(createDefaultCalibrationConfig(imgData.width, imgData.height));
      })
      .catch(() => {
        // Fallback already initialized with synthetic concrete sample
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const activeImageName = useMemo(() => {
    if (sourceMode === 'upload' && uploadedFileName) return uploadedFileName;
    const meta = WALL_SAMPLES.find((s) => s.id === selectedSample);
    return (meta?.title ?? selectedSample).toLowerCase().replace(/[^a-z0-9]+/g, '_');
  }, [sourceMode, uploadedFileName, selectedSample]);

  const calInfo = useMemo(() => resolveCalibrationInfo(calConfig), [calConfig]);

  const [result, setResult] = useState<FullInspectionResult>(() =>
    runFullCrackInspection(
      sourceImageData,
      'cast_concrete_shear_wall',
      config,
      calConfig
    )
  );

  // Re-run DIP inspection whenever image, pipeline parameters, or calibration change
  useEffect(() => {
    setIsRunning(true);
    setErrorMessage(null);
    const timer = window.setTimeout(() => {
      try {
        const next = runFullCrackInspection(
          sourceImageData,
          activeImageName,
          config,
          calConfig
        );
        setResult(next);
        setSelectedCrackId(null);
        setScanPulseKey((k) => k + 1);
      } catch (err) {
        setErrorMessage(
          err instanceof Error ? err.message : 'Crack detection pipeline encountered an error.'
        );
      } finally {
        setIsRunning(false);
      }
    }, 16);
    return () => window.clearTimeout(timer);
  }, [sourceImageData, activeImageName, config, calConfig, runNonce]);

  const handleSelectSample = useCallback(async (id: SampleId) => {
    const meta = WALL_SAMPLES.find((s) => s.id === id);
    setErrorMessage(null);
    setIsRunning(true);
    try {
      const imgData = await loadSampleImageData(id);
      setSourceMode('sample');
      setSelectedSample(id);
      setSourceImageData(imgData);
      setIsPickingRuler(false);
      setPendingRulerStart(null);
      if (meta) {
        setConfig((prev) => getPresetConfig(meta.preset, prev));
        if (id === 'Asphalt Road Crack + Reference Ruler') {
          setCalConfig((prev) => ({
            ...prev,
            mode: 'ruler_points',
            rulerP1: { x: 40, y: 432 },
            rulerP2: { x: 240, y: 432 },
            rulerDistanceMm: 100,
          }));
        } else {
          setCalConfig((prev) => ({
            ...createDefaultCalibrationConfig(imgData.width, imgData.height),
            mode: prev.mode === 'ruler_points' ? 'paper_default' : prev.mode,
            manualMu: prev.manualMu,
          }));
        }
      }
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : 'Could not load selected wall sample.');
      setIsRunning(false);
    }
  }, []);

  const handleSelectPreset = useCallback((preset: SurfacePreset) => {
    setConfig((prev) => getPresetConfig(preset, prev));
  }, []);

  const loadUploadedFile = useCallback(async (file: File) => {
    setErrorMessage(null);
    setIsRunning(true);
    try {
      const imgData = await loadImageFileToImageData(file);
      setSourceMode('upload');
      setUploadedFileName(file.name);
      setSourceImageData(imgData);
      setCalConfig((prev) => ({
        ...createDefaultCalibrationConfig(imgData.width, imgData.height),
        mode: prev.mode,
        manualMu: prev.manualMu,
      }));
      setIsPickingRuler(false);
      setPendingRulerStart(null);
      setActiveTab('inspection');
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : 'Could not decode uploaded image.');
      setIsRunning(false);
    }
  }, []);

  const handleFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    await loadUploadedFile(file);
    e.target.value = '';
  };

  const handleCanvasPointPick = (pt: Point2D) => {
    if (!pendingRulerStart) {
      setPendingRulerStart(pt);
      return;
    }
    setCalConfig((prev) => ({
      ...prev,
      mode: 'ruler_points',
      rulerP1: pendingRulerStart,
      rulerP2: pt,
    }));
    setPendingRulerStart(null);
    setIsPickingRuler(false);
  };

  const handleDownloadPng = (dataUrl: string, suffix: string) => {
    const a = document.createElement('a');
    a.href = dataUrl;
    a.download = `${result.imageName}_${suffix}.png`;
    a.click();
  };

  const handleExportCsv = () => {
    const csv = generateCsvReport(result);
    const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${result.imageName}_crack_report.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const majorRegion = useMemo(() => {
    if (result.majorBrief.majorCrackId === null) return null;
    return (
      result.summary.regions.find((r) => r.crackId === result.majorBrief.majorCrackId) ?? null
    );
  }, [result]);

  const s = result.summary;
  const unit = s.calibration.lengthUnit;
  const areaUnit = s.calibration.areaUnit;

  return (
    <div className="min-h-screen flex flex-col bg-slate-50 text-slate-900 dark:bg-[#090C12] dark:text-slate-100">
      <input
        ref={fileInputRef}
        type="file"
        accept="image/png,image/jpeg,image/webp,image/bmp,image/tiff"
        onChange={handleFileChange}
        className="hidden"
      />

      <TopBar
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        onUploadClick={() => fileInputRef.current?.click()}
      />

      <div className="flex-1 flex flex-col lg:flex-row min-h-0">
        <ControlSidebar
          sourceMode={sourceMode}
          selectedSample={selectedSample}
          uploadedFileName={uploadedFileName}
          onSelectSample={handleSelectSample}
          onTriggerUpload={() => fileInputRef.current?.click()}
          config={config}
          onChangeConfig={setConfig}
          onSelectPreset={handleSelectPreset}
          calConfig={calConfig}
          calInfo={calInfo}
          onChangeCalConfig={setCalConfig}
          isPickingRuler={isPickingRuler}
          onTogglePickRuler={() => {
            setIsPickingRuler((v) => !v);
            setPendingRulerStart(null);
            setActiveTab('inspection');
          }}
          onRunDetection={() => setRunNonce((n) => n + 1)}
          isRunning={isRunning}
          imageWidth={sourceImageData.width}
          imageHeight={sourceImageData.height}
        />

        <main className="flex-1 min-w-0 p-5 lg:p-6 space-y-6 overflow-y-auto">
          {errorMessage && (
            <div
              role="alert"
              className="px-4 py-3 bg-rose-50 dark:bg-rose-950/60 border border-rose-200 dark:border-rose-800 rounded-md text-sm text-rose-800 dark:text-rose-200"
            >
              {errorMessage}
            </div>
          )}

          {/* Always-visible Major Crack Brief & Potential Development Summary right after detection */}
          <MajorCrackSummaryCard
            brief={result.majorBrief}
            majorRegion={majorRegion}
            onInspectPotentialRisk={() => setActiveTab('potential')}
            onFocusMajorCrack={
              result.majorBrief.majorCrackId
                ? () => {
                    setSelectedCrackId(result.majorBrief.majorCrackId);
                    setActiveTab('inspection');
                  }
                : undefined
            }
          />

          {/* Visual Wall Sample Gallery Filmstrip */}
          <SampleFilmstrip
            sourceMode={sourceMode}
            selectedSampleId={selectedSample}
            onSelectSample={handleSelectSample}
          />

          {/* Active Workspace Tab */}
          {activeTab === 'inspection' && (
            <div className="space-y-6">
              <InspectionViewport
                result={result}
                config={config}
                selectedCrackId={selectedCrackId}
                onSelectCrackId={setSelectedCrackId}
                isPickingRuler={isPickingRuler}
                pendingRulerStart={pendingRulerStart}
                onCanvasPointPick={handleCanvasPointPick}
                onDownloadPng={handleDownloadPng}
                onDropImageFile={loadUploadedFile}
                scanPulseKey={scanPulseKey}
                theme={theme}
                onToggleTheme={() => setTheme((t) => (t === 'dark' ? 'light' : 'dark'))}
              />

              {/* Overall Surface Measurements Strip */}
              <section aria-label="Overall surface measurements">
                <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
                  <div className="bg-white dark:bg-[#111622] border border-slate-200 dark:border-slate-800 rounded-lg p-4">
                    <div className="text-xs text-slate-500 dark:text-slate-400">
                      Total Detected Cracks
                    </div>
                    <div className="mt-1 flex items-baseline gap-2">
                      <span className="text-2xl font-mono font-semibold tabular-nums text-slate-900 dark:text-white">
                        {s.crackCount}
                      </span>
                      <span className="text-xs text-slate-500 dark:text-slate-400">
                        Band: {s.overallSeverityBand}
                      </span>
                    </div>
                  </div>
                  <div className="bg-white dark:bg-[#111622] border border-slate-200 dark:border-slate-800 rounded-lg p-4">
                    <div className="text-xs text-slate-500 dark:text-slate-400">
                      Total Crack Arc Length
                    </div>
                    <div className="mt-1 flex items-baseline">
                      <span className="text-2xl font-mono font-semibold tabular-nums text-slate-900 dark:text-white">
                        {s.totalEuclideanLengthCalibrated.toFixed(1)}
                      </span>
                      <span className="ml-1.5 text-xs font-mono text-slate-500 dark:text-slate-400">
                        {unit}
                      </span>
                    </div>
                  </div>
                  <div className="bg-white dark:bg-[#111622] border border-slate-200 dark:border-slate-800 rounded-lg p-4">
                    <div className="text-xs text-slate-500 dark:text-slate-400">
                      Global Max Width (d_max)
                    </div>
                    <div className="mt-1 flex items-baseline">
                      <span className="text-2xl font-mono font-semibold tabular-nums text-slate-900 dark:text-white">
                        {s.maxWidthCalibrated.toFixed(2)}
                      </span>
                      <span className="ml-1.5 text-xs font-mono text-slate-500 dark:text-slate-400">
                        {unit}
                      </span>
                    </div>
                  </div>
                  <div className="bg-white dark:bg-[#111622] border border-slate-200 dark:border-slate-800 rounded-lg p-4">
                    <div className="text-xs text-slate-500 dark:text-slate-400">
                      Circumscribed Mesh Area (S)
                    </div>
                    <div className="mt-1 flex items-baseline">
                      <span className="text-2xl font-mono font-semibold tabular-nums text-slate-900 dark:text-white">
                        {s.overallMeshAreaCalibrated.toFixed(0)}
                      </span>
                      <span className="ml-1.5 text-xs font-mono text-slate-500 dark:text-slate-400">
                        {areaUnit}
                      </span>
                    </div>
                  </div>
                </div>
              </section>
            </div>
          )}

          {activeTab === 'potential' && <PotentialRiskPanel result={result} />}

          {activeTab === 'temporal' && (
            <TemporalGrowthPanel
              baselineResult={result}
              config={config}
              calConfig={calConfig}
            />
          )}

          {activeTab === 'formulas' && (
            <FormulasAndDataPanel
              result={result}
              onSelectCrackRow={(id) => {
                setSelectedCrackId(id);
                setActiveTab('inspection');
              }}
              onExportCsv={handleExportCsv}
              onDownloadPng={handleDownloadPng}
            />
          )}
        </main>
      </div>
    </div>
  );
}

export default App;
