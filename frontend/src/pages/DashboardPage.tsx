import { useQuery } from '@tanstack/react-query';
import { getObservabilityData, getDatasets, type DatasetSummary, type QueryTrace } from '../services/api';
import { Link } from 'react-router-dom';
import { 
  Activity, Database, MessageSquare, FileText, CheckCircle2, AlertCircle, 
  Plus, Eye, ArrowRight, Layers, Sparkles
} from 'lucide-react';

export default function DashboardPage() {
  const {
    data: telemetry,
    isLoading: telemetryLoading,
    isError: telemetryError,
  } = useQuery({
    queryKey: ['observability'],
    queryFn: getObservabilityData,
  });

  const {
    data: datasets,
    isLoading: datasetsLoading,
    isError: datasetsError,
  } = useQuery({
    queryKey: ['datasets'],
    queryFn: getDatasets,
  });

  const kpis = telemetry?.kpis;
  const traces = telemetry?.traces ?? [];

  return (
    <div className="p-8 max-w-7xl mx-auto space-y-8">
      
      {/* Hero Welcome Banner */}
      <div className="glass-panel p-8 bg-gradient-to-r from-slate-900 via-slate-800 to-emerald-950 text-white relative overflow-hidden rounded-2xl shadow-xl">
        <div className="relative z-10 space-y-3 max-w-2xl">
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-emerald-500/20 border border-emerald-500/30 text-emerald-300 text-xs font-semibold">
            <Sparkles className="w-3.5 h-3.5" /> Self-Reflection Augmented Generation
          </div>
          <h1 className="text-3xl font-extrabold tracking-tight">
            Self-RAG Enterprise Control Center
          </h1>
          <p className="text-slate-300 text-sm leading-relaxed">
            Manage your knowledge datasets, test grounded document reasoning, and inspect RAG evaluation telemetry in real time.
          </p>

          <div className="pt-3 flex flex-wrap gap-3">
            <Link
              to="/chat"
              className="bg-emerald-500 hover:bg-emerald-400 text-slate-950 text-sm font-bold py-2.5 px-5 rounded-xl flex items-center gap-2 transition-all shadow-md"
            >
              <MessageSquare className="w-4 h-4" />
              Start New Chat
            </Link>
            <Link
              to="/datasets"
              className="bg-white/10 hover:bg-white/20 text-white text-sm font-semibold py-2.5 px-5 rounded-xl border border-white/20 flex items-center gap-2 transition-all"
            >
              <Plus className="w-4 h-4" />
              Upload Dataset
            </Link>
            <Link
              to="/observability"
              className="bg-white/10 hover:bg-white/20 text-white text-sm font-semibold py-2.5 px-5 rounded-xl border border-white/20 flex items-center gap-2 transition-all"
            >
              <Eye className="w-4 h-4" />
              View Telemetry & Stats
            </Link>
          </div>
        </div>

        {/* Ambient Gradient Glow */}
        <div className="absolute right-0 top-0 bottom-0 w-96 bg-gradient-to-l from-emerald-500/20 to-transparent pointer-events-none" />
      </div>

      {/* KPI Overview Cards */}
      <div className="grid grid-cols-1 md:grid-cols-4 gap-5">
        <div className="glass-panel p-5 flex flex-col gap-2">
          <div className="flex justify-between items-center text-slate-500">
            <span className="text-xs font-semibold uppercase">Total Datasets</span>
            <Database className="w-4 h-4 text-emerald-500" />
          </div>
          <span className="text-3xl font-extrabold text-slate-800">
            {telemetryLoading ? '...' : telemetryError ? '—' : (kpis?.totalDatasets ?? 0)}
          </span>
          <span className="text-xs text-slate-400">Knowledge repositories</span>
        </div>

        <div className="glass-panel p-5 flex flex-col gap-2">
          <div className="flex justify-between items-center text-slate-500">
            <span className="text-xs font-semibold uppercase">Total Documents</span>
            <FileText className="w-4 h-4 text-blue-500" />
          </div>
          <span className="text-3xl font-extrabold text-slate-800">
            {telemetryLoading ? '...' : telemetryError ? '—' : (kpis?.totalDocuments ?? 0)}
          </span>
          <span className="text-xs text-slate-400">Indexed PDFs, DOCX, XLSX, Images</span>
        </div>

        <div className="glass-panel p-5 flex flex-col gap-2">
          <div className="flex justify-between items-center text-slate-500">
            <span className="text-xs font-semibold uppercase">Vector Chunks</span>
            <Layers className="w-4 h-4 text-purple-500" />
          </div>
          <span className="text-3xl font-extrabold text-slate-800">
            {telemetryLoading ? '...' : telemetryError ? '—' : (kpis?.totalChunks ?? 0)}
          </span>
          <span className="text-xs text-slate-400">Embedded in Qdrant store</span>
        </div>

        <div className="glass-panel p-5 flex flex-col gap-2">
          <div className="flex justify-between items-center text-slate-500">
            <span className="text-xs font-semibold uppercase">Grounded Rate</span>
            <CheckCircle2 className="w-4 h-4 text-emerald-500" />
          </div>
          <span className="text-3xl font-extrabold text-slate-800">
            {telemetryLoading ? '...' : telemetryError ? '—' : `${kpis?.groundedRate ?? 0}%`}
          </span>
          <span className="text-xs text-slate-400">
            {telemetryError ? 'Telemetry unavailable' : `${kpis?.totalQueries ?? 0} total queries answered`}
          </span>
        </div>
      </div>

      {/* Two Column Layout: Datasets Overview & Recent Activity */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        
        {/* Active Datasets Grid (2 cols) */}
        <div className="lg:col-span-2 space-y-4">
          <div className="flex justify-between items-center">
            <h2 className="text-xl font-bold text-slate-800 flex items-center gap-2">
              <Database className="w-5 h-5 text-emerald-500" />
              Active Knowledge Datasets
            </h2>
            <Link to="/datasets" className="text-xs font-semibold text-emerald-600 hover:text-emerald-700 flex items-center gap-1">
              Manage Datasets <ArrowRight className="w-3.5 h-3.5" />
            </Link>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            {datasetsLoading ? (
              <div className="col-span-2 glass-panel p-8 text-center text-slate-400">Loading datasets...</div>
            ) : datasetsError ? (
              <div className="col-span-2 glass-panel p-8 text-center text-amber-700 flex items-center justify-center gap-2 text-sm">
                <AlertCircle className="w-4 h-4" />
                Failed to load datasets. Please try again.
              </div>
            ) : datasets?.length === 0 ? (
              <div className="col-span-2 glass-panel p-8 text-center text-slate-400 border border-dashed rounded-xl space-y-3">
                <p>No datasets created yet.</p>
                <Link to="/datasets" className="inline-block bg-slate-900 text-white text-xs font-semibold px-4 py-2 rounded-lg">
                  Create Dataset
                </Link>
              </div>
            ) : (
              datasets?.map((ds: DatasetSummary) => (
                <div key={ds.id} className="glass-panel p-5 space-y-3 hover:shadow-md transition-all flex flex-col justify-between">
                  <div>
                    <h3 className="font-bold text-slate-800 text-base">{ds.name}</h3>
                    <div className="flex items-center gap-3 text-xs text-slate-500 mt-2">
                      <span className="flex items-center gap-1">
                        <FileText className="w-3.5 h-3.5 text-slate-400" />
                        {ds.document_count || 0} files
                      </span>
                      <span className="flex items-center gap-1">
                        <Layers className="w-3.5 h-3.5 text-slate-400" />
                        {ds.chunk_count || 0} chunks
                      </span>
                    </div>
                  </div>

                  <div className="pt-2 border-t border-slate-100 flex justify-between items-center">
                    <span className="text-[11px] text-slate-400">ID: #{ds.id}</span>
                    <Link
                      to="/chat"
                      className="text-xs font-semibold text-emerald-600 hover:text-emerald-700 flex items-center gap-1"
                    >
                      Chat <ArrowRight className="w-3 h-3" />
                    </Link>
                  </div>
                </div>
              ))
            )}
          </div>
        </div>

        {/* Recent Chat Activity Feed (1 col) */}
        <div className="space-y-4">
          <div className="flex justify-between items-center">
            <h2 className="text-xl font-bold text-slate-800 flex items-center gap-2">
              <Activity className="w-5 h-5 text-emerald-500" />
              Recent Queries
            </h2>
            <Link to="/observability" className="text-xs font-semibold text-emerald-600 hover:text-emerald-700 flex items-center gap-1">
              All Traces <ArrowRight className="w-3.5 h-3.5" />
            </Link>
          </div>

          <div className="glass-panel p-4 space-y-3">
            {telemetryLoading ? (
              <div className="text-center p-6 text-xs text-slate-400">
                Loading recent queries...
              </div>
            ) : telemetryError ? (
              <div className="text-center p-6 text-xs text-amber-700 flex flex-col items-center gap-1.5">
                <AlertCircle className="w-4 h-4" />
                <span>Failed to load recent queries.</span>
              </div>
            ) : traces.length === 0 ? (
              <div className="text-center p-6 text-xs text-slate-400">
                No recent chat queries. Ask questions in Chat to see activity here!
              </div>
            ) : (
              traces.slice(0, 5).map((t: QueryTrace) => (
                <div key={t.id} className="p-3 bg-white/60 border border-slate-100 rounded-xl space-y-1.5 shadow-sm">
                  <div className="flex justify-between items-center text-xs">
                    <span className="font-semibold text-slate-700 truncate max-w-[160px]">{t.dataset_name}</span>
                    {t.is_supported ? (
                      <span className="text-[10px] font-semibold text-emerald-700 bg-emerald-50 px-2 py-0.5 rounded border border-emerald-200">
                        Grounded ({Math.round(t.confidence * 100)}%)
                      </span>
                    ) : (
                      <span className="text-[10px] font-semibold text-amber-700 bg-amber-50 px-2 py-0.5 rounded border border-amber-200">
                        Insufficient Evidence
                      </span>
                    )}
                  </div>
                  <p className="text-xs text-slate-800 font-medium line-clamp-1">"{t.user_query}"</p>
                </div>
              ))
            )}
          </div>
        </div>

      </div>

    </div>
  );
}
