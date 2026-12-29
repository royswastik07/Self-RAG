import { useEffect, useRef, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import {
  getObservabilityData,
  type ChunkData,
  type DatasetStat,
  type MemorySession,
  type QueryRewrite,
  type QueryTrace,
  type ReflectionData,
} from '../services/api';
import {
  Activity, Target, CheckCircle2, AlertCircle, RefreshCw, Search,
  BrainCircuit, Database, FileText, Zap, Eye, ChevronRight, X, BookOpen
} from 'lucide-react';
import ReactMarkdown from 'react-markdown';

export default function ObservabilityPage() {
  const [searchTerm, setSearchTerm] = useState('');
  const [selectedTrace, setSelectedTrace] = useState<QueryTrace | null>(null);
  const [activeTab, setActiveTab] = useState<'traces' | 'datasets' | 'rewrites' | 'memory'>('traces');
  const closeButtonRef = useRef<HTMLButtonElement>(null);

  const { data, isLoading, isError, refetch, isRefetching } = useQuery({
    queryKey: ['observability'],
    queryFn: getObservabilityData,
    refetchInterval: 10000, // Auto-refresh every 10s
  });

  useEffect(() => {
    if (!selectedTrace) return;
    closeButtonRef.current?.focus();
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setSelectedTrace(null);
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => {
      window.removeEventListener('keydown', handleKeyDown);
    };
  }, [selectedTrace]);

  const kpis = data?.kpis;
  const traces = data?.traces ?? [];
  const datasetStats = data?.datasetStats ?? [];
  const queryRewrites = data?.queryRewrites ?? [];
  const memorySessions = data?.memorySessions ?? [];

  const meanConfidence = kpis?.meanConfidence ?? 0;
  const firstPassRate = kpis?.firstPassRate ?? 0;
  const groundedRate = kpis?.groundedRate ?? 0;

  const filteredTraces = traces.filter((t: QueryTrace) =>
    t.user_query.toLowerCase().includes(searchTerm.toLowerCase()) ||
    t.dataset_name.toLowerCase().includes(searchTerm.toLowerCase()) ||
    (t.final_answer && t.final_answer.toLowerCase().includes(searchTerm.toLowerCase()))
  );

  return (
    <div className="p-8 max-w-7xl mx-auto space-y-8">

      {/* Header */}
      <div className="flex flex-col md:flex-row justify-between items-start md:items-center gap-4">
        <div>
          <h1 className="text-3xl font-bold text-slate-800 flex items-center gap-3">
            <Activity className="w-8 h-8 text-emerald-500" />
            RAG Observability & Telemetry
          </h1>
          <p className="text-slate-500 text-sm mt-1">
            Real-time evaluation metrics, confidence & first-pass resolution statistics, and Self-RAG execution traces.
          </p>
        </div>

        <button
          onClick={() => refetch()}
          disabled={isRefetching}
          className="bg-white/80 border border-slate-200 text-slate-700 px-4 py-2 rounded-xl text-sm font-medium flex items-center gap-2 hover:bg-white transition-all shadow-sm disabled:opacity-50"
        >
          <RefreshCw className={`w-4 h-4 text-emerald-500 ${isRefetching ? 'animate-spin' : ''}`} />
          {isRefetching ? 'Refreshing...' : 'Refresh Telemetry'}
        </button>
      </div>

      {/* Fetch Error Banner */}
      {isError && (
        <div
          role="alert"
          className="glass-panel p-4 border border-amber-200 bg-amber-50/80 text-amber-800 flex items-center justify-between gap-4 text-sm"
        >
          <span className="flex items-center gap-2 font-medium">
            <AlertCircle className="w-4 h-4 shrink-0" />
            Failed to fetch observability telemetry. Showing fallback values.
          </span>
          <button
            onClick={() => refetch()}
            className="text-xs font-semibold px-3 py-1.5 rounded-lg bg-amber-100 hover:bg-amber-200 transition-colors"
          >
            Retry
          </button>
        </div>
      )}

      {/* 1. KPI Metrics Grid */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-5">

        {/* Mean Reflection Confidence */}
        <div className="glass-panel p-5 flex flex-col justify-between relative overflow-hidden">
          <div className="flex justify-between items-start">
            <span className="text-xs font-semibold text-slate-500 uppercase tracking-wider">Mean Confidence</span>
            <span className="p-2 bg-emerald-50 text-emerald-600 rounded-lg">
              <Target className="w-5 h-5" />
            </span>
          </div>
          <div className="my-3">
            <span className="text-3xl font-extrabold text-slate-800">
              {isLoading ? '...' : isError ? '—' : `${meanConfidence}%`}
            </span>
            <div className="w-full bg-slate-100 h-2 rounded-full mt-2 overflow-hidden">
              <div
                className="bg-gradient-to-r from-emerald-400 to-emerald-500 h-full transition-all duration-500"
                style={{ width: `${Math.min(100, meanConfidence)}%` }}
              />
            </div>
          </div>
          <span className="text-[11px] text-slate-400">Average self-reported reflection confidence</span>
        </div>

        {/* First-Pass Resolution Rate */}
        <div className="glass-panel p-5 flex flex-col justify-between relative overflow-hidden">
          <div className="flex justify-between items-start">
            <span className="text-xs font-semibold text-slate-500 uppercase tracking-wider">First-Pass Rate</span>
            <span className="p-2 bg-blue-50 text-blue-600 rounded-lg">
              <Zap className="w-5 h-5" />
            </span>
          </div>
          <div className="my-3">
            <span className="text-3xl font-extrabold text-slate-800">
              {isLoading ? '...' : isError ? '—' : `${firstPassRate}%`}
            </span>
            <div className="w-full bg-slate-100 h-2 rounded-full mt-2 overflow-hidden">
              <div
                className="bg-gradient-to-r from-blue-400 to-blue-500 h-full transition-all duration-500"
                style={{ width: `${Math.min(100, firstPassRate)}%` }}
              />
            </div>
          </div>
          <span className="text-[11px] text-slate-400">Queries answered without re-retrieval loops</span>
        </div>

        {/* Self-RAG Grounded Rate */}
        <div className="glass-panel p-5 flex flex-col justify-between relative overflow-hidden ring-2 ring-emerald-500/20">
          <div className="flex justify-between items-start">
            <span className="text-xs font-semibold text-slate-500 uppercase tracking-wider">Grounded Answers</span>
            <span className="p-2 bg-teal-50 text-teal-600 rounded-lg">
              <CheckCircle2 className="w-5 h-5" />
            </span>
          </div>
          <div className="my-3">
            <span className="text-3xl font-extrabold text-slate-800">
              {isLoading ? '...' : isError ? '—' : `${groundedRate}%`}
            </span>
            <div className="w-full bg-slate-100 h-2 rounded-full mt-2 overflow-hidden">
              <div
                className="bg-gradient-to-r from-teal-400 to-emerald-400 h-full transition-all duration-500"
                style={{ width: `${Math.min(100, groundedRate)}%` }}
              />
            </div>
          </div>
          <span className="text-[11px] text-slate-400">{kpis?.totalQueries ?? 0} total queries processed</span>
        </div>

      </div>

      {/* System Volume Bar */}
      <div className="glass-panel p-4 flex flex-wrap justify-around items-center gap-4 text-center">
        <div>
          <span className="text-xs text-slate-400 uppercase font-semibold">Datasets</span>
          <p className="text-lg font-bold text-slate-700">{kpis?.totalDatasets ?? 0}</p>
        </div>
        <div className="h-8 w-px bg-slate-200" />
        <div>
          <span className="text-xs text-slate-400 uppercase font-semibold">Documents</span>
          <p className="text-lg font-bold text-slate-700">{kpis?.totalDocuments ?? 0}</p>
        </div>
        <div className="h-8 w-px bg-slate-200" />
        <div>
          <span className="text-xs text-slate-400 uppercase font-semibold">Vector Chunks</span>
          <p className="text-lg font-bold text-slate-700">{kpis?.totalChunks ?? 0}</p>
        </div>
        <div className="h-8 w-px bg-slate-200" />
        <div>
          <span className="text-xs text-slate-400 uppercase font-semibold">Reflection Loop Rate</span>
          <p className="text-lg font-bold text-slate-700">{kpis?.reflectionLoopRate ?? 0}%</p>
        </div>
      </div>

      {/* Tabs Section */}
      <div className="space-y-4">
        <div className="flex border-b border-slate-200 gap-2">
          {([
            { id: 'traces', label: 'Query Execution Traces', icon: Eye },
            { id: 'datasets', label: 'Per-Dataset RAG Stats', icon: Database },
            { id: 'rewrites', label: 'Self-RAG Query Rewrites', icon: BrainCircuit },
            { id: 'memory', label: 'Memory & Entity Inspector', icon: BookOpen },
          ] as const).map((tab) => {
            const Icon = tab.icon;
            return (
              <button
                key={tab.id}
                onClick={() => setActiveTab(tab.id)}
                className={`flex items-center gap-2 px-4 py-2.5 text-sm font-semibold border-b-2 transition-all ${
                  activeTab === tab.id
                    ? 'border-emerald-500 text-emerald-600 bg-emerald-50/50 rounded-t-lg'
                    : 'border-transparent text-slate-500 hover:text-slate-700 hover:bg-white/50'
                }`}
              >
                <Icon className="w-4 h-4" />
                {tab.label}
              </button>
            );
          })}
        </div>

        {/* TAB 1: Query Execution Traces */}
        {activeTab === 'traces' && (
          <div className="space-y-4">
            <div className="flex justify-between items-center gap-4">
              <div className="relative flex-1 max-w-md">
                <Search className="w-4 h-4 absolute left-3 top-1/2 -translate-y-1/2 text-slate-400" />
                <input
                  type="text"
                  value={searchTerm}
                  onChange={(e) => setSearchTerm(e.target.value)}
                  placeholder="Search traces by query, dataset or answer..."
                  className="w-full pl-9 pr-4 py-2 bg-white border border-slate-200 rounded-xl text-sm outline-none focus:ring-2 focus:ring-emerald-500/20"
                />
              </div>
              <span className="text-xs text-slate-400 font-medium">
                Showing {filteredTraces.length} traces
              </span>
            </div>

            <div className="glass-panel overflow-hidden">
              <div className="overflow-x-auto">
                <table className="w-full text-left text-sm">
                  <thead className="bg-slate-50/80 text-slate-500 text-xs uppercase font-semibold border-b border-slate-200">
                    <tr>
                      <th className="p-3.5">Query</th>
                      <th className="p-3.5">Dataset</th>
                      <th className="p-3.5">Verdict</th>
                      <th className="p-3.5">Confidence</th>
                      <th className="p-3.5">Iterations</th>
                      <th className="p-3.5 text-right">Trace</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {filteredTraces.length === 0 ? (
                      <tr>
                        <td colSpan={6} className="p-8 text-center text-slate-400">
                          {isError
                            ? 'Unable to load query execution traces.'
                            : 'No query execution traces found. Start a chat to generate live traces!'}
                        </td>
                      </tr>
                    ) : (
                      filteredTraces.map((t: QueryTrace) => (
                        <tr
                          key={t.id}
                          tabIndex={0}
                          onClick={() => setSelectedTrace(t)}
                          onKeyDown={(e) => {
                            if (e.key === 'Enter' || e.key === ' ') {
                              e.preventDefault();
                              e.stopPropagation();
                              setSelectedTrace(t);
                            }
                          }}
                          className="hover:bg-emerald-50/40 focus:outline-none focus:bg-emerald-50/60 transition-colors cursor-pointer"
                        >
                          <td className="p-3.5 font-medium text-slate-800 max-w-xs truncate">{t.user_query}</td>
                          <td className="p-3.5 text-slate-600">{t.dataset_name}</td>
                          <td className="p-3.5">
                            {t.is_supported ? (
                              <span className="inline-flex items-center gap-1 text-xs font-semibold text-emerald-700 bg-emerald-50 px-2.5 py-1 rounded-md border border-emerald-200">
                                <CheckCircle2 className="w-3.5 h-3.5" /> Grounded
                              </span>
                            ) : (
                              <span className="inline-flex items-center gap-1 text-xs font-semibold text-amber-700 bg-amber-50 px-2.5 py-1 rounded-md border border-amber-200">
                                <AlertCircle className="w-3.5 h-3.5" /> Insufficient Evidence
                              </span>
                            )}
                          </td>
                          <td className="p-3.5 font-bold text-slate-700">{Math.round(t.confidence * 100)}%</td>
                          <td className="p-3.5">
                            <span className="text-xs bg-slate-100 text-slate-600 font-medium px-2 py-0.5 rounded">
                              {t.iterations} pass
                            </span>
                          </td>
                          <td className="p-3.5 text-right">
                            <ChevronRight className="w-4 h-4 text-slate-400 inline" />
                          </td>
                        </tr>
                      ))
                    )}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        )}

        {/* TAB 2: Per-Dataset RAG Stats */}
        {activeTab === 'datasets' && (
          <div className="glass-panel overflow-hidden">
            <table className="w-full text-left text-sm">
              <thead className="bg-slate-50/80 text-slate-500 text-xs uppercase font-semibold border-b border-slate-200">
                <tr>
                  <th className="p-4">Dataset Name</th>
                  <th className="p-4">Documents</th>
                  <th className="p-4">Total Queries</th>
                  <th className="p-4">Supported</th>
                  <th className="p-4">Mean Confidence %</th>
                  <th className="p-4">First-Pass Rate %</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {datasetStats.length === 0 ? (
                  <tr>
                    <td colSpan={6} className="p-8 text-center text-slate-400">
                      {isError ? 'Unable to load dataset statistics.' : 'No dataset statistics available yet.'}
                    </td>
                  </tr>
                ) : (
                  datasetStats.map((ds: DatasetStat) => (
                    <tr key={ds.dataset_id} className="hover:bg-slate-50/50">
                      <td className="p-4 font-semibold text-slate-800">{ds.dataset_name}</td>
                      <td className="p-4 text-slate-600">{ds.document_count}</td>
                      <td className="p-4 font-bold text-slate-700">{ds.total_queries}</td>
                      <td className="p-4 text-slate-600">{ds.supported_queries}</td>
                      <td className="p-4">
                        <span className="text-emerald-700 font-semibold">{ds.meanConfidence}%</span>
                      </td>
                      <td className="p-4">
                        <span className="text-blue-700 font-semibold">{ds.firstPassRate}%</span>
                      </td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        )}

        {/* TAB 3: Query Rewrites Log */}
        {activeTab === 'rewrites' && (
          <div className="glass-panel p-6 space-y-4">
            <h3 className="font-bold text-slate-800 flex items-center gap-2">
              <BrainCircuit className="w-5 h-5 text-emerald-500" />
              Self-RAG Query Rewriting Log
            </h3>
            <p className="text-xs text-slate-500">
              When initial document retrieval produces low confidence, Self-RAG rewrites the query to retry retrieval.
            </p>

            {queryRewrites.length === 0 ? (
              <div className="p-8 text-center text-slate-400 border border-dashed rounded-xl">
                {isError
                  ? 'Unable to load query rewrite logs.'
                  : 'No query rewrites recorded yet. Queries requiring multi-step reflection will log here.'}
              </div>
            ) : (
              <div className="space-y-3">
                {queryRewrites.map((qr: QueryRewrite, idx: number) => (
                  <div key={idx} className="bg-white/80 border border-slate-200 rounded-xl p-4 space-y-2 shadow-sm">
                    <div className="flex items-center justify-between text-xs font-semibold">
                      <span className="text-slate-400">Iteration {qr.iteration}</span>
                      <span className="text-amber-700 bg-amber-50 px-2 py-0.5 rounded">Reason: {qr.reason}</span>
                    </div>
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-sm">
                      <div className="bg-slate-50 p-2.5 rounded-lg border border-slate-100">
                        <span className="text-xs font-bold text-slate-400 uppercase block mb-1">Original Query</span>
                        <span className="text-slate-700">"{qr.original_query}"</span>
                      </div>
                      <div className="bg-emerald-50/60 p-2.5 rounded-lg border border-emerald-200">
                        <span className="text-xs font-bold text-emerald-700 uppercase block mb-1">Rewritten Query</span>
                        <span className="text-emerald-950 font-medium">"{qr.rewritten_query}"</span>
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}

        {/* TAB 4: Memory & Entity Inspector */}
        {activeTab === 'memory' && (
          <div className="space-y-4">
            {memorySessions.length === 0 ? (
              <div className="glass-panel p-8 text-center text-slate-400">
                {isError
                  ? 'Unable to load memory sessions.'
                  : 'No active memory sessions found. Start a conversation in Chat to generate rolling summaries.'}
              </div>
            ) : (
              memorySessions.map((sess: MemorySession) => (
                <div key={sess.id} className="glass-panel p-6 space-y-4">
                  <div className="flex justify-between items-center border-b border-slate-100 pb-3">
                    <div>
                      <h4 className="font-bold text-slate-800 text-lg">{sess.title}</h4>
                      <span className="text-xs text-slate-400">Dataset: {sess.dataset_name} • {sess.turn_count} turns</span>
                    </div>
                    <span className="text-xs bg-emerald-50 text-emerald-700 px-3 py-1 rounded-full font-semibold border border-emerald-200">
                      Active Session
                    </span>
                  </div>

                  <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                    {/* Summary */}
                    <div className="bg-white/80 p-4 rounded-xl border border-slate-200">
                      <span className="text-xs font-bold text-slate-400 uppercase block mb-2">Rolling Narrative Summary</span>
                      <p className="text-sm text-slate-700 leading-relaxed">{sess.rolling_summary}</p>
                    </div>

                    {/* Entities */}
                    <div className="bg-white/80 p-4 rounded-xl border border-slate-200">
                      <span className="text-xs font-bold text-slate-400 uppercase block mb-2">Extracted Entity Register (JSON)</span>
                      <pre className="text-xs bg-slate-900 text-emerald-400 p-3 rounded-lg overflow-x-auto font-mono">
                        {JSON.stringify(sess.entity_register, null, 2)}
                      </pre>
                    </div>
                  </div>
                </div>
              ))
            )}
          </div>
        )}
      </div>

      {/* TRACE DETAIL MODAL */}
      {selectedTrace && (
        <div
          className="fixed inset-0 z-50 bg-slate-900/40 backdrop-blur-sm flex items-center justify-center p-4"
          onKeyDown={(e) => {
            if (e.key === 'Escape') setSelectedTrace(null);
          }}
        >
          <div
            role="dialog"
            aria-modal="true"
            aria-label="Query trace detail"
            className="glass-panel bg-white w-full max-w-3xl max-h-[90vh] flex flex-col overflow-hidden shadow-2xl rounded-2xl"
          >

            {/* Modal Header */}
            <div className="p-5 border-b border-slate-200 flex justify-between items-center bg-slate-50/80">
              <div>
                <h3 className="font-bold text-slate-800 text-lg flex items-center gap-2">
                  <Eye className="w-5 h-5 text-emerald-500" />
                  Query Trace Detail
                </h3>
                <span className="text-xs text-slate-400">Dataset: {selectedTrace.dataset_name}</span>
              </div>
              <button
                ref={closeButtonRef}
                onClick={() => setSelectedTrace(null)}
                aria-label="Close trace detail"
                className="p-1.5 text-slate-400 hover:text-slate-700 rounded-lg hover:bg-slate-200 transition-colors"
              >
                <X className="w-5 h-5" />
              </button>
            </div>

            {/* Modal Body */}
            <div className="p-6 overflow-y-auto custom-scrollbar space-y-6">

              {/* Question & Answer */}
              <div className="space-y-3">
                <div className="bg-slate-900 text-white p-4 rounded-xl">
                  <span className="text-xs text-slate-400 font-semibold block mb-1 uppercase">User Query</span>
                  <p className="text-base font-medium">{selectedTrace.user_query}</p>
                </div>

                <div className="bg-white border border-slate-200 p-4 rounded-xl">
                  <span className="text-xs text-emerald-600 font-semibold block mb-1 uppercase">Final Answer</span>
                  <div className="prose prose-slate prose-sm max-w-none">
                    <ReactMarkdown>{selectedTrace.final_answer}</ReactMarkdown>
                  </div>
                </div>
              </div>

              {/* Reflection Details */}
              <div className="space-y-4">
                <h4 className="font-bold text-sm uppercase tracking-wider text-slate-500 border-b pb-2">
                  Self-RAG Evaluation Traces ({selectedTrace.reflections?.length || 0} Pass)
                </h4>

                {selectedTrace.reflections?.map((ref: ReflectionData, idx: number) => (
                  <div key={idx} className="bg-slate-50 border border-slate-200 rounded-xl p-4 space-y-3">
                    <div className="flex justify-between items-center">
                      <span className="font-bold text-slate-700 text-xs">Iteration {ref.iteration}</span>
                      <span className={`text-xs font-semibold px-2.5 py-0.5 rounded-full ${
                        ref.is_supported ? 'bg-emerald-100 text-emerald-800' : 'bg-amber-100 text-amber-800'
                      }`}>
                        {ref.is_supported ? 'Supported / Grounded' : 'Insufficient Evidence'} ({Math.round(ref.confidence * 100)}%)
                      </span>
                    </div>

                    <p className="text-xs text-slate-600 italic">"{ref.reason}"</p>

                    {ref.new_query && (
                      <div className="text-xs bg-blue-50 text-blue-800 p-2 rounded-lg border border-blue-100">
                        <strong>Rewritten Query:</strong> "{ref.new_query}"
                      </div>
                    )}

                    <div className="space-y-2 pt-2 border-t border-slate-200">
                      <span className="text-xs font-semibold text-slate-500 uppercase flex items-center gap-1">
                        <FileText className="w-3.5 h-3.5" /> Retrieved Document Chunks ({ref.retrieved_chunks.length})
                      </span>
                      {ref.retrieved_chunks.map((c: ChunkData, cIdx: number) => (
                        <div key={cIdx} className="bg-white p-3 rounded-lg border border-slate-200 text-xs">
                          <div className="flex justify-between font-semibold text-slate-700 mb-1">
                            <span>{c.file_name}</span>
                            <span className="text-slate-400 font-normal">
                              Score: {typeof c.confidence_score === 'number' ? c.confidence_score.toFixed(3) : 'N/A'}
                            </span>
                          </div>
                          <p className="text-slate-500 line-clamp-3">{c.content}</p>
                        </div>
                      ))}
                    </div>
                  </div>
                ))}
              </div>

            </div>
          </div>
        </div>
      )}

    </div>
  );
}
