import React, { useState, useRef, useEffect } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import {
  streamChat,
  getDatasets,
  getDatasetSessions,
  createSession,
  deleteSession,
  renameSession,
  getSessionMessages,
  type ChatStreamEvent,
  type ChunkData,
  type DatasetSummary,
  type ReflectionData,
  type SessionMessage,
} from '../services/api';
import { Send, Bot, BrainCircuit, FileText, CheckCircle2, AlertCircle, Plus, MessageSquare, Trash2, Pencil, Check, ChevronLeft, PanelLeft } from 'lucide-react';
import ReactMarkdown from 'react-markdown';

interface ChatMessage {
  clientId?: string;
  role: 'user' | 'assistant';
  content: string;
  isLoading?: boolean;
  statusMessage?: string;
  thinkingText?: string;
  error?: string;
  sources?: ChunkData[];
  reflections?: ReflectionData[] | null;
}

export default function ChatPage() {
  const queryClient = useQueryClient();
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState('');
  const [selectedDataset, setSelectedDataset] = useState<number | undefined>(undefined);
  const [activeSessionId, setActiveSessionId] = useState<string | undefined>(undefined);
  const [selectedMessageIdx, setSelectedMessageIdx] = useState<number | null>(null);
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [editingSessionId, setEditingSessionId] = useState<string | null>(null);
  const [editingTitle, setEditingTitle] = useState('');
  const [isStreaming, setIsStreaming] = useState(false);

  const messagesEndRef = useRef<HTMLDivElement>(null);
  const initializedDatasetRef = useRef<number | undefined>(undefined);
  const streamAbortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    return () => {
      streamAbortRef.current?.abort();
    };
  }, []);

  // Fetch Datasets
  const { data: datasets } = useQuery({ queryKey: ['datasets'], queryFn: getDatasets });

  // Fetch Sessions for selected dataset
  const { data: sessions, isLoading: sessionsLoading } = useQuery({
    queryKey: ['sessions', selectedDataset],
    queryFn: () => (selectedDataset ? getDatasetSessions(selectedDataset) : Promise.resolve([])),
    enabled: !!selectedDataset,
  });

  // Helper to convert SessionMessage[] into ChatMessage[] paired by role
  const mapSessionMessages = (history: SessionMessage[]): ChatMessage[] => {
    const restored: ChatMessage[] = [];
    for (const msg of history) {
      if (msg.role === 'user') {
        restored.push({ role: 'user', content: msg.content });
      } else {
        const reflections = msg.reflections && msg.reflections.length > 0 ? msg.reflections : null;
        const lastRef = reflections ? reflections[reflections.length - 1] : null;
        restored.push({
          role: 'assistant',
          content: msg.content,
          sources: lastRef ? lastRef.retrieved_chunks : [],
          reflections,
        });
      }
    }
    return restored;
  };

  // Helper to load session messages
  const loadSessionMessages = async (sessionId: string, isStale?: () => boolean) => {
    const history = await getSessionMessages(sessionId);
    if (isStale?.()) return;
    setMessages(mapSessionMessages(history));
  };

  // When dataset changes, reuse cached sessions query to select latest or create one
  useEffect(() => {
    streamAbortRef.current?.abort();
    if (!selectedDataset) {
      initializedDatasetRef.current = undefined;
      setMessages([]);
      setActiveSessionId(undefined);
      setSelectedMessageIdx(null);
      return;
    }

    if (sessionsLoading || sessions === undefined) {
      return;
    }

    if (initializedDatasetRef.current === selectedDataset) {
      return;
    }

    let cancelled = false;
    initializedDatasetRef.current = selectedDataset;
    const targetDataset = selectedDataset;
    const isStale = () => cancelled;

    const initSession = async () => {
      if (sessions.length > 0) {
        const latest = sessions[0];
        if (isStale()) return;
        setActiveSessionId(latest.id);
        setSelectedMessageIdx(null);
        await loadSessionMessages(latest.id, isStale);
      } else {
        const newSess = await createSession(targetDataset);
        if (isStale()) return;
        queryClient.invalidateQueries({ queryKey: ['sessions', targetDataset] });
        setActiveSessionId(newSess.id);
        setSelectedMessageIdx(null);
        setMessages([]);
      }
    };

    initSession();

    return () => {
      cancelled = true;
    };
  }, [selectedDataset, sessions, sessionsLoading, queryClient]);

  // Create new session mutation
  const newChatMutation = useMutation({
    mutationFn: (datasetId: number) => createSession(datasetId),
    onSuccess: (newSess) => {
      streamAbortRef.current?.abort();
      queryClient.invalidateQueries({ queryKey: ['sessions', selectedDataset] });
      setActiveSessionId(newSess.id);
      setMessages([]);
      setSelectedMessageIdx(null);
    }
  });

  // Rename session mutation
  const renameSessionMutation = useMutation({
    mutationFn: ({ id, title }: { id: string; title: string }) => renameSession(id, title),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['sessions', selectedDataset] });
      setEditingSessionId(null);
    }
  });

  // Delete session mutation
  const deleteSessionMutation = useMutation({
    mutationFn: (sessionId: string) => deleteSession(sessionId),
    onSuccess: (_, deletedId) => {
      queryClient.invalidateQueries({ queryKey: ['sessions', selectedDataset] });
      if (activeSessionId === deletedId) {
        streamAbortRef.current?.abort();
        // If deleted active session, pick remaining or clear
        const remaining = sessions?.filter(s => s.id !== deletedId);
        if (remaining && remaining.length > 0) {
          setActiveSessionId(remaining[0].id);
          loadSessionMessages(remaining[0].id);
        } else if (selectedDataset) {
          newChatMutation.mutate(selectedDataset);
        } else {
          setActiveSessionId(undefined);
          setMessages([]);
        }
      }
    }
  });

  // Stream chat over SSE, bound strictly to the originating conversation & assistant message
  const runStreamChat = async (
    query: string,
    targetDatasetId: number,
    targetSessionId: string | undefined,
    targetMsgId: string
  ) => {
    streamAbortRef.current?.abort();
    const controller = new AbortController();
    streamAbortRef.current = controller;
    setIsStreaming(true);

    const isStillActive = () =>
      streamAbortRef.current === controller && !controller.signal.aborted;

    const updateTargetMessage = (updater: (msg: ChatMessage) => ChatMessage) => {
      if (!isStillActive()) return;
      setMessages(prev => {
        const idx = prev.findIndex(m => m.clientId === targetMsgId && m.isLoading);
        if (idx === -1) return prev;
        const copy = [...prev];
        copy[idx] = updater(copy[idx]);
        return copy;
      });
    };

    try {
      await streamChat(
        query,
        targetDatasetId,
        targetSessionId,
        (event: ChatStreamEvent) => {
          if (!isStillActive()) return;
          if (event.type === 'meta') {
            setActiveSessionId(event.session_id);
          } else if (event.type === 'status') {
            updateTargetMessage(msg => ({ ...msg, statusMessage: event.message }));
          } else if (event.type === 'rewrite') {
            updateTargetMessage(msg => ({
              ...msg,
              statusMessage: `Rewrote query: "${event.new_query.slice(0, 80)}${event.new_query.length > 80 ? '...' : ''}"`,
            }));
          } else if (event.type === 'thinking') {
            updateTargetMessage(msg => ({
              ...msg,
              thinkingText: (msg.thinkingText || '') + event.delta,
              statusMessage: msg.content ? msg.statusMessage : 'Reasoning...',
            }));
          } else if (event.type === 'token_reset') {
            updateTargetMessage(msg => ({ ...msg, content: '', thinkingText: '' }));
          } else if (event.type === 'token') {
            updateTargetMessage(msg => ({
              ...msg,
              content: msg.content + event.delta,
              statusMessage: 'Generating answer...',
            }));
          } else if (event.type === 'done') {
            setActiveSessionId(event.session_id);
            queryClient.invalidateQueries({ queryKey: ['sessions', targetDatasetId] });
            setMessages(prev => {
              const idx = prev.findIndex(m => m.clientId === targetMsgId && m.isLoading);
              if (idx === -1) return prev;
              const copy = [...prev];
              copy[idx] = {
                clientId: targetMsgId,
                role: 'assistant',
                isLoading: false,
                content: event.answer,
                sources: event.sources,
                reflections: event.reflections,
              };
              setSelectedMessageIdx(idx);
              return copy;
            });
          } else if (event.type === 'error') {
            updateTargetMessage(msg => ({
              ...msg,
              isLoading: false,
              statusMessage: undefined,
              error: event.detail || 'Generation failed.',
              content: msg.content,
            }));
          }
        },
        controller.signal
      );
    } catch (err) {
      if ((err as Error)?.name !== 'AbortError' && isStillActive()) {
        const errMsg = (err as Error)?.message || 'An error occurred while generating the response.';
        updateTargetMessage(msg => ({
          ...msg,
          isLoading: false,
          statusMessage: undefined,
          error: errMsg,
          content: msg.content,
        }));
      }
    } finally {
      if (streamAbortRef.current === controller) {
        streamAbortRef.current = null;
        setIsStreaming(false);
      }
    }
  };

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!input.trim() || !selectedDataset || isStreaming) return;

    const queryText = input;
    const targetDatasetId = selectedDataset;
    const targetSessionId = activeSessionId;
    const targetMsgId = `stream_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;

    setMessages(prev => [
      ...prev,
      { role: 'user', content: queryText },
      {
        clientId: targetMsgId,
        role: 'assistant',
        content: '',
        isLoading: true,
        statusMessage: 'Retrieving context...',
      }
    ]);
    setInput('');
    void runStreamChat(queryText, targetDatasetId, targetSessionId, targetMsgId);
  };

  const handleSelectSession = async (sessId: string) => {
    if (editingSessionId === sessId) return;
    streamAbortRef.current?.abort();
    setActiveSessionId(sessId);
    setSelectedMessageIdx(null);
    await loadSessionMessages(sessId);
  };

  const handleSaveRename = (sessId: string) => {
    if (editingTitle.trim()) {
      renameSessionMutation.mutate({ id: sessId, title: editingTitle.trim() });
    } else {
      setEditingSessionId(null);
    }
  };

  const selectedAiMessage = selectedMessageIdx !== null ? messages[selectedMessageIdx] : null;

  return (
    <div className="flex h-full p-4 gap-4 relative overflow-hidden">
      
      {/* 1. Left Sidebar: Conversation History */}
      <div className={`transition-all duration-300 flex flex-col shrink-0 ${sidebarOpen ? 'w-64' : 'w-14'}`}>
        <div className="glass-panel h-full flex flex-col overflow-hidden">
          
          {/* Sidebar Top Controls */}
          {sidebarOpen ? (
            <div className="p-3 border-b border-white/20 flex justify-between items-center gap-2 bg-white/40 backdrop-blur-md">
              <button
                onClick={() => selectedDataset && newChatMutation.mutate(selectedDataset)}
                disabled={!selectedDataset || newChatMutation.isPending}
                className="flex-1 bg-slate-900 text-white text-xs font-semibold py-2 px-3 rounded-lg flex items-center justify-center gap-2 hover:bg-slate-800 disabled:opacity-50 transition-all shadow-sm"
              >
                <Plus className="w-4 h-4" />
                New Chat
              </button>

              <button
                onClick={() => setSidebarOpen(false)}
                className="p-1.5 text-slate-400 hover:text-slate-700 rounded-md transition-colors shrink-0"
                title="Collapse sidebar"
              >
                <ChevronLeft className="w-4 h-4" />
              </button>
            </div>
          ) : (
            <div className="p-2 border-b border-white/20 flex flex-col items-center gap-2 bg-white/40 backdrop-blur-md">
              <button
                onClick={() => setSidebarOpen(true)}
                className="p-2 text-slate-600 hover:text-slate-900 hover:bg-white/60 rounded-lg transition-colors"
                title="Expand sidebar"
              >
                <PanelLeft className="w-5 h-5" />
              </button>
              <button
                onClick={() => selectedDataset && newChatMutation.mutate(selectedDataset)}
                disabled={!selectedDataset}
                title="New Chat"
                className="bg-slate-900 text-white p-2 rounded-lg flex items-center justify-center hover:bg-slate-800 disabled:opacity-50"
              >
                <Plus className="w-4 h-4" />
              </button>
            </div>
          )}

          {/* Session List */}
          {sidebarOpen && (
            <div className="flex-1 overflow-y-auto custom-scrollbar p-2 space-y-1">
              {!selectedDataset ? (
                <div className="text-center p-4 text-xs text-slate-400">
                  Select a dataset to view chat history
                </div>
              ) : sessionsLoading ? (
                <div className="text-center p-4 text-xs text-slate-400">Loading history...</div>
              ) : sessions?.length === 0 ? (
                <div className="text-center p-4 text-xs text-slate-400">No past conversations</div>
              ) : (
                sessions?.map((sess) => (
                  <div
                    key={sess.id}
                    onClick={() => handleSelectSession(sess.id)}
                    className={`group relative p-2.5 rounded-lg text-xs cursor-pointer transition-all flex items-center justify-between gap-2 border ${
                      activeSessionId === sess.id
                        ? 'bg-emerald-50/80 border-emerald-300 text-emerald-950 font-semibold shadow-sm'
                        : 'border-transparent text-slate-600 hover:bg-white/60 hover:text-slate-900'
                    }`}
                  >
                    <div className="flex items-center gap-2 truncate flex-1 min-w-0">
                      <MessageSquare className={`w-3.5 h-3.5 shrink-0 ${activeSessionId === sess.id ? 'text-emerald-600' : 'text-slate-400'}`} />
                      
                      {editingSessionId === sess.id ? (
                        <div className="flex items-center gap-1 flex-1 min-w-0" onClick={(e) => e.stopPropagation()}>
                          <input
                            type="text"
                            value={editingTitle}
                            onChange={(e) => setEditingTitle(e.target.value)}
                            onKeyDown={(e) => {
                              if (e.key === 'Enter') handleSaveRename(sess.id);
                              if (e.key === 'Escape') setEditingSessionId(null);
                            }}
                            autoFocus
                            className="w-full bg-white border border-emerald-400 rounded px-1.5 py-0.5 text-xs text-slate-800 outline-none"
                          />
                          <button
                            onClick={() => handleSaveRename(sess.id)}
                            className="p-1 text-emerald-600 hover:bg-emerald-100 rounded"
                          >
                            <Check className="w-3.5 h-3.5" />
                          </button>
                        </div>
                      ) : (
                        <span className="truncate">{sess.title}</span>
                      )}
                    </div>

                    {editingSessionId !== sess.id && (
                      <div className="opacity-0 group-hover:opacity-100 flex items-center gap-0.5 shrink-0 transition-opacity">
                        <button
                          onClick={(e) => {
                            e.stopPropagation();
                            setEditingSessionId(sess.id);
                            setEditingTitle(sess.title);
                          }}
                          className="p-1 text-slate-400 hover:text-emerald-600 rounded hover:bg-emerald-50"
                          title="Rename chat"
                        >
                          <Pencil className="w-3.5 h-3.5" />
                        </button>
                        <button
                          onClick={(e) => {
                            e.stopPropagation();
                            if (window.confirm(`Delete conversation "${sess.title}"?`)) {
                              deleteSessionMutation.mutate(sess.id);
                            }
                          }}
                          className="p-1 text-slate-400 hover:text-red-500 rounded hover:bg-red-50"
                          title="Delete chat"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    )}
                  </div>
                ))
              )}
            </div>
          )}

        </div>
      </div>

      {/* 2. Main Chat Area */}
      <div className="flex-1 flex flex-col gap-4 max-w-4xl mx-auto w-full min-w-0">
        
        {/* Header Bar */}
        <div className="glass-panel p-4 flex justify-between items-center gap-3 z-10 shrink-0 min-w-0 overflow-hidden">
          <div className="flex items-center gap-3 min-w-0 flex-1">
            {!sidebarOpen && (
              <button
                onClick={() => setSidebarOpen(true)}
                className="p-1.5 text-slate-600 hover:text-slate-900 hover:bg-white/60 rounded-lg transition-colors flex items-center gap-1.5 text-xs font-medium border border-slate-200 shadow-sm shrink-0"
                title="Open conversation history"
              >
                <PanelLeft className="w-4 h-4 text-emerald-600" />
                <span>History</span>
              </button>
            )}
            <h2 className="text-xl font-bold text-slate-800 shrink-0">Chat</h2>
            {activeSessionId && (
              <span className="text-xs text-slate-500 font-medium bg-slate-100 px-2.5 py-1 rounded-full border border-slate-200 truncate min-w-0">
                {sessions?.find(s => s.id === activeSessionId)?.title || "Active Session"}
              </span>
            )}
          </div>

          <select 
            className="bg-white/50 border border-slate-200 rounded-lg px-3 py-1.5 text-sm outline-none focus:ring-2 focus:ring-emerald-500/20 shrink-0 max-w-[180px]"
            value={selectedDataset || ''}
            onChange={(e) => setSelectedDataset(e.target.value ? Number(e.target.value) : undefined)}
          >
            <option value="">Select a Dataset</option>
            {datasets?.map((ds: DatasetSummary) => (
              <option key={ds.id} value={ds.id}>{ds.name}</option>
            ))}
          </select>
        </div>

        {/* Message Container */}
        <div className="glass-panel flex-1 flex flex-col overflow-hidden relative">
          <div className="flex-1 overflow-y-auto p-6 space-y-6 custom-scrollbar">
            {messages.length === 0 ? (
              <div className="h-full flex flex-col items-center justify-center text-slate-400 gap-4">
                <Bot className="w-16 h-16 opacity-20" />
                <p>{selectedDataset ? 'Ask a question based on your documents...' : 'Select a dataset from the dropdown to start'}</p>
              </div>
            ) : (
              messages.map((msg, idx) => (
                <div key={idx} className={`flex gap-4 ${msg.role === 'user' ? 'justify-end' : 'justify-start'}`}>
                  {msg.role === 'assistant' && (
                    <div className="w-8 h-8 rounded-full bg-gradient-to-br from-emerald-400 to-cyan-400 flex items-center justify-center shrink-0 shadow-md">
                      <Bot className="w-5 h-5 text-white" />
                    </div>
                  )}
                  <div className={`max-w-[80%] rounded-2xl px-5 py-3 ${
                    msg.role === 'user' 
                      ? 'bg-slate-900 text-white shadow-md rounded-br-none'
                      : `bg-white/60 border border-white/40 shadow-sm rounded-bl-none cursor-pointer transition-all hover:bg-white/80 ${selectedMessageIdx === idx ? 'ring-2 ring-emerald-400' : ''}`
                  }`}
                  onClick={() => msg.role === 'assistant' && setSelectedMessageIdx(idx)}
                  >
                    {msg.isLoading ? (
                      <div className="space-y-2">
                        <div className="flex items-center gap-2 text-emerald-600 font-medium text-xs">
                          <BrainCircuit className="w-4 h-4 animate-pulse shrink-0" />
                          <span>{msg.statusMessage || 'Thinking & Reflecting...'}</span>
                        </div>
                        {msg.thinkingText && !msg.content && (
                          <details className="text-xs text-slate-500 bg-slate-50/80 border border-slate-200/70 rounded-lg px-3 py-2">
                            <summary className="cursor-pointer font-medium text-slate-600 select-none">
                              Live reasoning ({msg.thinkingText.length} chars)
                            </summary>
                            <p className="mt-1.5 whitespace-pre-wrap max-h-40 overflow-y-auto custom-scrollbar font-mono text-[11px] leading-relaxed">
                              {msg.thinkingText}
                            </p>
                          </details>
                        )}
                        {msg.content && (
                          <div className="prose prose-slate prose-sm max-w-none">
                            <ReactMarkdown>{msg.content}</ReactMarkdown>
                          </div>
                        )}
                      </div>
                    ) : (
                      <div className="prose prose-slate prose-sm max-w-none">
                        {msg.content && <ReactMarkdown>{msg.content}</ReactMarkdown>}
                        {msg.error && (
                          <div className={`${msg.content ? 'mt-3 pt-2 border-t border-red-200/60' : ''} flex items-start gap-2 text-xs text-red-700 bg-red-50/80 border border-red-200 rounded-lg px-3 py-2`}>
                            <AlertCircle className="w-4 h-4 shrink-0 mt-0.5 text-red-500" />
                            <span>
                              {msg.content ? 'Response incomplete — ' : ''}
                              {msg.error}
                            </span>
                          </div>
                        )}
                        {msg.reflections && (
                          <div className="mt-3 pt-3 border-t border-slate-200/50 flex gap-2 items-center text-xs font-medium text-slate-500">
                            {msg.reflections[msg.reflections.length - 1].is_supported ? (
                              <span className="flex items-center gap-1 text-emerald-600 bg-emerald-50 px-2 py-1 rounded-md">
                                <CheckCircle2 className="w-3.5 h-3.5" /> Grounded ({Math.round(msg.reflections[msg.reflections.length - 1].confidence * 100)}%)
                              </span>
                            ) : (
                              <span className="flex items-center gap-1 text-amber-600 bg-amber-50 px-2 py-1 rounded-md">
                                <AlertCircle className="w-3.5 h-3.5" /> Insufficient Evidence
                              </span>
                            )}
                            <span className="flex items-center gap-1 bg-slate-100 px-2 py-1 rounded-md text-slate-600">
                              <BrainCircuit className="w-3.5 h-3.5" /> {msg.reflections.length} Reflection(s)
                            </span>
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                </div>
              ))
            )}
            <div ref={messagesEndRef} />
          </div>

          {/* Form Input */}
          <div className="p-4 bg-white/40 border-t border-white/20 backdrop-blur-md">
            <form onSubmit={handleSubmit} className="flex gap-2">
              <input
                type="text"
                value={input}
                onChange={(e) => setInput(e.target.value)}
                placeholder={selectedDataset ? "Ask about your documents..." : "Select a dataset first..."}
                disabled={isStreaming || !selectedDataset}
                className="flex-1 rounded-xl border border-slate-200 bg-white/80 px-4 py-3 outline-none focus:ring-2 focus:ring-emerald-500/20 focus:border-emerald-500 transition-all shadow-inner disabled:opacity-50"
              />
              <button 
                type="submit" 
                disabled={isStreaming || !input.trim() || !selectedDataset}
                className="bg-slate-900 text-white p-3 rounded-xl hover:bg-slate-800 transition-all shadow-md disabled:opacity-50 flex items-center justify-center w-12"
              >
                <Send className="w-5 h-5" />
              </button>
            </form>
          </div>
        </div>
      </div>

      {/* 3. Right Side Panel: Reflection & Sources */}
      <div className={`w-80 max-w-[calc(100%-2rem)] shrink-0 transition-all duration-300 ${selectedAiMessage ? 'opacity-100 translate-x-0 absolute right-4 top-4 bottom-4 z-30 shadow-2xl xl:static xl:top-auto xl:bottom-auto xl:right-auto xl:z-auto xl:shadow-none xl:h-full rounded-2xl' : 'opacity-0 translate-x-8 pointer-events-none absolute right-4 top-4 bottom-4'}`}>
        <div className="bg-white border border-slate-200 shadow-xl rounded-2xl xl:bg-white/70 xl:backdrop-blur-md xl:border-white/20 h-full flex flex-col overflow-hidden">
          <div className="p-4 border-b border-slate-200/60 bg-white sticky top-0 z-10 flex justify-between items-center shrink-0">
            <h3 className="font-bold text-slate-800 flex items-center gap-2">
              <BrainCircuit className="w-5 h-5 text-emerald-500" />
              Self-RAG Logs
            </h3>
            <button onClick={() => setSelectedMessageIdx(null)} aria-label="Close Self-RAG logs" className="text-slate-400 hover:text-slate-600 p-1 rounded hover:bg-slate-100">×</button>
          </div>
          
          <div className="flex-1 overflow-y-auto p-4 custom-scrollbar space-y-6">
            {selectedAiMessage?.reflections?.map((ref: ReflectionData, i: number) => (
              <div key={i} className="space-y-3">
                <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-slate-400">
                  <div className="h-px flex-1 bg-slate-200" />
                  Iteration {ref.iteration}
                  <div className="h-px flex-1 bg-slate-200" />
                </div>
                
                {ref.new_query && (
                  <div className="bg-blue-50/50 border border-blue-100 rounded-lg p-3 text-sm">
                    <span className="font-semibold text-blue-700 block mb-1">Rewritten Query:</span>
                    <span className="text-slate-700 italic">"{ref.new_query}"</span>
                  </div>
                )}

                <div className={`rounded-lg p-3 text-sm border ${ref.is_supported ? 'bg-emerald-50/50 border-emerald-100' : 'bg-amber-50/50 border-amber-100'}`}>
                  <div className="flex justify-between items-center mb-2">
                    <span className={`font-semibold ${ref.is_supported ? 'text-emerald-700' : 'text-amber-700'}`}>Reflection Verdict</span>
                    <span className="text-xs font-medium px-2 py-0.5 rounded-full bg-white shadow-sm border border-slate-100">
                      Conf: {Math.round(ref.confidence * 100)}%
                    </span>
                  </div>
                  <p className="text-slate-600 text-xs leading-relaxed">{ref.reason}</p>
                  {!ref.is_supported && ref.retrieve_again && (
                    <div className="mt-2 text-amber-700 font-medium text-xs flex items-center gap-1">
                      <AlertCircle className="w-3.5 h-3.5" /> Decided to re-retrieve
                    </div>
                  )}
                </div>

                <div className="space-y-2">
                  <span className="text-xs font-semibold text-slate-500 uppercase flex items-center gap-1">
                    <FileText className="w-3.5 h-3.5" /> Retrieved Chunks ({ref.retrieved_chunks.length})
                  </span>
                  {ref.retrieved_chunks.map((chunk: ChunkData, j: number) => (
                    <div key={j} className="bg-white/60 border border-slate-100 rounded-lg p-3 shadow-sm hover:shadow-md transition-shadow">
                      <div className="flex justify-between items-start mb-1 gap-2">
                        <span className="text-xs font-bold text-slate-700 truncate">{chunk.file_name}</span>
                        <span className="text-[10px] bg-slate-100 text-slate-500 px-1.5 py-0.5 rounded whitespace-nowrap">
                          Score: {typeof chunk.confidence_score === 'number' ? chunk.confidence_score.toFixed(3) : 'N/A'}
                        </span>
                      </div>
                      <p className="text-xs text-slate-500 line-clamp-3 leading-relaxed">{chunk.content}</p>
                    </div>
                  ))}
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>

    </div>
  );
}
