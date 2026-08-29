import React from 'react';
import { BrowserRouter as Router, Routes, Route, Link, useLocation } from 'react-router-dom';
import { Database, MessageSquare, Settings, Activity, Eye } from 'lucide-react';
import DatasetsPage from './pages/DatasetsPage';
import ChatPage from './pages/ChatPage';
import ObservabilityPage from './pages/ObservabilityPage';
import DashboardPage from './pages/DashboardPage';

function Sidebar() {
  const location = useLocation();
  const navItems = [
    { path: '/', name: 'Dashboard', icon: <Activity className="w-5 h-5" /> },
    { path: '/observability', name: 'Observability', icon: <Eye className="w-5 h-5" /> },
    { path: '/datasets', name: 'Datasets', icon: <Database className="w-5 h-5" /> },
    { path: '/chat', name: 'Chat', icon: <MessageSquare className="w-5 h-5" /> },
    { path: '/settings', name: 'Settings', icon: <Settings className="w-5 h-5" /> },
  ];

  return (
    <div className="w-64 h-screen bg-slate-900 text-slate-300 flex flex-col shrink-0">
      <div className="p-6">
        <h1 className="text-2xl font-bold text-white flex items-center gap-2">
          <span className="bg-gradient-to-r from-emerald-400 to-cyan-400 bg-clip-text text-transparent">Self-RAG</span>
        </h1>
      </div>
      <nav className="flex-1 px-4 space-y-2">
        {navItems.map((item) => {
          const isActive = location.pathname === item.path || (item.path !== '/' && location.pathname.startsWith(item.path));
          return (
            <Link
              key={item.path}
              to={item.path}
              className={`flex items-center gap-3 px-4 py-3 rounded-xl transition-all duration-200 ${
                isActive 
                  ? 'bg-slate-800 text-emerald-400 font-medium shadow-sm' 
                  : 'hover:bg-slate-800/50 hover:text-white'
              }`}
            >
              {item.icon}
              {item.name}
            </Link>
          );
        })}
      </nav>
      <div className="p-4 border-t border-slate-800 text-xs text-slate-500 text-center">
        Enterprise RAG V1.0
      </div>
    </div>
  );
}

export default function App() {
  return (
    <Router>
      <div className="flex h-screen w-full bg-slate-50 overflow-hidden font-sans">
        <Sidebar />
        <main className="flex-1 overflow-y-auto custom-scrollbar relative">
          <div className="absolute inset-0 bg-gradient-to-br from-emerald-50/50 via-transparent to-cyan-50/50 pointer-events-none" />
          <div className="relative z-10 h-full">
            <Routes>
              <Route path="/" element={<DashboardPage />} />
              <Route path="/observability" element={<ObservabilityPage />} />
              <Route path="/datasets" element={<DatasetsPage />} />
              <Route path="/chat" element={<ChatPage />} />
              <Route path="/settings" element={<div className="p-8"><h2 className="text-2xl font-bold text-slate-800 mb-4">Settings</h2><p className="text-slate-500 text-sm">System configuration settings managed via .env file.</p></div>} />
            </Routes>
          </div>
        </main>
      </div>
    </Router>
  );
}
