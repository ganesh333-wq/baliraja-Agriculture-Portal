import React from 'react';

function App() {
  return (
    <div className="min-h-screen bg-slate-900 text-white flex flex-col items-center justify-center p-6">
      <div className="max-w-xl text-center space-y-6">
        <h1 className="text-4xl font-extrabold tracking-tight bg-gradient-to-r from-emerald-400 to-green-500 bg-clip-text text-transparent">
          🌾 Baliraja Agriculture Portal
        </h1>
        <p className="text-lg text-slate-300">
          This is the modular React single-page application skeleton, fully configured for future dashboard migrations.
        </p>
        <div className="bg-slate-800 border border-slate-700 rounded-lg p-6 text-left space-y-4">
          <h2 className="text-xl font-semibold text-emerald-400">Target Feature Modules</h2>
          <ul className="space-y-2 text-sm text-slate-300">
            <li className="flex items-center gap-2">
              <span className="text-emerald-500">✓</span> 
              <strong>Portal Feature:</strong> Crop forms, fertilizer recommendations, and plant disease upload.
            </li>
            <li className="flex items-center gap-2">
              <span className="text-emerald-500">✓</span> 
              <strong>Admin Feature:</strong> Document manager, vector ingestion tracker, and settings adjustments.
            </li>
            <li className="flex items-center gap-2">
              <span className="text-emerald-500">✓</span> 
              <strong>AI Chat Feature:</strong> Streaming query assistant widget with citations badge overlays.
            </li>
          </ul>
        </div>
        <p className="text-xs text-slate-500">
          Currently serving Jinja2 templates via FastAPI backend for backward compatibility.
        </p>
      </div>
    </div>
  );
}

export default App;
