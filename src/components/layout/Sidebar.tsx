import React from 'react';
import {
  AudioLines,
  BrainCircuit,
  ChevronLeft,
  ChevronRight,
  Compass,
  Database,
  FileBarChart2,
  LayoutDashboard,
  Sparkles,
  Waves,
  X,
} from 'lucide-react';
import type { DatasetId, NavRoute } from '../../types';

interface SidebarProps {
  activeRoute: NavRoute;
  onNavigate: (route: NavRoute) => void;
  collapsed: boolean;
  onToggleCollapse: () => void;
  mobileOpen: boolean;
  onCloseMobile: () => void;
  datasetId: DatasetId;
  testAccuracy: number | null;
  trainingActive: boolean;
}

const NAV_GROUPS: Array<{
  label: string;
  items: Array<{ id: NavRoute; label: string; icon: React.ComponentType<{ className?: string }> }>;
}> = [
  {
    label: 'Workspace',
    items: [
      { id: 'dashboard', label: 'Dashboard', icon: LayoutDashboard },
      { id: 'studio', label: 'Audio Studio', icon: Waves },
      { id: 'lab', label: 'ML Laboratory', icon: BrainCircuit },
    ],
  },
  {
    label: 'Data & Intelligence',
    items: [
      { id: 'features', label: 'Feature Map', icon: Compass },
      { id: 'explorer', label: 'Dataset Explorer', icon: Database },
      { id: 'analyst', label: 'AI Data Analyst', icon: Sparkles },
      { id: 'reports', label: 'Reports & Runs', icon: FileBarChart2 },
    ],
  },
];

export function Sidebar({
  activeRoute,
  onNavigate,
  collapsed,
  onToggleCollapse,
  mobileOpen,
  onCloseMobile,
  datasetId,
  testAccuracy,
  trainingActive,
}: SidebarProps) {
  const renderNavContent = (isMobile = false) => {
    const isCollapsed = collapsed && !isMobile;

    return (
      <div className="flex h-full flex-col bg-white dark:bg-[#10131A] border-r border-slate-200 dark:border-white/[0.08] select-none">
        {/* Brand Header */}
        <div
          className={`flex h-15 items-center border-b border-slate-200 dark:border-white/[0.08] px-4 ${
            isCollapsed ? 'justify-center' : 'justify-between'
          }`}
        >
          <button
            type="button"
            onClick={() => {
              onNavigate('dashboard');
              if (isMobile) onCloseMobile();
            }}
            className="flex items-center gap-3 text-left focus:outline-none"
          >
            <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-gradient-to-br from-violet-600 to-blue-500 text-white shadow-sm">
              <AudioLines className="h-4.5 w-4.5" />
            </span>
            {!isCollapsed && (
              <div className="min-w-0">
                <div className="font-display text-sm font-bold text-slate-900 dark:text-slate-100 truncate">
                  SoundML Studio
                </div>
                <div className="text-[11px] text-slate-500 dark:text-slate-400 truncate">
                  Audio Intelligence
                </div>
              </div>
            )}
          </button>

          {isMobile && (
            <button
              type="button"
              onClick={onCloseMobile}
              aria-label="Close navigation drawer"
              className="rounded-lg p-1.5 text-slate-500 hover:bg-slate-100 dark:text-slate-400 dark:hover:bg-white/[0.06]"
            >
              <X className="h-4 w-4" />
            </button>
          )}
        </div>

        {/* Navigation Links */}
        <nav aria-label="Main Navigation" className="flex-1 overflow-y-auto px-3 py-4 space-y-6">
          {NAV_GROUPS.map((group) => (
            <div key={group.label} className="space-y-1">
              {!isCollapsed && (
                <div className="px-2.5 pb-1 text-[11px] font-semibold uppercase tracking-wider text-slate-400 dark:text-slate-500">
                  {group.label}
                </div>
              )}
              {group.items.map((item) => {
                const Icon = item.icon;
                const active = activeRoute === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    data-nav-id={item.id}
                    title={isCollapsed ? item.label : undefined}
                    onClick={() => {
                      onNavigate(item.id);
                      if (isMobile) onCloseMobile();
                    }}
                    className={`flex w-full items-center gap-3 rounded-lg px-2.5 py-2 text-sm font-medium transition-colors ${
                      isCollapsed ? 'justify-center' : ''
                    } ${
                      active
                        ? 'bg-violet-600/10 text-violet-700 dark:bg-violet-500/15 dark:text-violet-300'
                        : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900 dark:text-slate-400 dark:hover:bg-white/[0.05] dark:hover:text-slate-100'
                    }`}
                  >
                    <Icon
                      className={`h-4 w-4 shrink-0 ${
                        active ? 'text-violet-600 dark:text-violet-400' : ''
                      }`}
                    />
                    {!isCollapsed && <span className="truncate">{item.label}</span>}
                  </button>
                );
              })}
            </div>
          ))}
        </nav>

        {/* Bottom Status + Collapse Control */}
        <div className="border-t border-slate-200 dark:border-white/[0.08] p-3 space-y-2">
          {!isCollapsed && (
            <div className="rounded-lg bg-slate-50 dark:bg-[#161A23] px-3 py-2.5 text-xs space-y-1">
              <div className="flex items-center justify-between text-slate-500 dark:text-slate-400">
                <span>Active Corpus</span>
                <span className="font-mono text-[11px] text-slate-700 dark:text-slate-300">
                  {datasetId}
                </span>
              </div>
              <div className="flex items-center justify-between text-slate-500 dark:text-slate-400">
                <span>Val Accuracy</span>
                <span className="font-mono font-semibold tabular-nums text-blue-600 dark:text-blue-400">
                  {trainingActive
                    ? 'Training...'
                    : testAccuracy !== null
                      ? `${(testAccuracy * 100).toFixed(1)}%`
                      : '--'}
                </span>
              </div>
            </div>
          )}

          {!isMobile && (
            <button
              type="button"
              onClick={onToggleCollapse}
              aria-label={isCollapsed ? 'Expand sidebar' : 'Collapse sidebar'}
              className={`flex w-full items-center gap-2 rounded-lg px-2.5 py-2 text-xs font-medium text-slate-500 hover:bg-slate-100 hover:text-slate-900 dark:text-slate-400 dark:hover:bg-white/[0.05] dark:hover:text-slate-200 transition-colors ${
                isCollapsed ? 'justify-center' : ''
              }`}
            >
              {isCollapsed ? (
                <ChevronRight className="h-4 w-4" />
              ) : (
                <>
                  <ChevronLeft className="h-4 w-4" />
                  <span>Collapse Sidebar</span>
                </>
              )}
            </button>
          )}
        </div>
      </div>
    );
  };

  return (
    <>
      {/* Desktop Sidebar */}
      <aside
        className={`hidden lg:block shrink-0 transition-all duration-200 ${
          collapsed ? 'w-[72px]' : 'w-[248px]'
        }`}
      >
        <div className="sticky top-0 h-screen">{renderNavContent(false)}</div>
      </aside>

      {/* Mobile Drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div
            className="fixed inset-0 bg-black/50 backdrop-blur-xs"
            onClick={onCloseMobile}
            aria-hidden="true"
          />
          <div className="relative z-10 w-[264px] max-w-[85vw] h-full">
            {renderNavContent(true)}
          </div>
        </div>
      )}
    </>
  );
}
