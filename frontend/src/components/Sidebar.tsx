import { NavLink, useLocation } from "react-router-dom";
import { MessageSquare, Database, LayoutGrid, Diamond } from "lucide-react";

export function Sidebar() {
  const { pathname } = useLocation();
  const isWorkspace =
    pathname.startsWith("/workspace") ||
    pathname.startsWith("/retrieval") ||
    pathname.startsWith("/evaluation") ||
    pathname.startsWith("/observability");

  const navCls = (active: boolean) =>
    `flex h-9 w-9 sm:h-10 sm:w-10 items-center justify-center rounded-full transition-all ${
      active
        ? "bg-[#169bd1] text-white shadow-[0_0_18px_#169bd144]"
        : "text-[#9aaec0] hover:bg-[#1a3042] hover:text-white"
    }`;

  return (
    <aside className="fixed inset-y-1.5 left-1.5 sm:inset-y-3.5 sm:left-3.5 z-20 flex w-12 sm:w-[66px] flex-col items-center rounded-l-2xl sm:rounded-l-[28px] bg-gradient-to-b from-[#0d0e12] via-[#0d0e12] to-[#102c37] py-4 sm:py-5 border-r border-[#253544]/60">
      <NavLink
        to="/"
        title="VeriRag Home"
        className="mb-6 sm:mb-8 flex h-8 w-8 sm:h-9 sm:w-9 items-center justify-center rounded-xl text-[#39b9ed] hover:bg-[#152a3b]"
      >
        <Diamond className="h-5 w-5" />
      </NavLink>

      <nav className="flex flex-col items-center gap-3" aria-label="Primary Navigation">
        <NavLink to="/chat" title="Chat" className={({ isActive }) => navCls(isActive)}>
          <MessageSquare className="h-4 w-4" />
        </NavLink>
        <NavLink to="/library" title="Library" className={({ isActive }) => navCls(isActive)}>
          <Database className="h-4 w-4" />
        </NavLink>
        <NavLink to="/workspace" title="Workspace" className={() => navCls(isWorkspace)}>
          <LayoutGrid className="h-4 w-4" />
        </NavLink>
      </nav>
    </aside>
  );
}
