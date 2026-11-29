import { useEffect, useState } from "react";
import { Aperture, CircuitBoard, FolderOpen, ListChecks, Menu, MessageSquare, Search, Settings, Users, X } from "lucide-react";
import { ChatPage } from "./ChatPage";
import { JobsPage } from "./JobsPage";
import { LibraryPage } from "./LibraryPage";
import { ModelsPage } from "./ModelsPage";
import { PhotosPage } from "./PhotosPage";
import { PeoplePage } from "./PeoplePage";
import { SettingsPage } from "./SettingsPage";

const pages = [
  { id: "search", label: "搜索", icon: Search, component: PhotosPage },
  { id: "chat", label: "文档问答", icon: MessageSquare, component: ChatPage },
  { id: "library", label: "资料库", icon: FolderOpen, component: LibraryPage },
  { id: "people", label: "人物", icon: Users, component: PeoplePage },
  { id: "jobs", label: "处理任务", icon: ListChecks, component: JobsPage },
  { id: "models", label: "模型", icon: CircuitBoard, component: ModelsPage },
  { id: "settings", label: "设置", icon: Settings, component: SettingsPage }
];

function locationPage() {
  return pages.find(item => item.id === window.location.hash.slice(1)) ?? pages[0];
}

export function App() {
  const [page, setPage] = useState(locationPage);
  const [menu, setMenu] = useState(false);
  useEffect(() => {
    const update = () => { setPage(locationPage()); setMenu(false); };
    window.addEventListener("hashchange", update);
    return () => window.removeEventListener("hashchange", update);
  }, []);
  const ActivePage = page.component;
  return <div className="app-shell">
    <a className="skip-link" href="#content" onClick={event => { event.preventDefault(); document.getElementById("content")?.focus(); }}>跳到内容</a>
    <header className="masthead"><div className="nav-shell">
      <a className="brand" href="#search" onClick={() => setMenu(false)}><Aperture aria-hidden="true" /><span>Lentica</span></a>
      <button className="menu-toggle" aria-label="导航菜单" aria-expanded={menu} aria-controls="workspace-nav" onClick={() => setMenu(!menu)}>{menu ? <X/> : <Menu/>}</button>
      <nav id="workspace-nav" aria-label="工作区导航" className={menu ? "expanded" : ""}>
        {pages.map(({ id, label, icon: Icon }) => <a key={id} href={`#${id}`} aria-current={page.id === id ? "page" : undefined}
          onClick={() => setMenu(false)} className={`nav-item${page.id === id ? " active" : ""}`}><Icon size={18}/>{label}</a>)}
      </nav>
    </div></header>
    <main className="main-panel" id="content" tabIndex={-1}><ActivePage /></main>
  </div>;
}
