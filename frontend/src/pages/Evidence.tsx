import { useEffect, useRef, useState } from "react";
import { ArrowUpRight, X } from "lucide-react";
import type { ChatResponse } from "../api/client";

type Citation = ChatResponse["sources"][number];
export const basename = (path: string) => path.split(/[\\/]/).pop() || path;
export const thumbUrl = (path: string) => `/api/photos/thumb/${encodeURIComponent(basename(path))}`;

function termPattern(query: string) {
  const terms = [...new Set(query.trim().split(/\s+/).filter(Boolean))].slice(0, 12);
  if (!terms.length) return null;
  const escaped = terms.sort((a, b) => b.length - a.length).map(term => term.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  return new RegExp("(" + escaped.join("|") + ")", "iu");
}

export function HitText({ text, query, compact = false }: { text: string; query: string; compact?: boolean }) {
  const pattern = termPattern(query);
  let shown = text;
  if (compact && text.length > 144) {
    const offset = pattern?.exec(text)?.index ?? 0;
    const start = Math.min(Math.max(0, offset - 36), text.length - 144);
    shown = (start ? "…" : "") + text.slice(start, start + 144) + (start + 144 < text.length ? "…" : "");
  }
  if (!pattern) return <>{shown}</>;
  return <>{shown.split(pattern).map((part, i) => i % 2 ? <mark key={i}>{part}</mark> : part)}</>;
}

export function CitationBlock({ source, query }: { source: Citation; query?: string }) {
  const [open, setOpen] = useState(false);
  const available = Boolean(source.page_number && source.pdf_version);
  return <div className="citation">
    {available ? <button className="page-link" onClick={() => setOpen(true)}>第 {source.page_number} 页 <ArrowUpRight size={13}/></button>
      : <span className="locator">{source.page_or_segment.replace(/^seg\.(\d+)$/, "段落 $1")}</span>}
    <p>{query === undefined ? source.excerpt : <HitText text={source.match_excerpt || source.excerpt} query={query} compact={!source.match_excerpt}/>}</p>
    {open && <PageReader source={source} onClose={() => setOpen(false)}/>}
  </div>;
}

function PageReader({ source, onClose }: { source: Citation; onClose: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [image, setImage] = useState("");
  const [error, setError] = useState("");
  useEffect(() => {
    const element = dialog.current!;
    const trigger = document.activeElement as HTMLElement | null;
    element.showModal();
    const controller = new AbortController();
    let objectUrl = "";
    async function load() {
      const url = `/api/documents/${source.file_id}/pages/${source.page_number}?version=${encodeURIComponent(source.pdf_version!)}`;
      try {
        const response = await fetch(url, { signal: controller.signal });
        if (!response.ok) {
          const messages: Record<number, string> = {
            403: "来源已停用，请检查资料库来源",
            404: "原文件不可用，请检查文件位置",
            409: "文件版本已变化，请重新扫描并搜索",
            422: "引用页码无效，请重新扫描并搜索"
          };
          throw new Error(messages[response.status] ?? "无法读取原页");
        }
        const blob = await response.blob();
        if (controller.signal.aborted) return;
        objectUrl = URL.createObjectURL(blob);
        setImage(objectUrl);
      } catch (err) {
        if (!controller.signal.aborted) setError(err instanceof Error ? err.message : "无法读取原页");
      }
    }
    void load();
    return () => { controller.abort(); element.close(); trigger?.focus(); if (objectUrl) URL.revokeObjectURL(objectUrl); };
  }, [source.file_id, source.page_number, source.pdf_version]);
  return <dialog className="page-reader" ref={dialog} aria-label="原页预览" onCancel={e => { e.preventDefault(); onClose(); }}>
    <header><div><strong>{basename(source.windows_path)}</strong><span>第 {source.page_number} 页</span></div>
      <button aria-label="关闭原页" onClick={onClose} autoFocus><X size={19}/></button></header>
    {error ? <p role="alert">{error}</p> : image ? <img src={image} alt={`第 ${source.page_number} 页原文`}/> : <p role="status">正在读取原页…</p>}
    <footer>{source.excerpt}</footer>
  </dialog>;
}
