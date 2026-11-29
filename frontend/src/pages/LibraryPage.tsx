import { FormEvent, useEffect, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { RefreshCw } from "lucide-react";
import { basename } from "./Evidence";
import { api, photoBatchSettings } from "../api/client";

export function LibraryPage() {
  const queryClient = useQueryClient();
  const sources = useQuery({ queryKey: ["sources"], queryFn: api.sources });
  const files = useQuery({ queryKey: ["files"], queryFn: api.files });
  const [kind, setKind] = useState<"documents" | "images">("documents");
  const [path, setPath] = useState("");
  const [adding, setAdding] = useState(false);
  const [notice, setNotice] = useState("");
  const queue = useQuery({ queryKey: ["queue-status"], queryFn: api.queueStatus });
  async function refreshSources() {
    await Promise.all(["sources", "files", "recent-files", "search-assets", "settings"].map(key =>
      queryClient.invalidateQueries({ queryKey: [key] })));
  }
  const register = useMutation({ mutationFn: api.registerSource, onSuccess: async () => {
    await refreshSources();
    setNotice("目录已登记，可在下方切换来源。"); setPath(""); setAdding(false);
  }});
  const activate = useMutation({ mutationFn: api.activateSource, onSuccess: async () => {
    await refreshSources(); setNotice("已切换来源。");
  }});
  const photos = useMutation({
    mutationFn: () => api.indexNextPhotoBatch(photoBatchSettings(queue.data!.settings)),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ["tasks"] })
  });
  const taskId = photos.data?.task?.id;
  const progress = useQuery({
    queryKey: ["library-photo-task", taskId], enabled: taskId != null,
    queryFn: () => api.task(taskId!), retry: false,
    refetchInterval: query => ["queued", "running"].includes(query.state.data?.state ?? "") ? 1500 : false
  });
  const state = progress.data?.state;
  useEffect(() => {
    if (!["succeeded", "failed", "cancelled"].includes(state ?? "")) return;
    for (const key of ["sources", "files", "search-assets", "recent-files"]) {
      void queryClient.invalidateQueries({ queryKey: [key] });
    }
  }, [queryClient, state, taskId]);
  const photoStatus = state === "succeeded" ? "图片索引任务已完成"
    : state === "failed" ? `图片索引失败 · ${progress.data?.error || "请查看任务"}`
    : state === "cancelled" ? "图片任务已取消"
    : state === "running" ? "正在索引图片…" : "图片索引已入队";
  function submitDirectory(event: FormEvent) {
    event.preventDefault();
    if (path.trim()) register.mutate({ kind, root_path: path.trim() });
  }
  const enabledKinds = (sources.data ?? []).filter(source => source.enabled).map(source => source.kind);
  const scan = useMutation({
    mutationFn: api.scan,
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["sources"] });
      queryClient.invalidateQueries({ queryKey: ["files"] });
      queryClient.invalidateQueries({ queryKey: ["recent-files"] });
      queryClient.invalidateQueries({ queryKey: ["search-assets"] });
    }
  });

  return (
    <section className="page">
      <header className="page-header">
        <div>
          <h1>资料库</h1>
        </div>
        <div className="button-row"><button onClick={() => { setAdding(!adding); setNotice(""); register.reset(); }} aria-expanded={adding}>添加来源目录</button>
        <button className="secondary-button" onClick={() => scan.mutate()} disabled={scan.isPending}>
          <RefreshCw size={18} />
          <span>{scan.isPending ? "扫描中…" : "扫描文档"}</span>
        </button>
        <button className="secondary-button" disabled={!queue.data || !!queue.error || photos.isPending} onClick={() => photos.mutate()}>索引图片</button></div>
      </header>
      {adding && <form className="source-form" onSubmit={submitDirectory}>
        <label>来源类型<select value={kind} onChange={e => setKind(e.target.value as typeof kind)}>
          <option value="documents">文档</option><option value="images">图片</option></select></label>
        <label>本机目录<input autoFocus required value={path} onChange={e => setPath(e.target.value)}
          placeholder="输入后端所在电脑的绝对路径"/></label>
        <button disabled={!path.trim() || register.isPending}>登记目录</button>
      </form>}
      {notice && <p role="status" className="status-line">{notice}</p>}
      {(register.error || activate.error || photos.error || progress.error || queue.error) && <p className="error" role="alert">{(register.error || activate.error || photos.error || progress.error || queue.error)?.message}</p>}
      {photos.data && <p role="status" className="status-line">{photos.data.queued ? photoStatus : "本批没有待索引图片，或已有任务运行"} · <a href="#jobs">查看任务</a></p>}
      {scan.data ? (
        <div className="status-line" role="status">
          {scan.data.status === "failed" ? "扫描失败" : "扫描完成"} · 已索引 {scan.data.indexed_files} · 跳过 {scan.data.skipped_files} · 失败 {scan.data.failed_files}
          {scan.data.error && <p>{scan.data.error}</p>}
        </div>
      ) : null}
      {scan.error ? <div className="error">{scan.error.message}</div> : null}
      {sources.error && <p role="alert" className="error">{sources.error.message}</p>}
      {files.error && <p role="alert" className="error">{files.error.message}</p>}
      <h2>资料来源</h2>
      {sources.isLoading && <p role="status">正在读取来源…</p>}
      {sources.data?.length === 0 && <p className="empty-state">暂无资料来源</p>}
      <div className="source-list">{sources.data?.map(source =>
        <div className="directory-row" key={source.id}>
          <details className="source-row"><summary>
            <strong>{basename(source.root_path)}</strong>
            <span>{source.kind === "images" ? "图片" : "文档"} · {source.enabled ? "使用中" : "备用"}</span>
          </summary><dl className="ledger">
            <div><dt>所在目录</dt><dd><code>{source.root_path}</code></dd></div>
            <div><dt>文件数</dt><dd>{source.file_count}</dd></div>
            <div><dt>上次扫描</dt><dd>{source.last_scan_at ? new Date(source.last_scan_at).toLocaleString() : "尚未扫描"}</dd></div>
          </dl></details>
          {(!source.enabled || enabledKinds.filter(kind => kind === source.kind).length > 1) && <button className="secondary-button" disabled={activate.isPending}
            aria-label={`使用此目录 ${source.root_path}`} onClick={() => { setNotice(""); photos.reset(); scan.reset(); activate.mutate(source.id); }}>{source.enabled ? "仅使用此目录" : "使用此目录"}</button>}
        </div>)}</div>
      <h2>文件索引</h2>
      {files.isLoading && <p role="status">正在读取索引…</p>}
      {files.data?.length === 0 && <p className="empty-state">暂无文件索引</p>}
      <div className="source-list">{files.data?.map(file =>
        <details className="source-row" key={file.id}><summary>
          <strong>{basename(file.windows_path)}</strong>
          <span>{file.ingestion_status === "indexed" ? "已索引" : file.ingestion_status}</span>
        </summary><dl className="ledger">
          {file.title && <div><dt>标题</dt><dd>{file.title}</dd></div>}
          <div><dt>格式</dt><dd>{file.file_type.toUpperCase()}</dd></div>
          <div><dt>片段</dt><dd>{file.chunk_count}</dd></div>
          <div><dt>文件位置</dt><dd><code>{file.windows_path}</code></dd></div>
          {file.error && <div><dt>错误</dt><dd>{file.error}</dd></div>}
        </dl></details>)}</div>
    </section>
  );
}
