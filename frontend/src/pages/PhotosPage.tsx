import { FormEvent, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ArrowRight, Camera, FileText, FolderOpen, LayoutGrid, List, Monitor, Search, SlidersHorizontal } from "lucide-react";
import { api, AssetSearchResponse, FileInfo } from "../api/client";
import { basename, CitationBlock, HitText, thumbUrl } from "./Evidence";

type Mode = "smoke" | "gpu";
type Scope = "all" | "photo" | "screenshot" | "document";
const scopes = [
  { id: "all", name: "全部", icon: LayoutGrid },
  { id: "photo", name: "照片", icon: Camera },
  { id: "screenshot", name: "截图", icon: Monitor },
  { id: "document", name: "文档", icon: FileText }
] as const;
type Search = { text: string; scope: Scope; mode: Mode };

export function PhotosPage() {
  const queryClient = useQueryClient();
  const [modeChoice, setMode] = useState<Mode | null>(null);
  const [query, setQuery] = useState("");
  const [scope, setScope] = useState<Scope>("all");
  const [submitted, setSubmitted] = useState<Search | null>(null);
  const [grid, setGrid] = useState(false);
  const runtime = useQuery({ queryKey: ["queue-status"], queryFn: api.queueStatus, retry: false });
  const mode = modeChoice ?? (runtime.data?.settings.worker_mode === "gpu" ? "gpu" : "smoke");
  const recent = useQuery({ queryKey: ["recent-files"], queryFn: api.recentFiles, enabled: !submitted });
  const search = useQuery({
    queryKey: ["search-assets", submitted], enabled: Boolean(submitted), retry: false,
    queryFn: () => {
      const request = submitted!;
      return api.searchAssets(request.text, request.scope === "all" ? ["photo","screenshot","document"] : [request.scope], request.mode === "gpu" ? "hybrid" : "hash");
    }
  });
  const indexMutation = useMutation({
    mutationFn: () =>
      api.indexNextPhotoBatch(
        mode === "gpu"
          ? {
              limit: 100,
              max_indexed: 10,
              probe_limit: 1000,
              captioner_kind: "qwen-vl",
              vision_backend: "vllm",
              vision_timeout_seconds: 180,
              vision_fallback: "basic",
              embedder_kind: "clip",
              text_embedder_kind: "bge",
              device: "cuda",
              embedding_device: "cpu",
              unindexed_only: true
            }
          : { limit: 100, max_indexed: 5, probe_limit: 1000, captioner_kind: "basic", embedder_kind: "hash", device: "cpu", unindexed_only: true }
      ),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ["tasks"] })
  });
  function run(text: string, nextScope = scope, nextMode = mode) {
    const trimmed = text.trim();
    if (!trimmed) return;
    const next = { text: trimmed, scope: nextScope, mode: nextMode };
    if (submitted?.text === trimmed && submitted.scope === nextScope && submitted.mode === nextMode) {
      void search.refetch();
    } else setSubmitted(next);
  }
  function submit(event: FormEvent) { event.preventDefault(); run(query); }
  function changeScope(next: Scope) {
    setScope(next);
    if (submitted) run(submitted.text, next);
  }
  const hits = search.data?.results;
  return <section className="page search-page">
    <header className="page-header"><div><h1>搜索资料库</h1></div>
      <details className="options"><summary><SlidersHorizontal size={16}/> 搜索设置</summary><div className="option-panel">
        <label>照片检索模式<select value={mode} onChange={e => {
          const next = e.target.value as Mode; setMode(next); if (submitted) run(submitted.text, scope, next);
        }}><option value="gpu">语义模型 · CLIP / BGE</option><option value="smoke">基础索引 · Hash</option></select></label>
        <button onClick={() => indexMutation.mutate()} disabled={indexMutation.isPending}>索引下一批照片</button>
        {indexMutation.data && <small role="status">{indexMutation.data.message}</small>}
        {indexMutation.error && <small role="alert">{indexMutation.error.message}</small>}
      </div></details></header>
    <form className="search-form" onSubmit={submit} role="search">
      <Search aria-hidden="true" size={23}/><input aria-label="搜索内容" type="search" value={query} onChange={e => setQuery(e.target.value)} placeholder="输入关键词、文件名或图片描述"/>
      <button type="submit" disabled={!query.trim()}>搜索 <ArrowRight size={16}/></button>
    </form>
    <div className="scope-strip" role="group" aria-label="检索范围">{scopes.map(({id,name,icon: Icon}) =>
      <button key={id} type="button" aria-pressed={scope === id} onClick={() => changeScope(id)}><Icon size={15}/>{name}</button>)}</div>
    {submitted ? <section aria-label="搜索结果" aria-busy={search.isFetching}>
      <div className="section-heading"><div><h2>搜索结果</h2><span>“{submitted.text}”{hits ? ` · ${hits.length} 个文件` : ""}</span></div>
        <div className="view-switch"><button aria-label="列表视图" aria-pressed={!grid} onClick={() => setGrid(false)}><List size={17}/></button><button aria-label="网格视图" aria-pressed={grid} onClick={() => setGrid(true)}><LayoutGrid size={16}/></button></div></div>
      {search.isFetching && <p className="feedback" role="status">搜索中…</p>}
      {search.isError ? <div className="error" role="alert">搜索失败：{search.error.message} <button onClick={() => void search.refetch()}>重试</button></div> :
        hits?.length ? <div className={grid ? "hits grid" : "hits"}>{hits.map(hit => <Result key={hit.file_id} hit={hit} query={submitted.text}/>)}</div> :
        hits && <div className="feedback"><Search/><h3>没有匹配当前范围的结果</h3><p>可以缩短关键词{scope !== "all" && "，或扩大检索范围"}。</p>{scope !== "all" && <button onClick={() => changeScope("all")}>搜索全部范围</button>}</div>}
      <button className="text-button" onClick={() => { setQuery(""); setSubmitted(null); setScope("all"); }}>返回最近索引</button>
    </section> : <section aria-label="最近索引">
      <div className="section-heading"><h2>最近索引</h2><a href="#library">管理资料库 <ArrowRight size={14}/></a></div>
      {recent.isLoading ? <p className="feedback" role="status">正在读取资料库…</p> : recent.isError ? <p className="error" role="alert">无法读取索引 <button onClick={() => void recent.refetch()}>重试</button></p> :
        recent.data?.length ? <RecentFiles files={recent.data} select={name => {
          setScope("all"); setQuery(name); run(name, "all");
        }}/> : <div className="feedback"><FolderOpen size={32}/><h3>资料库暂无索引</h3><p>先索引照片或扫描文档，再搜索文件内容。</p><a href="#library">打开资料库 <ArrowRight size={15}/></a></div>}
    </section>}
  </section>;
}

function RecentFiles({ files, select }: { files: FileInfo[]; select: (name: string) => void }) {
  const previews = files.filter(file => file.thumb_path);
  const otherFiles = files.filter(file => !file.thumb_path);
  return <>
    {previews.length > 0 && <div className="recent-gallery">{previews.map(file => {
      const name = basename(file.windows_path);
      return <button className="recent-photo" key={file.id} aria-label={`按文件名搜索 ${name}`} onClick={() => select(name)}>
        <img className="recent-preview" src={thumbUrl(file.thumb_path!)} alt=""/>
        <strong>{name}</strong>
      </button>;
    })}</div>}
    {otherFiles.length > 0 && <div className="recent-list">{otherFiles.map(file => {
      const name = basename(file.windows_path);
      return <button key={file.id} aria-label={`按文件名搜索 ${name}`} onClick={() => select(name)}>
        <FileText size={18}/><strong>{name}</strong><small>{file.file_type.toUpperCase()}</small>
        <ArrowRight size={15}/>
      </button>;
    })}</div>}
  </>;
}

function Result({ hit, query }: { hit: AssetSearchResponse["results"][number]; query: string }) {
  const photo = hit.photo;
  const name = photo?.file_name ?? basename(hit.documents[0]?.windows_path || `文档 ${hit.file_id}`);
  const label = scopes.find(s => s.id === hit.asset_type)?.name ?? "文档";
  const caption = photo?.caption === `Local image file named ${name}. Vision captioning model is not loaded.`
    ? "" : photo?.caption;
  return <article className="result-card">
    <div className="result-body">
      <div className="hit-heading"><h3><HitText text={name} query={query}/></h3>
        <span className="kind">{label}{photo?.exif_taken_at && ` · ${photo.exif_taken_at.slice(0,10)}`}</span></div>
      {photo ? <div className="image-evidence">
        {caption && <p><HitText text={caption} query={query} compact/></p>}
        {photo.ocr_text && <p><span className="locator">图中文字</span> <HitText text={photo.ocr_text} query={query} compact/></p>}
      </div> : hit.documents.map(s => <CitationBlock key={s.chunk_id} source={s} query={query}/>)}
      <details className="result-details"><summary>匹配详情</summary><p>{photo?.match_reason}</p>
        <p>排名 {hit.rank} · RRF {hit.score?.toFixed(4)}</p>
        {photo && <p>视觉 {photo.image_score.toFixed(3)} · 文本 {photo.text_score.toFixed(3)} · 元数据 {photo.metadata_score.toFixed(3)}</p>}
        {photo?.ocr_text && <p>{photo.ocr_text}</p>}
        {caption && <p>{caption}</p>}
        {photo?.dense_caption && <p>{photo.dense_caption}</p>}
        {photo && <p>{[...new Set([...photo.tags, ...photo.matched_terms])].join(" · ")}</p>}
        <code>{photo?.windows_path ?? hit.documents[0]?.windows_path}</code></details>
    </div>
    {photo?.thumb_path && <img className="result-cover" alt={name} src={thumbUrl(photo.thumb_path)} loading="lazy"/>}
  </article>;
}
