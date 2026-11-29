import { useQuery } from "@tanstack/react-query";
import { api } from "../api/client";

export function SettingsPage() {
  const settings = useQuery({ queryKey: ["settings"], queryFn: api.settings });
  const data = settings.data;
  return <section className="page reading-page">
    <header className="page-header"><h1>设置</h1><a href="#library">管理当前来源</a></header>
    {settings.isLoading && <p role="status">正在读取设置…</p>}
    {settings.error && <p className="error" role="alert">无法读取设置 · {settings.error.message}</p>}
    {data && <>
      <h2>资料位置</h2>
      <dl className="ledger">
        {[
          {name: "默认文档目录", path: data.documents_source, exists: data.documents_source_exists},
          {name: "默认图片目录", path: data.photos_source, exists: data.photos_source_exists},
          {name: "索引数据库", path: data.database_path, exists: undefined}
        ].map(({name, path, exists}) => <div key={name}>
          <dt>{name}</dt>
          <dd><details><summary>{path.split(/[\\/]/).filter(Boolean).pop() || path}</summary><code>{path}</code></details>
            {exists === false && <span className="error-inline">目录缺失</span>}</dd>
        </div>)}
      </dl>
      <h2>运行环境</h2>
      <dl className="ledger">
        <div><dt>运行模式</dt><dd>{data.runtime_mode === "local_only" ? "仅本机" : data.runtime_mode}</dd></div>
        <div><dt>外部 API</dt><dd>{data.external_api_enabled ? "已启用" : "已关闭"}</dd></div>
      </dl>
      <details className="fold"><summary>环境配置</summary><dl className="ledger">
        <div><dt>项目 .env</dt><dd>{data.env_file_present ? "已检测到" : "未检测到"}</dd></div>
        <div><dt>旧版 LLM 配置</dt><dd>{data.legacy_llm_env_present ? "已检测到，已忽略" : "未检测到"}</dd></div>
      </dl></details>
    </>}
  </section>;
}
