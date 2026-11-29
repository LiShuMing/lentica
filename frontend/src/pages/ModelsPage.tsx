import { useQuery } from "@tanstack/react-query";
import { api } from "../api/client";

const labels: Record<string, string> = {
  chat: "文档问答", embedding_text: "文本向量", embedding_image: "图像向量",
  vision_caption: "图像描述", disabled: "已停用", ready: "就绪",
  dependency_missing: "缺少依赖", path_missing: "路径缺失"
};

export function ModelsPage() {
  const models = useQuery({ queryKey: ["models"], queryFn: api.models, retry: false });
  return <section className="page reading-page">
    <header className="page-header"><h1>模型</h1><a href="#jobs">查看处理任务</a></header>
    {models.isLoading && <p role="status">正在读取模型…</p>}
    {models.error && <p role="alert" className="error">{models.error.message}</p>}
    {models.data?.length === 0 && <p className="empty-state">暂无模型配置</p>}
    <div className="model-list">{models.data?.map(model =>
      <details className="model-row" key={model.id}>
        <summary><span><strong>{model.id}</strong><small>{labels[model.role] ?? model.role}</small></span>
          <span className="model-state">{labels[model.status] ?? model.status}</span></summary>
        <dl className="ledger">
          <div><dt>运行方式</dt><dd>{model.runtime_type} · {model.enabled ? "已启用" : "已停用"}</dd></div>
          <div><dt>设备</dt><dd>{[model.device, model.dtype].filter(Boolean).join(" · ") || "—"}</dd></div>
          {model.model_path && <div><dt>模型位置</dt><dd><code>{model.model_path}</code></dd></div>}
          {Object.entries(model.capabilities).map(([name, enabled]) => <div key={name}><dt>{name}</dt><dd>{enabled ? "支持" : "不支持"}</dd></div>)}
        </dl>
        {model.notes && <p>{model.notes}</p>}
      </details>)}</div>
  </section>;
}
