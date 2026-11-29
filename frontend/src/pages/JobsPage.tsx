import { useEffect, useMemo, useRef, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { FileText, Play, RotateCcw, X } from "lucide-react";
import { api, photoBatchSettings, TaskInfo } from "../api/client";

export function JobsPage() {
  const queryClient = useQueryClient();
  const previousStates = useRef<Map<number, string>>(new Map());
  const latestTasksUpdatedAt = useRef<number>(0);
  const [changedIds, setChangedIds] = useState<Set<number>>(new Set());
  const tasks = useQuery({ queryKey: ["tasks"], queryFn: api.tasks, refetchInterval: 2500 });
  const queue = useQuery({ queryKey: ["queue-status"], queryFn: api.queueStatus, refetchInterval: 2500 });
  const vision = useQuery({ queryKey: ["vision-status"], queryFn: api.visionStatus, refetchInterval: 5000 });
  const refreshTasks = () => queryClient.invalidateQueries({ queryKey: ["tasks"] });
  const refreshQueue = () => queryClient.invalidateQueries({ queryKey: ["queue-status"] });
  const updateQueue = useMutation({
    mutationFn: api.updateQueueSettings,
    onSuccess: () => {
      refreshQueue();
      refreshTasks();
    }
  });
  const enqueueNext = useMutation({
    mutationFn: () => api.indexNextPhotoBatch(photoBatchSettings(queue.data!.settings)),
    onSuccess: refreshTasks
  });
  const enqueueDocs = useMutation({ mutationFn: api.indexDocuments, onSuccess: refreshTasks });
  const cancelTask = useMutation({ mutationFn: api.cancelTask, onSuccess: refreshTasks });
  const retryTask = useMutation({ mutationFn: api.retryTask, onSuccess: refreshTasks });
  const taskRows = useMemo(() => tasks.data ?? [], [tasks.data]);
  const tasksUpdatedAt = tasks.dataUpdatedAt ?? 0;

  useEffect(() => {
    if (tasksUpdatedAt > 0 && tasksUpdatedAt < latestTasksUpdatedAt.current) {
      return;
    }
    if (tasksUpdatedAt > 0) {
      latestTasksUpdatedAt.current = tasksUpdatedAt;
    }
    const nextChanged = new Set<number>();
    const activeIds = new Set<number>();
    for (const task of taskRows) {
      activeIds.add(task.id);
      const previous = previousStates.current.get(task.id);
      if (previous && previous !== task.state) {
        nextChanged.add(task.id);
      }
      previousStates.current.set(task.id, task.state);
    }
    for (const trackedId of Array.from(previousStates.current.keys())) {
      if (!activeIds.has(trackedId)) {
        previousStates.current.delete(trackedId);
      }
    }
    if (nextChanged.size > 0) {
      setChangedIds(nextChanged);
      const timer = window.setTimeout(() => setChangedIds(new Set()), 2200);
      return () => window.clearTimeout(timer);
    }
  }, [taskRows, tasksUpdatedAt]);

  const degradedRuns = taskRows.filter((task) => isDegradedRun(task)).length;
  const isDegraded =
    (vision.data != null && !vision.data.healthy) ||
    degradedRuns > 0 ||
    Boolean(queue.data?.last_error);

  return (
    <section className="page">
      <header className="page-header">
        <div>
          <h1>处理任务</h1>
        </div>
        <div className="button-row">
          <button onClick={() => enqueueNext.mutate()} disabled={enqueueNext.isPending || !queue.data || Boolean(queue.error)}>
            <Play size={18} />
            <span>索引照片</span>
          </button>
          <button onClick={() => enqueueDocs.mutate()} disabled={enqueueDocs.isPending}>
            <FileText size={18} />
            <span>索引文档</span>
          </button>
        </div>
      </header>
      {queue.error ? (
        <div className="error" role="alert">
          无法读取队列配置 · {formatError(queue.error)}
        </div>
      ) : null}
      {tasks.error ? (
        <div className="error" role="alert">
          无法读取任务 · {formatError(tasks.error)}
        </div>
      ) : null}
      {vision.error ? (
        <div className="error" role="alert">
          无法读取视觉服务状态 · {formatError(vision.error)}
        </div>
      ) : null}
      {updateQueue.error ? (
        <div className="error" role="alert">
          队列设置更新失败 · {formatError(updateQueue.error)}
        </div>
      ) : null}
      {cancelTask.error ? (
        <div className="error" role="alert">
          取消任务失败 · {formatError(cancelTask.error)}
        </div>
      ) : null}
      {retryTask.error ? (
        <div className="error" role="alert">
          重试失败 · {formatError(retryTask.error)}
        </div>
      ) : null}
      {isDegraded ? (
        <div className="status-line" role="status">
          部分处理已降级
          {vision.data && !vision.data.healthy ? " · 视觉服务不可用" : ""}
          {degradedRuns > 0 ? ` ${degradedRuns} 次运行已回退` : ""}
          {queue.data?.last_error ? ` · 队列错误 ${queue.data.last_error}` : ""}
        </div>
      ) : null}
      {queue.isLoading && !queue.data ? <div className="status-line">正在读取队列…</div> : null}
      {queue.data ? (
        <details className="fold queue-panel"><summary>队列设置与运行指标</summary>
          <div className="setting-row compact">
            <span>自动队列</span>
            <label className="switch-row">
              <input
                type="checkbox"
                checked={queue.data.settings.enabled}
                disabled={updateQueue.isPending}
                onChange={(event) => updateQueue.mutate({ enabled: event.target.checked })}
              />
              <strong>{queue.data.settings.enabled ? "开启" : "关闭"}</strong>
            </label>
          </div>
          <div className="setting-row compact">
            <span>自动入队</span>
            <div className="button-row">
              <label className="switch-row">
                <input
                  type="checkbox"
                  checked={queue.data.settings.auto_enqueue_photos}
                  disabled={updateQueue.isPending}
                  onChange={(event) => updateQueue.mutate({ auto_enqueue_photos: event.target.checked })}
                />
                <strong>照片</strong>
              </label>
              <label className="switch-row">
                <input
                  type="checkbox"
                  checked={queue.data.settings.auto_enqueue_documents}
                  disabled={updateQueue.isPending}
                  onChange={(event) => updateQueue.mutate({ auto_enqueue_documents: event.target.checked })}
                />
                <strong>文档</strong>
              </label>
            </div>
          </div>
          <div className="setting-row compact">
            <span>模式与并发数</span>
            <div className="button-row">
              <select
                aria-label="处理模式"
                value={queue.data.settings.worker_mode}
                disabled={updateQueue.isPending}
                onChange={(event) => updateQueue.mutate({ worker_mode: event.target.value })}
              >
                <option value="gpu">GPU · Qwen-VL + CLIP</option>
                <option value="smoke">基础 · Hash</option>
              </select>
              <label className="switch-row">
                <input
                  type="checkbox"
                  checked={queue.data.settings.auto_adjust_concurrency}
                  disabled={updateQueue.isPending}
                  onChange={(event) => updateQueue.mutate({ auto_adjust_concurrency: event.target.checked })}
                />
                <strong>自动调节</strong>
              </label>
              <input
                className="number-input"
                type="number"
                min={0}
                max={4}
                aria-label="并发上限"
                value={queue.data.settings.max_concurrency}
                disabled={updateQueue.isPending}
                onChange={(event) => updateQueue.mutate({ max_concurrency: Number(event.target.value) })}
              />
            </div>
          </div>
          <div className="setting-row compact">
            <span>视觉服务</span>
            <div className="button-row">
              <select
                aria-label="视觉后端"
                value={queue.data.settings.vision_backend}
                disabled={updateQueue.isPending}
                onChange={(event) => updateQueue.mutate({ vision_backend: event.target.value })}
              >
                <option value="vllm">vLLM</option>
                <option value="transformers">Transformers</option>
                <option value="basic">基础元数据</option>
              </select>
              <select
                aria-label="回退方式"
                value={queue.data.settings.vision_fallback}
                disabled={updateQueue.isPending}
                onChange={(event) => updateQueue.mutate({ vision_fallback: event.target.value })}
              >
                <option value="transformers">回退至 Transformers</option>
                <option value="basic">回退至基础模式</option>
                <option value="none">禁用回退</option>
              </select>
              <input
                className="endpoint-input"
                aria-label="视觉服务地址"
                value={queue.data.settings.vision_endpoint}
                disabled={updateQueue.isPending}
                onChange={(event) => updateQueue.mutate({ vision_endpoint: event.target.value })}
              />
            </div>
          </div>
          <div className="queue-metrics">
            <span>计划进程 {queue.data.desired_concurrency}</span>
            <span>运行进程 {queue.data.workers.length}</span>
            <span>
              GPU · {queue.data.gpu.available ? "可用" : "不可用"}
              {"memory_free_mb" in queue.data.gpu ? ` · 可用显存 ${queue.data.gpu.memory_free_mb} MB` : ""}
              {"utilization_percent" in queue.data.gpu ? ` · 利用率 ${queue.data.gpu.utilization_percent}%` : ""}
            </span>
          </div>
          {vision.data ? (
            <div className="queue-metrics">
              <span>视觉后端 · {vision.data.backend}</span>
              <span>{vision.data.healthy ? "正常" : "不可用"}</span>
              <span>{vision.data.model}</span>
              {vision.data.error ? <span className="error-inline">{vision.data.error}</span> : null}
            </div>
          ) : null}
          <div className="queue-summary">
            <QueueSummary title="照片" counts={queue.data.task_summary.index_photos} />
            <QueueSummary title="文档" counts={queue.data.task_summary.index_documents} />
            <QueueSummary title="人脸" counts={queue.data.task_summary.index_faces} />
          </div>
          {queue.data.last_error ? <div className="error-inline">{queue.data.last_error}</div> : null}
        </details>
      ) : null}
      {enqueueNext.data ? <div className="status-line">{enqueueNext.data.message}</div> : null}
      {enqueueNext.error ? <div className="error">{formatError(enqueueNext.error)}</div> : null}
      {enqueueDocs.error ? <div className="error">{formatError(enqueueDocs.error)}</div> : null}
      {tasks.isLoading && !tasks.data ? <div className="status-line">正在读取任务…</div> : null}
      {!tasks.isLoading && !tasks.error && taskRows.length === 0 ? (
        <div className="status-line">暂无任务记录</div>
      ) : null}
      {taskRows.length > 0 && <section aria-label="任务记录" className="task-list">{taskRows.map(task =>
        <article key={task.id} className={changedIds.has(task.id) ? "task-row state-changed" : "task-row"}>
          <div className="task-heading"><strong>{stageLabel[task.pipeline_stage] ?? task.pipeline_stage} <small>#{task.id}</small></strong>
            <span className={`state-pill ${task.state}`}>{stateLabel[task.state] ?? task.state}</span>
            {isDegradedRun(task) && <span className="error-inline">已回退</span>}
            {task.state === "queued" && <button className="text-button" disabled={cancelTask.isPending} onClick={() => cancelTask.mutate(task.id)}><X size={15}/>取消</button>}
            {["failed", "cancelled"].includes(task.state) && <button className="text-button" disabled={retryTask.isPending} onClick={() => retryTask.mutate(task.id)}><RotateCcw size={15}/>重试</button>}
          </div>
          {task.error && <p className="error-inline">{task.error}</p>}
          <details className="result-details"><summary>运行详情</summary>
            <dl className="ledger">
              <div><dt>开始 / 结束</dt><dd>{formatDate(task.latest_run?.started_at)} / {formatDate(task.latest_run?.finished_at)}</dd></div>
              <div><dt>耗时 / 吞吐量</dt><dd>{formatDuration(task.latest_run?.duration_seconds)} / {formatThroughput(task)}</dd></div>
              <div><dt>处理量</dt><dd>{formatLoad(task)}</dd></div>
              <div><dt>尝试次数</dt><dd>{task.attempt_count}</dd></div>
              <div><dt>执行进程</dt><dd>{task.worker_id ?? "—"}</dd></div>
            </dl>
            <pre>{JSON.stringify(task.latest_run?.stats ?? task.payload, null, 2)}</pre>
          </details>
        </article>)}</section>}
    </section>
  );
}

const stageLabel: Record<string, string> = {
  index_photos: "照片索引", index_documents: "文档索引", index_faces: "人脸索引", refresh_person_vectors: "人物向量更新"
};
const stateLabel: Record<string, string> = {
  queued: "排队中", running: "运行中", succeeded: "已完成", failed: "失败", cancelled: "已取消"
};

function formatError(error: unknown): string {
  if (error instanceof Error) return error.message;
  return String(error ?? "Unknown error");
}

function isDegradedRun(task: TaskInfo): boolean {
  const load = task.latest_run?.computational_load ?? {};
  const stats = task.latest_run?.stats ?? {};
  return Boolean(load.degraded || stats.degraded || Number(load.vision_fallbacks ?? stats.vision_fallbacks ?? 0) > 0);
}

function QueueSummary({ title, counts }: { title: string; counts?: Record<string, number> }) {
  const safeCounts = counts ?? {};
  return (
    <div className="queue-summary-item">
      <strong>{title}</strong>
      <span>排队 {safeCounts.queued ?? 0}</span>
      <span>运行 {safeCounts.running ?? 0}</span>
      <span>完成 {safeCounts.succeeded ?? 0}</span>
      <span>失败 {safeCounts.failed ?? 0}</span>
    </div>
  );
}

function formatDate(value?: string | null) {
  if (!value) return "-";
  return new Date(value).toLocaleTimeString();
}

function formatDuration(value?: number | null) {
  if (value == null) return "-";
  if (value < 60) return `${value.toFixed(1)}s`;
  const minutes = Math.floor(value / 60);
  const seconds = Math.round(value % 60);
  return `${minutes}m ${seconds}s`;
}

function formatLoad(task: TaskInfo) {
  const load = task.latest_run?.computational_load ?? {};
  if (task.pipeline_stage === "index_photos") {
    const fallbacks = Number(load.vision_fallbacks ?? 0);
    const suffix = fallbacks > 0 ? ` · 回退 ${fallbacks} 次` : "";
    return `${load.images_captioned ?? 0} 张照片 · ${load.total_vectors_written ?? 0} 个向量${suffix}`;
  }
  if (task.pipeline_stage === "index_documents") {
    return `${load.documents_indexed ?? 0} 份文档 · ${load.documents_skipped ?? 0} 份跳过`;
  }
  if (task.pipeline_stage === "index_faces") {
    return `${load.faces_detected ?? 0} 张人脸 · ${load.clusters_created ?? 0} 个分组`;
  }
  if (task.pipeline_stage === "refresh_person_vectors") {
    return `${load.photos_refreshed ?? 0} 张照片 · ${load.text_vectors_written ?? 0} 个向量`;
  }
  return "-";
}

function formatThroughput(task: TaskInfo) {
  const throughput = task.latest_run?.throughput ?? {};
  if (task.pipeline_stage === "index_photos") {
    const value = throughput.indexed_per_second;
    return typeof value === "number" ? `${value.toFixed(2)} img/s` : "-";
  }
  if (task.pipeline_stage === "index_documents") {
    const value = throughput.total_files_per_second;
    return typeof value === "number" ? `${value.toFixed(2)} file/s` : "-";
  }
  if (task.pipeline_stage === "index_faces") {
    const value = throughput.indexed_per_second;
    return typeof value === "number" ? `${value.toFixed(2)} photo/s` : "-";
  }
  return "-";
}
