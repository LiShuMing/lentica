import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { RefreshCw, UserRound } from "lucide-react";
import { api, PersonCluster } from "../api/client";

export function PeoplePage() {
  const queryClient = useQueryClient();
  const people = useQuery({ queryKey: ["people"], queryFn: api.people, refetchInterval: 5000 });
  const indexFaces = useMutation({
    mutationFn: () => api.indexPeople({ limit: 500, force: false }),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ["tasks"] })
  });
  const updatePerson = useMutation({
    mutationFn: ({
      id,
      display_name,
      aliases,
      ignored
    }: {
      id: number;
      display_name?: string | null;
      aliases?: string[] | null;
      ignored?: boolean | null;
    }) => api.updatePerson(id, { display_name, aliases, ignored }),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ["people"] })
  });

  const clusters = people.data ?? [];
  const visible = clusters.filter((cluster) => !cluster.ignored);
  const ignored = clusters.filter((cluster) => cluster.ignored);

  return (
    <section className="page">
      <header className="page-header">
        <div>
          <h1>人物</h1>
        </div>
        <button onClick={() => indexFaces.mutate()} disabled={indexFaces.isPending}>
          <RefreshCw size={18} />
          <span>索引人脸</span>
        </button>
      </header>
      {indexFaces.data ? <div className="status-line">人脸索引已入队 · #{indexFaces.data.id}</div> : null}
      {people.isLoading && <p role="status">正在读取人物…</p>}
      {(indexFaces.error || updatePerson.error) && <p className="error" role="alert">{(indexFaces.error || updatePerson.error)?.message}</p>}
      {people.error ? <div className="error">{people.error.message}</div> : null}
      {!people.isLoading && !people.error && !clusters.length ? (
        <div className="empty-state">暂无人物。可为已索引的照片建立人脸索引。</div>
      ) : null}
      <div className="people-grid">
        {visible.map((cluster) => (
          <PersonCard key={cluster.id} cluster={cluster} updatePerson={updatePerson.mutate} />
        ))}
      </div>
      {ignored.length ? (
        <>
          <h2>已忽略</h2>
          <div className="people-grid compact">
            {ignored.map((cluster) => (
              <PersonCard key={cluster.id} cluster={cluster} updatePerson={updatePerson.mutate} />
            ))}
          </div>
        </>
      ) : null}
    </section>
  );
}

function PersonCard({
  cluster,
  updatePerson
}: {
  cluster: PersonCluster;
  updatePerson: (payload: { id: number; display_name?: string | null; aliases?: string[] | null; ignored?: boolean | null }) => void;
}) {
  const [name, setName] = useState(cluster.display_name ?? "");
  const [aliases, setAliases] = useState((cluster.aliases ?? []).join(", "));
  const parsedAliases = aliases
    .split(/[,，\n]/)
    .map((item) => item.trim())
    .filter(Boolean);
  return (
    <div className={cluster.ignored ? "person-card ignored" : "person-card"}>
      <div className="person-samples">
        {cluster.samples.length ? (
          cluster.samples.slice(0, 6).map((sample) => (
            <img key={sample.face_id} src={sample.thumb_url} alt={cluster.display_name ?? cluster.label} loading="lazy" />
          ))
        ) : (
          <div className="person-placeholder">
            <UserRound size={28} />
          </div>
        )}
      </div>
      <div className="person-body">
        <div className="source-meta">
          <strong>{cluster.display_name || cluster.label}</strong>
          <span>
            {cluster.face_count} 张人脸 · {cluster.photo_count} 张照片
            {cluster.confidence != null ? ` · 相似度 ${cluster.confidence.toFixed(2)}` : ""}
          </span>
        </div>
        <div className="person-edit">
          <input value={name} onChange={(event) => setName(event.target.value)} aria-label="姓名" placeholder="姓名" />
          <input value={aliases} onChange={(event) => setAliases(event.target.value)} aria-label="别名" placeholder="别名，以逗号分隔" />
          <button onClick={() => updatePerson({ id: cluster.id, display_name: name, aliases: parsedAliases })}>保存</button>
          <button className="secondary-button" onClick={() => updatePerson({ id: cluster.id, ignored: !cluster.ignored })}>
            {cluster.ignored ? "恢复" : "忽略"}
          </button>
        </div>
      </div>
    </div>
  );
}
