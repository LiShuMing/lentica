import { FormEvent, useState } from "react";
import { useMutation } from "@tanstack/react-query";
import { ArrowUp, BookOpenText } from "lucide-react";
import { api } from "../api/client";
import { basename, CitationBlock } from "./Evidence";

export function ChatPage() {
  const [question, setQuestion] = useState("");
  const mutation = useMutation({ mutationFn: api.chat });
  function submit(event: FormEvent) {
    event.preventDefault();
    if (question.trim() && !mutation.isPending) mutation.mutate(question.trim());
  }
  return <section className="page reading-page">
    <header className="page-header"><div><h1>文档问答</h1></div></header>
    <form className="search-form" onSubmit={submit}><BookOpenText size={21}/>
      <input aria-label="文档问题" value={question} onChange={e => setQuestion(e.target.value)} placeholder="想从文档里了解什么？"/>
      <button disabled={!question.trim() || mutation.isPending}>提问 <ArrowUp size={15}/></button></form>
    {mutation.isPending && <p role="status" className="feedback">正在查找依据…</p>}
    {mutation.error && <div role="alert" className="error">{mutation.error.message}</div>}
    {mutation.data && <><div className="section-heading"><h2>回答</h2></div><article className="answer"><p>{mutation.data.answer}</p></article>
      <div className="section-heading"><h2>引用来源</h2><span>{mutation.data.sources.length} 条</span></div>
      {mutation.data.sources.map(s => <article className="source-card" key={s.chunk_id}><strong>{basename(s.windows_path)}</strong><CitationBlock source={s}/></article>)}
      <details className="result-details"><summary>检索详情</summary><p>{mutation.data.trace.join(" → ")}</p></details></>}
  </section>;
}
