/** Focused handler/render contract check; hooks and HTTP are mocked, no browser. */
import assert from "node:assert/strict";
import fs from "node:fs";
import { createRequire } from "node:module";
import vm from "node:vm";

const require = createRequire(import.meta.url);
const ts = require("typescript");
const React = require("react");
const { renderToStaticMarkup } = require("react-dom/server");

function load(relativePath, overrides = {}) {
  const filename = new URL(relativePath, import.meta.url).pathname;
  const source = ts.transpileModule(fs.readFileSync(filename, "utf8"), {
    compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS, jsx: ts.JsxEmit.ReactJSX }
  }).outputText;
  const module = { exports: {} };
  const localRequire = createRequire(filename);
  vm.runInThisContext(`(function(require, module, exports) {${source}\n})`, { filename })(
    (name) => overrides[name] ?? localRequire(name), module, module.exports
  );
  return module.exports;
}

const states = [], requests = [];
let cursor = 0, activeSearch, searchState = {};
const hooks = {
  useState(initial) {
    const index = cursor++;
    if (!(index in states)) states[index] = initial;
    return [states[index], value => { states[index] = value; }];
  },
  useQueryClient: () => ({ invalidateQueries() {} }),
  useMutation: () => ({}),
  useQuery(options) {
    if (options.queryKey[0] === "queue-status") return { data: { settings: { worker_mode: "smoke" } } };
    if (options.queryKey[0] === "recent-files") return { data: [] };
    activeSearch = options;
    return searchState;
  }
};
const originalFetch = globalThis.fetch;
globalThis.fetch = async (path, options) => {
  requests.push({path, body: JSON.parse(options.body)});
  return {ok: true, json: async () => ({})};
};
const client = load("../src/api/client.ts");
const evidence = load("../src/pages/Evidence.tsx");
const { PhotosPage } = load("../src/pages/PhotosPage.tsx", {
  react: { ...React, useState: hooks.useState },
  "@tanstack/react-query": hooks,
  "../api/client": client,
  "./Evidence": evidence
});
function render() {
  cursor = 0;
  return PhotosPage();
}

function find(tree, predicate) {
  if (Array.isArray(tree)) return tree.flatMap((node) => find(node, predicate));
  if (!React.isValidElement(tree)) return [];
  return [...(predicate(tree) ? [tree] : []), ...find(tree.props.children, predicate)];
}

function submit(text) {
  let tree = render();
  find(tree, (node) => node.type === "input")[0].props.onChange({ target: { value: text } });
  tree = render();
  find(tree, (node) => node.type === "form")[0].props.onSubmit({ preventDefault() {} });
}

try {
  assert.match(renderToStaticMarkup(render()), /先索引照片或扫描文档/);
  submit("   ");
  render();
  assert.equal(activeSearch.enabled, false);
  submit("  red evidence  ");
  render();
  await activeSearch.queryFn();
  assert.equal(requests[0].path, "/api/v2/search");
  assert.deepEqual(requests[0].body.asset_types, ["photo", "screenshot", "document"]);
  assert.equal(requests[0].body.query, "red evidence");
  searchState = { isFetching: true };
  assert.match(renderToStaticMarkup(render()), /搜索中/);

  const citation = { chunk_id: 1, windows_path: "document.md", page_or_segment: "seg.1", excerpt: "unique evidence" };
  const photo = {
    file_name: "photo.png", windows_path: "photo.png", caption: "red object", thumb_path: "/thumb.png",
    confidence: .5, score: .1, image_score: .3, text_score: .2, metadata_score: .1,
    namespace_scores: {}, tags: [], matched_terms: [], match_reason: "visual"
  };
  // Deliberately inconsistent compatibility arrays prove rendering follows results.
  searchState = { data: { answer: "mixed", hits: [], document_hits: [], results: [
    { file_id: 2, rank: 1, photo: null, documents: [citation] },
    { file_id: 1, rank: 2, photo, documents: [] }
  ] } };
  const html = renderToStaticMarkup(render());
  assert.ok(html.indexOf("unique <mark>evidence</mark>") < html.indexOf("photo.png"));
  assert.match(html, /unique <mark>evidence<\/mark>/);
  assert.match(html, /段落 1/);
  assert.match(html, /api\/photos\/thumb\/thumb.png/);

  find(render(), node => node.type === "button" && node.props.children?.includes?.("文档"))[0].props.onClick();
  render();
  await activeSearch.queryFn();
  assert.deepEqual(requests[1].body.asset_types, ["document"]);
  assert.equal(requests[1].body.query, "red evidence");
  searchState = { data: { results: [] } };
  assert.match(renderToStaticMarkup(render()), /没有匹配当前范围的结果/);
  searchState = { isError: true, error: new Error("retrieval unavailable") };
  assert.match(renderToStaticMarkup(render()), /retrieval unavailable/);
  console.log("Unified search handler/render checks passed (mock hooks/HTTP; no browser).");
} finally {
  globalThis.fetch = originalFetch;
}
