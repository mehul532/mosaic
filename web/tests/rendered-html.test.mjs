import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

async function render() {
  const workerUrl = new URL("../dist/server/index.js", import.meta.url);
  workerUrl.searchParams.set("test", `${process.pid}-${Date.now()}`);
  const { default: worker } = await import(workerUrl.href);

  return worker.fetch(
    new Request("http://localhost/", {
      headers: { accept: "text/html" },
    }),
    {
      ASSETS: {
        fetch: async () => new Response("Not found", { status: 404 }),
      },
    },
    {
      waitUntil() {},
      passThroughOnException() {},
    },
  );
}

test("server-renders the Mosaic research workbench", async () => {
  const response = await render();
  assert.equal(response.status, 200);
  assert.match(response.headers.get("content-type") ?? "", /^text\/html\b/i);

  const html = await response.text();
  assert.match(html, /<title>Research workbench · Mosaic<\/title>/i);
  assert.match(html, /MOSAIC/);
  assert.match(html, /Public sources only/);
  assert.match(html, /Research brief/);
  assert.match(html, /Investment thesis/);
  assert.match(html, /Claim audit/);
  assert.match(html, /insufficient evidence/i);
  assert.match(html, /Informational research only; not investment advice/);
  assert.doesNotMatch(html, /codex-preview|starter project|taking shape/i);
});

test("keeps API, evidence, and insufficiency states in the product surface", async () => {
  const [workbench, css, layout, contracts] = await Promise.all([
    readFile(new URL("../app/research-workbench.tsx", import.meta.url), "utf8"),
    readFile(new URL("../app/globals.css", import.meta.url), "utf8"),
    readFile(new URL("../app/layout.tsx", import.meta.url), "utf8"),
    readFile(new URL("../lib/contracts.ts", import.meta.url), "utf8"),
  ]);

  assert.match(workbench, /NEXT_PUBLIC_MOSAIC_API_URL/);
  assert.match(workbench, /\/v1\/research/);
  assert.match(workbench, /response\.ok/);
  assert.match(workbench, /section\.insufficient_evidence/);
  assert.match(workbench, /selectedClaim\.claim\.evidence_ids/);
  assert.match(workbench, /report\.metrics\.groundedness/);
  assert.match(contracts, /insufficient_evidence/);
  assert.match(contracts, /evidence_ids/);
  assert.match(layout, /generateMetadata/);
  assert.match(layout, /Agentic Equity Research Copilot/);
  assert.match(css, /\.memo-section\.insufficient/);
  assert.match(css, /@media\s*\(max-width:/);
  assert.doesNotMatch(workbench, /react-loading-skeleton|_sites-preview/);
});

test("labels the built-in report as a sample and shows it when a request fails", async () => {
  const html = await (await render()).text();
  assert.match(html, /Sample report with invented figures/);

  const workbench = await readFile(
    new URL("../app/research-workbench.tsx", import.meta.url),
    "utf8",
  );
  assert.match(workbench, /catch \(error\) \{\s+showSampleReport\(\);/);
  assert.doesNotMatch(workbench, /verified local demo/);
});
