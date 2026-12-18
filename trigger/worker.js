// Cloudflare Worker that starts the pipeline's GitHub workflows on time.
//
// GitHub's own schedules are best-effort: on 16 Nov 2026 five of six lock
// attempts were dropped and the sixth started at 18:28 UTC, after the 14:00
// deadline.  Cloudflare cron triggers fire reliably, so this Worker calls
// GitHub's workflow_dispatch API at the planned times.  The workflows are
// idempotent (a locked day prints "already locked"; scored targets are
// skipped), so a run started both here and by GitHub's schedule is harmless.
//
// Secret (set with `npx wrangler secret put GITHUB_TOKEN`): a fine-grained
// GitHub token limited to the repository n-levy/aqforecasts-pipeline with the
// single permission "Actions: Read and write".
// Variable DRY_RUN ("true" or "false") in wrangler.toml.

const REPO = "n-levy/aqforecasts-pipeline";
const WORKFLOW_FOR_CRON = {
  "7,37 7-13 * * *": "lock-day.yml",
  "20,50 0,16 * * *": "score.yml",
};

function headers(token) {
  return {
    Authorization: `Bearer ${token}`,
    Accept: "application/vnd.github+json",
    "X-GitHub-Api-Version": "2022-11-28",
    "User-Agent": "aqforecasts-trigger",
    "Content-Type": "application/json",
  };
}

// Diagnostics without revealing the token: its length, whether it has the
// fine-grained prefix, and whether it can see the repository and the workflow.
async function diagnose(workflow, token) {
  const repo = await fetch(`https://api.github.com/repos/${REPO}`, { headers: headers(token) });
  const wf = await fetch(`https://api.github.com/repos/${REPO}/actions/workflows/${workflow}`, { headers: headers(token) });
  const d = {
    token_length: token.length,
    fine_grained_prefix: token.startsWith("github_pat_"),
    get_repo_status: repo.status,
    get_workflow_status: wf.status,
  };
  console.log(JSON.stringify(d));
  return d;
}

// Each run writes a small record (no secret in it) to the bucket, so the
// outcome can be read later with
//   npx wrangler r2 object get aqforecasts-data/trigger-log/latest.json --remote --pipe
async function record(env, entry) {
  if (!env.LOG) return;
  const body = JSON.stringify(entry, null, 1);
  const t = entry.fired_utc;
  await env.LOG.put("trigger-log/latest.json", body);
  await env.LOG.put(`trigger-log/${t.slice(0, 10)}/${t.slice(11, 16).replace(":", "")}_${entry.workflow}.json`, body);
}

async function dispatch(workflow, env, cron) {
  const entry = { fired_utc: new Date().toISOString(), cron, workflow };
  const token = (env.GITHUB_TOKEN || "").trim();
  const resp = await fetch(
    `https://api.github.com/repos/${REPO}/actions/workflows/${workflow}/dispatches`,
    {
      method: "POST",
      headers: headers(token),
      body: JSON.stringify({ ref: "main", inputs: { dry_run: env.DRY_RUN === "false" ? "false" : "true" } }),
    },
  );
  // GitHub answers 204 No Content on success.  Log the status only, never the token.
  console.log(`${workflow}: HTTP ${resp.status}`);
  entry.dispatch_status = resp.status;
  if (resp.status !== 204) {
    entry.response = (await resp.text()).slice(0, 300);
    entry.accepted_permissions = resp.headers.get("x-accepted-github-permissions") || null;
    console.log(entry.response);
    console.log(`accepted permissions: ${entry.accepted_permissions || "-"}`);
    entry.diagnostics = await diagnose(workflow, token);
  }
  await record(env, entry);
}

export default {
  async scheduled(event, env, ctx) {
    const workflow = WORKFLOW_FOR_CRON[event.cron];
    if (!workflow) {
      console.log(`no workflow for cron "${event.cron}"`);
      return;
    }
    ctx.waitUntil(dispatch(workflow, env, event.cron));
  },
};
