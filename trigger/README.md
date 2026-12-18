# Trigger

A Cloudflare Worker that starts "Lock issue day" and "Score due targets" at
fixed times, because GitHub's own schedules are unreliable. See `worker.js`.
Deployment steps: `planning/AGENT_PROMPT_CLOUDFLARE_TRIGGER.md` in the project
folder. Nothing here holds a secret.
