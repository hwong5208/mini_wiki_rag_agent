"""Pre-deploy QA checks — run before adk deploy cloud_run.

Catches the most common deployment failures locally (left-shift):
  1. venv/ inside project  → 3 GB upload
  2. .env missing at repo root or missing GCP vars → 500 on first request
  3. requirements.txt has local-only packages → pip conflict in container
  4. Project size sanity check
  5. root_agent importable under BACKEND=gcp → agent load error
  6. .env in .gcloudignore (correct) + Cloud Run service has required env vars set
  7. BigQuery table exists and has rows → empty retrieval results

Usage:
    python scripts/predeploy_check.py
"""
import json
import os
import subprocess
import sys
import importlib

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REQUIRED_ENV_VARS = ["BACKEND", "GCP_PROJECT", "GOOGLE_GENAI_USE_VERTEXAI"]
LOCAL_ONLY_PACKAGES = ["litellm", "sentence-transformers", "chromadb", "datasets",
                       "rouge-score", "torch"]
MAX_PROJECT_MB = 100
GCP_PROJECT = "mini-wiki-rag-agent"
REGION = "us-central1"
SERVICE_NAME = "mini-wiki-rag-agent"
BQ_TABLE = f"{GCP_PROJECT}.wiki_rag.passages"

PASS = "\033[92m[PASS]\033[0m"
FAIL = "\033[91m[FAIL]\033[0m"
WARN = "\033[93m[WARN]\033[0m"

failures = []


def check(label, ok, msg="", warn=False):
    if ok:
        print(f"  {PASS} {label}")
    elif warn:
        print(f"  {WARN} {label}: {msg}")
    else:
        print(f"  {FAIL} {label}: {msg}")
        failures.append(label)


def run_gcloud(*args, capture=True):
    """Run a gcloud command; return (stdout, returncode)."""
    cmd = ["gcloud"] + list(args)
    try:
        r = subprocess.run(cmd, capture_output=capture, text=True, timeout=30)
        return r.stdout.strip(), r.returncode
    except (FileNotFoundError, subprocess.TimeoutExpired) as e:
        return str(e), 1


# ── 1. venv not inside project ───────────────────────────────────────────────
print("\n[1] Project structure")
venv_path = os.path.join(REPO_ROOT, "venv")
check("venv/ not inside project", not os.path.exists(venv_path),
      "venv/ found — move it out or the upload will be ~3 GB. "
      "Run: Move-Item venv ..\\venv_wiki")

# ── 2. .env present at repo root with required vars ─────────────────────────
print("\n[2] .env at repo root")
env_path = os.path.join(REPO_ROOT, ".env")
check(".env exists at repo root", os.path.exists(env_path),
      "Create .env at repo root with BACKEND=gcp, GCP_PROJECT=..., GOOGLE_GENAI_USE_VERTEXAI=1")

if os.path.exists(env_path):
    env_contents = open(env_path).read()
    for var in REQUIRED_ENV_VARS:
        check(f"  {var} set in .env", var in env_contents,
              f"Add {var}=... to .env")

# ── 3. requirements.txt has no local-only packages ───────────────────────────
print("\n[3] requirements.txt")
req_path = os.path.join(REPO_ROOT, "requirements.txt")
if os.path.exists(req_path):
    req_contents = open(req_path).read().lower()
    for pkg in LOCAL_ONLY_PACKAGES:
        active_lines = [l for l in req_contents.splitlines()
                        if pkg.lower() in l and not l.strip().startswith("#")]
        check(f"  {pkg} not active in requirements.txt", not active_lines,
              f"Comment out or remove {pkg} — it causes pip conflicts in the container")

# ── 4. Project size ───────────────────────────────────────────────────────────
print("\n[4] Project size")
total = 0
for dirpath, dirnames, filenames in os.walk(REPO_ROOT):
    dirnames[:] = [d for d in dirnames if d not in (
        "venv", ".git", "__pycache__", "chroma_db", "infrastructure",
        "notebooks", "eval", "data", "scripts",
    )]
    for f in filenames:
        try:
            total += os.path.getsize(os.path.join(dirpath, f))
        except OSError:
            pass
total_mb = total / (1024 * 1024)
check(f"Project size < {MAX_PROJECT_MB} MB (actual: {total_mb:.1f} MB)",
      total_mb < MAX_PROJECT_MB,
      f"Project is {total_mb:.1f} MB — find and remove large files before deploying")

# ── 5. root_agent importable under Cloud Run env vars ─────────────────────────
# Simulate the EXACT env that ADK's Dockerfile provides — no BACKEND, no GCP_PROJECT.
# This catches the real production failure mode.
print("\n[5] Agent import (simulating Cloud Run Dockerfile env)")
# Remove vars that won't exist in Cloud Run
os.environ.pop("BACKEND", None)
os.environ.pop("GCP_PROJECT", None)
# Set ONLY what ADK's Dockerfile sets:
os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "1"
os.environ["GOOGLE_CLOUD_PROJECT"] = GCP_PROJECT
os.environ["GOOGLE_CLOUD_LOCATION"] = REGION
sys.path.insert(0, REPO_ROOT)

try:
    # Force re-import to simulate fresh Cloud Run import
    for mod_name in list(sys.modules.keys()):
        if mod_name.startswith(("config", "agent", "rag")):
            del sys.modules[mod_name]

    import agent.agent as agent_module
    has_root = hasattr(agent_module, "root_agent")
    check("root_agent found in agent/agent.py", has_root,
          "Define root_agent at module level in agent/agent.py")
    if has_root:
        model = getattr(agent_module.root_agent, "model", None)
        is_gemini = isinstance(model, str) and "gemini" in model.lower()
        check("model is Gemini (not LiteLlm)", is_gemini,
              f"Expected Gemini model string, got: {model!r}. "
              "config.py must auto-detect GCP from GOOGLE_GENAI_USE_VERTEXAI=1")
except Exception as e:
    check("agent/agent.py imports without error", False, str(e))

# ── 6. .env excluded from upload + Cloud Run env vars set ────────────────────
print("\n[6] Cloud Run env var configuration")

# 6a. .env must be in .gcloudignore (it contains secrets)
gcloudignore_path = os.path.join(REPO_ROOT, ".gcloudignore")
if os.path.exists(gcloudignore_path):
    gi_contents = open(gcloudignore_path).read()
    check(".env excluded from upload via .gcloudignore",
          ".env" in gi_contents,
          "Add '.env' to .gcloudignore — secrets must not be uploaded to Cloud Build")
else:
    check(".gcloudignore exists", False, "Create .gcloudignore to control upload size")

# 6b. Verify the deployed Cloud Run service has the required env vars
# (these must be set via gcloud run services update, not via .env)
out, rc = run_gcloud(
    "run", "services", "describe", SERVICE_NAME,
    f"--region={REGION}", f"--project={GCP_PROJECT}",
    "--format=json(spec.template.spec.containers[0].env)",
)
if rc != 0:
    check("Cloud Run service has BACKEND/GCP_PROJECT/GOOGLE_GENAI_USE_VERTEXAI env vars",
          False,
          f"Cannot read service — not yet deployed or gcloud not authenticated. "
          f"After deploying, run:\n"
          f"    gcloud run services update {SERVICE_NAME} "
          f"--set-env-vars BACKEND=gcp,GCP_PROJECT={GCP_PROJECT},GOOGLE_GENAI_USE_VERTEXAI=1 "
          f"--region={REGION} --project={GCP_PROJECT}",
          warn=True)
else:
    try:
        svc = json.loads(out)
        env_list = svc.get("spec", {}).get("template", {}).get("spec", {}).get(
            "containers", [{}])[0].get("env", [])
        deployed_vars = {e["name"]: e.get("value", "") for e in env_list}
        for var in REQUIRED_ENV_VARS:
            check(f"  {var} set on Cloud Run service",
                  var in deployed_vars,
                  f"Run: gcloud run services update {SERVICE_NAME} "
                  f"--set-env-vars {var}=... --region={REGION} --project={GCP_PROJECT}")
    except (json.JSONDecodeError, KeyError, IndexError):
        check("Cloud Run env vars readable", False,
              f"Could not parse service description output", warn=True)

# ── 7. BigQuery table exists and has rows ─────────────────────────────────────
print("\n[7] BigQuery data")
bq_out, bq_rc = run_gcloud(
    "alpha", "bq", "tables", "describe",
    BQ_TABLE.replace(".", ":").replace(":", ".", 1),  # project:dataset.table
    f"--project={GCP_PROJECT}",
    "--format=value(numRows)",
)
# Fallback: use bq CLI directly
if bq_rc != 0:
    try:
        r = subprocess.run(
            ["bq", "show", "--format=json", BQ_TABLE],
            capture_output=True, text=True, timeout=30,
        )
        if r.returncode == 0:
            meta = json.loads(r.stdout)
            row_count = int(meta.get("numRows", 0))
            check(f"BigQuery {BQ_TABLE} has rows (count: {row_count})",
                  row_count > 0,
                  f"Run ingestion first: BACKEND=gcp GCP_PROJECT={GCP_PROJECT} "
                  f"GOOGLE_GENAI_USE_VERTEXAI=1 python data/ingest.py")
        else:
            check(f"BigQuery {BQ_TABLE} exists", False,
                  f"Table not found — run ingestion: "
                  f"BACKEND=gcp GCP_PROJECT={GCP_PROJECT} "
                  f"GOOGLE_GENAI_USE_VERTEXAI=1 python data/ingest.py",
                  warn=True)
    except (FileNotFoundError, subprocess.TimeoutExpired, json.JSONDecodeError):
        check("BigQuery table check (bq CLI available)", False,
              "Install Google Cloud SDK and run 'bq show' to verify table exists",
              warn=True)
else:
    row_count = int(bq_out.strip()) if bq_out.strip().isdigit() else 0
    check(f"BigQuery {BQ_TABLE} has rows (count: {row_count})",
          row_count > 0,
          f"Run ingestion: BACKEND=gcp GCP_PROJECT={GCP_PROJECT} "
          f"GOOGLE_GENAI_USE_VERTEXAI=1 python data/ingest.py")

# ── Summary ───────────────────────────────────────────────────────────────────
print()
if failures:
    print(f"\033[91m✗ {len(failures)} check(s) failed:\033[0m")
    for f in failures:
        print(f"  - {f}")
    print("\nFix the above before running adk deploy cloud_run.\n")
    sys.exit(1)
else:
    print("\033[92m✓ All checks passed — safe to deploy.\033[0m")
    print("\nDeploy sequence:")
    print("\n  Step 1 — build & deploy:")
    print(f"    C:\\Users\\hwong\\repo\\venv_wiki\\Scripts\\adk.exe deploy cloud_run "
          f"--project={GCP_PROJECT} --region={REGION} "
          f"--service_name={SERVICE_NAME} --app_name=agent "
          f"C:\\Users\\hwong\\repo\\mini_wiki_rag_agent")
    print("\n  Step 2 — set env vars on Cloud Run (required — .env is not uploaded):")
    print(f"    gcloud run services update {SERVICE_NAME} "
          f"--set-env-vars BACKEND=gcp,GCP_PROJECT={GCP_PROJECT},GOOGLE_GENAI_USE_VERTEXAI=1 "
          f"--region={REGION} --project={GCP_PROJECT}")
    print("\n  Step 3 — smoke test:")
    print(f'    Invoke-RestMethod -Method POST '
          f'-Uri "https://{SERVICE_NAME}-1003640045325.{REGION}.run.app/run" '
          f'-ContentType "application/json" '
          f"-Body '{{\"app_name\":\"agent\",\"user_id\":\"u1\",\"session_id\":\"s1\","
          f"\"new_message\":{{\"role\":\"user\",\"parts\":[{{\"text\":\"Who invented the telephone?\"}}]}}}}'")
    print()
