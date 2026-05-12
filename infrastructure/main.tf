# ============================================================================
# Enable Required APIs
# ============================================================================

resource "google_project_service" "required_apis" {
  for_each = toset([
    "bigquery.googleapis.com",
    "aiplatform.googleapis.com",
    "run.googleapis.com",
    "cloudbuild.googleapis.com",
    "artifactregistry.googleapis.com",
    "logging.googleapis.com",
  ])

  service            = each.value
  disable_on_destroy = false
}

# ============================================================================
# Service Account
# ============================================================================

resource "google_service_account" "wiki_rag_sa" {
  account_id   = "wiki-rag-sa"
  display_name = "Wiki RAG Service Account"
  description  = "Used by Cloud Run and local dev for mini-wiki-rag-agent"
}

resource "google_project_iam_member" "bq_data_editor" {
  project = var.project_id
  role    = "roles/bigquery.dataEditor"
  member  = "serviceAccount:${google_service_account.wiki_rag_sa.email}"
}

resource "google_project_iam_member" "bq_job_user" {
  project = var.project_id
  role    = "roles/bigquery.jobUser"
  member  = "serviceAccount:${google_service_account.wiki_rag_sa.email}"
}

resource "google_project_iam_member" "vertex_ai_user" {
  project = var.project_id
  role    = "roles/aiplatform.user"
  member  = "serviceAccount:${google_service_account.wiki_rag_sa.email}"
}

resource "google_project_iam_member" "logging_writer" {
  project = var.project_id
  role    = "roles/logging.logWriter"
  member  = "serviceAccount:${google_service_account.wiki_rag_sa.email}"
}

# ============================================================================
# BigQuery — Dataset + Passages Table
# ============================================================================

resource "google_bigquery_dataset" "wiki_rag" {
  dataset_id  = "wiki_rag"
  description = "RAG passage index for mini-wiki-rag-agent"
  location    = var.bq_location

  depends_on = [google_project_service.required_apis["bigquery.googleapis.com"]]
}

resource "google_bigquery_table" "passages" {
  dataset_id          = google_bigquery_dataset.wiki_rag.dataset_id
  table_id            = "passages"
  deletion_protection = false

  schema = jsonencode([
    { name = "passage_id", type = "STRING", mode = "REQUIRED" },
    { name = "embedding",  type = "FLOAT64", mode = "REPEATED" },
    { name = "text",       type = "STRING",  mode = "NULLABLE" },
    { name = "title",      type = "STRING",  mode = "NULLABLE" },
  ])
}

# ============================================================================
# Artifact Registry — Docker repo for Cloud Run image
# ============================================================================

resource "google_artifact_registry_repository" "docker_repo" {
  location      = var.region
  repository_id = "mini-wiki-rag"
  description   = "Docker images for mini-wiki-rag-agent"
  format        = "DOCKER"

  depends_on = [google_project_service.required_apis["artifactregistry.googleapis.com"]]
}
