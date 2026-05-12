output "service_account_email" {
  description = "Service account email for Cloud Run and local dev"
  value       = google_service_account.wiki_rag_sa.email
}

output "bq_table_id" {
  description = "Fully qualified BigQuery table ID"
  value       = "${var.project_id}.${google_bigquery_dataset.wiki_rag.dataset_id}.${google_bigquery_table.passages.table_id}"
}

output "artifact_registry_repo" {
  description = "Docker image base path for Cloud Run deploy"
  value       = "${var.region}-docker.pkg.dev/${var.project_id}/${google_artifact_registry_repository.docker_repo.repository_id}"
}
