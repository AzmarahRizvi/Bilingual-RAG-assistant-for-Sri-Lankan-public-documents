output "service_url" {
  value = "https://${aws_apprunner_service.api.service_url}"
}

output "service_arn" {
  value = aws_apprunner_service.api.arn
}

output "ecr_repository_url" {
  value = aws_ecr_repository.api.repository_url
}

output "secret_arns" {
  value = {
    anthropic       = aws_secretsmanager_secret.anthropic.arn
    langfuse_public = aws_secretsmanager_secret.langfuse_public.arn
    langfuse_secret = aws_secretsmanager_secret.langfuse_secret.arn
  }
}
