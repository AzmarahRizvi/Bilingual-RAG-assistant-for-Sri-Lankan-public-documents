terraform {
  required_version = ">= 1.6"
  required_providers {
    aws = { source = "hashicorp/aws", version = "~> 5.70" }
  }
}

provider "aws" {
  region = var.region
}

locals {
  name = var.name
  tags = { project = var.name, managed_by = "terraform" }
}

# --------------------------------------------------------------------------- registry

resource "aws_ecr_repository" "api" {
  name                 = local.name
  image_tag_mutability = "MUTABLE"
  force_delete         = true
  image_scanning_configuration { scan_on_push = true }
  tags = local.tags
}

resource "aws_ecr_lifecycle_policy" "api" {
  repository = aws_ecr_repository.api.name
  policy = jsonencode({
    rules = [{
      rulePriority = 1
      description  = "keep the last 10 images (each is ~6 GB)"
      selection    = { tagStatus = "any", countType = "imageCountMoreThan", countNumber = 10 }
      action       = { type = "expire" }
    }]
  })
}

# ---------------------------------------------------------------------------- secrets
# Values are set out of band (`aws secretsmanager put-secret-value`), never in tfstate.

resource "aws_secretsmanager_secret" "anthropic" {
  name = "${local.name}/anthropic-api-key"
  tags = local.tags
}

resource "aws_secretsmanager_secret" "langfuse_public" {
  name = "${local.name}/langfuse-public-key"
  tags = local.tags
}

resource "aws_secretsmanager_secret" "langfuse_secret" {
  name = "${local.name}/langfuse-secret-key"
  tags = local.tags
}

# ------------------------------------------------------------------------------- IAM

data "aws_iam_policy_document" "apprunner_build_assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["build.apprunner.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "ecr_access" {
  name               = "${local.name}-apprunner-ecr"
  assume_role_policy = data.aws_iam_policy_document.apprunner_build_assume.json
  tags               = local.tags
}

resource "aws_iam_role_policy_attachment" "ecr_access" {
  role       = aws_iam_role.ecr_access.name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AWSAppRunnerServicePolicyForECRAccess"
}

data "aws_iam_policy_document" "apprunner_tasks_assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["tasks.apprunner.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "instance" {
  name               = "${local.name}-apprunner-instance"
  assume_role_policy = data.aws_iam_policy_document.apprunner_tasks_assume.json
  tags               = local.tags
}

data "aws_iam_policy_document" "read_secrets" {
  statement {
    actions = ["secretsmanager:GetSecretValue"]
    resources = [
      aws_secretsmanager_secret.anthropic.arn,
      aws_secretsmanager_secret.langfuse_public.arn,
      aws_secretsmanager_secret.langfuse_secret.arn,
    ]
  }
}

resource "aws_iam_role_policy" "read_secrets" {
  role   = aws_iam_role.instance.id
  policy = data.aws_iam_policy_document.read_secrets.json
}

# ------------------------------------------------------------------------- App Runner

resource "aws_apprunner_auto_scaling_configuration_version" "api" {
  auto_scaling_configuration_name = "${local.name}-scaling"
  # Retrieval is CPU-bound (embedding + cross-encoder): few concurrent requests per
  # instance, scale out instead.
  max_concurrency = var.max_concurrency
  min_size        = 1
  max_size        = var.max_instances
  tags            = local.tags
}

resource "aws_apprunner_service" "api" {
  service_name = local.name

  source_configuration {
    authentication_configuration {
      access_role_arn = aws_iam_role.ecr_access.arn
    }
    auto_deployments_enabled = false # deploys are triggered by the GitHub workflow
    image_repository {
      image_identifier      = "${aws_ecr_repository.api.repository_url}:${var.image_tag}"
      image_repository_type = "ECR"
      image_configuration {
        port = "8000"
        runtime_environment_variables = {
          LANKARAG_ENVIRONMENT      = "production"
          LANKARAG_RELEASE          = var.image_tag
          LANKARAG_GENERATION_MODEL = var.generation_model
          LANGFUSE_BASE_URL         = var.langfuse_base_url
        }
        runtime_environment_secrets = {
          ANTHROPIC_API_KEY   = aws_secretsmanager_secret.anthropic.arn
          LANGFUSE_PUBLIC_KEY = aws_secretsmanager_secret.langfuse_public.arn
          LANGFUSE_SECRET_KEY = aws_secretsmanager_secret.langfuse_secret.arn
        }
      }
    }
  }

  instance_configuration {
    # Two ~570M-parameter models in fp32 need ~5 GB RAM; 4 vCPU keeps reranking tolerable.
    cpu               = "4096"
    memory            = "12288"
    instance_role_arn = aws_iam_role.instance.arn
  }

  health_check_configuration {
    protocol            = "HTTP"
    path                = "/health"
    interval            = 10
    timeout             = 5
    healthy_threshold   = 1
    unhealthy_threshold = 10
  }

  auto_scaling_configuration_arn = aws_apprunner_auto_scaling_configuration_version.api.arn
  tags                           = local.tags
}
