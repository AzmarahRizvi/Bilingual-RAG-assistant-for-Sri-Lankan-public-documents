variable "name" {
  type    = string
  default = "lankarag"
}

variable "region" {
  type    = string
  default = "ap-south-1" # Mumbai: nearest App Runner region to Sri Lanka
}

variable "image_tag" {
  type    = string
  default = "latest"
}

variable "generation_model" {
  type    = string
  default = "claude-sonnet-5-5"
}

variable "langfuse_base_url" {
  type    = string
  default = "https://cloud.langfuse.com"
}

variable "max_concurrency" {
  type    = number
  default = 4
}

variable "max_instances" {
  type    = number
  default = 3
}
