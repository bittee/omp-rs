use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelRole {
    Explorer,
    Fast,
    Coder,
    Advisor,
    Router,
    Compactor,
}

/// Configurable git commit attribution style when agents author commits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CommitAttribution {
    #[default]
    AssistedBy,
    CoAuthoredBy,
    None,
}

impl CommitAttribution {
    pub fn format_trailer(self, model: &str) -> Option<String> {
        match self {
            Self::AssistedBy => Some(format!("Assisted-by: omp-rs ({model})")),
            Self::CoAuthoredBy => Some(format!(
                "Co-authored-by: omp-rs ({model}) <omp-rs@users.noreply.github.com>"
            )),
            Self::None => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WireProtocol {
    OpenAiChat,
    AnthropicMessages,
    GeminiGenerate,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelEndpoint {
    pub provider: String,
    pub model: String,
    pub base_url: String,
    pub api_key_env: String,
    pub wire: WireProtocol,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BoatConfig {
    pub api_url: String,
    pub api_key_env: String,
    pub default_type: String,
}

impl Default for BoatConfig {
    fn default() -> Self {
        Self {
            api_url: "https://boat.dev/api/v1".to_string(),
            api_key_env: "BOAT_API_KEY".to_string(),
            default_type: "default".to_string(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TieredModelConfig {
    pub explorer: ModelEndpoint,
    #[serde(default)]
    pub fast: Option<ModelEndpoint>,
    pub coder: ModelEndpoint,
    pub advisor: ModelEndpoint,
}

impl Default for TieredModelConfig {
    fn default() -> Self {
        Self {
            explorer: ModelEndpoint {
                provider: "openai_compat".to_string(),
                model: "deepseek-chat".to_string(),
                base_url: "https://api.openai.com/v1".to_string(),
                api_key_env: "OMP_API_KEY".to_string(),
                wire: WireProtocol::OpenAiChat,
            },
            fast: None,
            coder: ModelEndpoint {
                provider: "openai_compat".to_string(),
                model: "gpt-5.2-codex".to_string(),
                base_url: "https://api.openai.com/v1".to_string(),
                api_key_env: "OMP_API_KEY".to_string(),
                wire: WireProtocol::OpenAiChat,
            },
            advisor: ModelEndpoint {
                provider: "anthropic".to_string(),
                model: "claude-opus-4-6".to_string(),
                base_url: "https://api.anthropic.com/v1".to_string(),
                api_key_env: "ANTHROPIC_API_KEY".to_string(),
                wire: WireProtocol::AnthropicMessages,
            },
        }
    }
}
