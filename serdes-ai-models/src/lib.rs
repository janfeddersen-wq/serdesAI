//! # serdes-ai-models
//!
//! Model trait and provider implementations for serdes-ai.
//!
//! This crate provides the core `Model` trait and implementations for
//! various LLM providers:
//!
//! - **OpenAI**: GPT-4o, GPT-4, GPT-3.5, o1, o3 (feature: `openai`)
//! - **Anthropic**: Claude 3.5, Claude 3 (feature: `anthropic`)
//! - **Google**: Gemini Pro, Gemini Flash (feature: `gemini`)
//! - **Groq**: Llama, Mixtral, Gemma (feature: `groq`)
//! - **Mistral**: Mistral Large, Small, Codestral (feature: `mistral`)
//! - **Ollama**: Local models (feature: `ollama`)
//! - **Bedrock**: AWS-hosted models (feature: `bedrock`)
//!
//! ## Feature Flags
//!
//! Each provider is behind a feature flag:
//!
//! ```toml
//! [dependencies]
//! serdes-ai-models = { version = "0.1", features = ["openai", "anthropic"] }
//! ```
//!
//! Available features:
//! - `openai` (default): OpenAI API support
//! - `anthropic`: Anthropic Claude support
//! - `gemini`: Google Gemini support
//! - `groq`: Groq fast inference
//! - `mistral`: Mistral AI support
//! - `ollama`: Ollama local models
//! - `bedrock`: AWS Bedrock support
//! - `azure`: Azure OpenAI support
//! - `full`: Enable all providers
//!
//! ## Example
//!
//! ```rust,ignore
//! use serdes_ai_models::{Model, ModelRequestParameters};
//! use serdes_ai_models::openai::OpenAIChatModel;
//! use serdes_ai_core::{ModelRequest, ModelSettings};
//!
//! #[tokio::main]
//! async fn main() -> Result<(), Box<dyn std::error::Error>> {
//!     let model = OpenAIChatModel::new("gpt-4o", std::env::var("OPENAI_API_KEY")?);
//!
//!     let mut request = ModelRequest::new();
//!     request.add_user_prompt("Hello!");
//!     let settings = ModelSettings::new().temperature(0.7);
//!
//!     let response = model.request(request, Some(settings)).await?;
//!     println!("Response: {:?}", response);
//!
//!     Ok(())
//! }
//! ```

#![warn(missing_docs)]
#![deny(unsafe_code)]

pub mod error;
pub mod fallback;
pub mod model;
pub mod profile;
pub mod schema_transformer;

#[cfg(any(
    feature = "anthropic",
    feature = "antigravity",
    feature = "bedrock",
    feature = "chatgpt-oauth",
    feature = "claude-code-oauth",
    feature = "cohere",
    feature = "google",
    feature = "huggingface",
    feature = "mistral",
    feature = "ollama",
    feature = "openai",
    feature = "openrouter"
))]
fn model_http_client(timeout: Option<std::time::Duration>) -> reqwest::Client {
    // A paused runtime cannot observe server closes between calls. Expire idle
    // sockets before common server limits: Gunicorn (2 s), or uvicorn, vLLM,
    // Node and llama.cpp (5 s).
    const MODEL_HTTP_POOL_IDLE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(1);
    let mut builder = reqwest::Client::builder().pool_idle_timeout(MODEL_HTTP_POOL_IDLE_TIMEOUT);
    if let Some(timeout) = timeout {
        builder = builder.timeout(timeout);
    }
    builder.build().expect("Failed to build model HTTP client")
}

// Provider modules (feature-gated)

/// OpenAI models (GPT-4, GPT-4o, o1, etc.).
#[cfg(feature = "openai")]
#[cfg_attr(docsrs, doc(cfg(feature = "openai")))]
pub mod openai;

/// Anthropic Claude models.
#[cfg(feature = "anthropic")]
#[cfg_attr(docsrs, doc(cfg(feature = "anthropic")))]
pub mod anthropic;

/// Google Gemini models.
#[cfg(any(feature = "gemini", feature = "google"))]
#[cfg_attr(docsrs, doc(cfg(any(feature = "gemini", feature = "google"))))]
pub mod google;

/// Groq fast inference (Llama, Mixtral, Gemma).
#[cfg(feature = "groq")]
#[cfg_attr(docsrs, doc(cfg(feature = "groq")))]
pub mod groq;

/// Mistral AI models.
#[cfg(feature = "mistral")]
#[cfg_attr(docsrs, doc(cfg(feature = "mistral")))]
pub mod mistral;

/// Ollama local models.
#[cfg(feature = "ollama")]
#[cfg_attr(docsrs, doc(cfg(feature = "ollama")))]
pub mod ollama;

/// AWS Bedrock models.
#[cfg(feature = "bedrock")]
#[cfg_attr(docsrs, doc(cfg(feature = "bedrock")))]
pub mod bedrock;

/// Azure OpenAI models.
#[cfg(feature = "azure")]
#[cfg_attr(docsrs, doc(cfg(feature = "azure")))]
pub mod azure;

/// OpenRouter models (multi-provider routing).
#[cfg(feature = "openrouter")]
#[cfg_attr(docsrs, doc(cfg(feature = "openrouter")))]
pub mod openrouter;

/// HuggingFace Inference API models.
#[cfg(feature = "huggingface")]
#[cfg_attr(docsrs, doc(cfg(feature = "huggingface")))]
pub mod huggingface;

#[cfg(feature = "azure")]
pub use azure::AzureOpenAIModel;

#[cfg(feature = "openrouter")]
pub use openrouter::OpenRouterModel;

#[cfg(feature = "huggingface")]
pub use huggingface::HuggingFaceModel;

/// Cohere models (Command-R, Command-R Plus).
#[cfg(feature = "cohere")]
#[cfg_attr(docsrs, doc(cfg(feature = "cohere")))]
pub mod cohere;

#[cfg(feature = "cohere")]
pub use cohere::CohereModel;

/// ChatGPT OAuth models (Codex API with OAuth tokens).
#[cfg(feature = "chatgpt-oauth")]
#[cfg_attr(docsrs, doc(cfg(feature = "chatgpt-oauth")))]
pub mod chatgpt_oauth;

#[cfg(feature = "chatgpt-oauth")]
pub use chatgpt_oauth::ChatGptOAuthModel;

/// Claude Code OAuth models (Anthropic API with OAuth tokens).
#[cfg(feature = "claude-code-oauth")]
#[cfg_attr(docsrs, doc(cfg(feature = "claude-code-oauth")))]
pub mod claude_code_oauth;

#[cfg(feature = "claude-code-oauth")]
pub use claude_code_oauth::ClaudeCodeOAuthModel;

/// Antigravity models (Google Cloud Code API with OAuth tokens).
/// Provides access to Gemini and Claude models via Google's Antigravity API.
#[cfg(feature = "antigravity")]
#[cfg_attr(docsrs, doc(cfg(feature = "antigravity")))]
pub mod antigravity;

#[cfg(feature = "antigravity")]
pub use antigravity::AntigravityModel;

// Mock for testing
pub mod mock;
/// Provider-neutral same-model retry orchestration.
pub mod retry;
pub mod scripted;

// Re-exports
pub use error::{ModelError, ModelResult, ProviderErrorKind};
pub use fallback::{FallbackModel, RetryOn};
pub use mock::{FunctionModel, MockModel, TestModel};
pub use model::{
    BoxedModel, Model, ModelCapability, ModelRequestParameters, ModelWithMetadata,
    StreamedResponse, ToolChoice,
};
pub use profile::{
    DEFAULT_PROFILE, DEFAULT_PROMPTED_OUTPUT_TEMPLATE, ModelProfile, OutputMode,
    anthropic_claude_profile, deepseek_profile, google_gemini_profile, mistral_profile,
    openai_gpt4o_profile, openai_o1_profile, qwen_profile,
};
pub use retry::{ModelRetryExt, RetryingModel};
pub use schema_transformer::JsonSchemaTransformer;
pub use serdes_ai_retries::{RetryDecision, RetryFailure, RetryPolicy, WaitStrategy};

// Re-export provider types for convenience
#[cfg(feature = "openai")]
pub use openai::{OpenAIChatModel, OpenAIResponsesModel, ReasoningEffort, ReasoningSummary};

#[cfg(feature = "anthropic")]
pub use anthropic::AnthropicModel;

#[cfg(feature = "gemini")]
pub use google::GoogleModel as GeminiModel;

#[cfg(feature = "google")]
pub use google::GoogleModel;

#[cfg(feature = "groq")]
pub use groq::GroqModel;

#[cfg(feature = "mistral")]
pub use mistral::MistralModel;

#[cfg(feature = "ollama")]
pub use ollama::OllamaModel;

#[cfg(feature = "bedrock")]
pub use bedrock::BedrockModel;

/// Prelude for common imports.
pub mod prelude {
    pub use crate::{
        BoxedModel, FallbackModel, FunctionModel, MockModel, Model, ModelCapability, ModelError,
        ModelProfile, ModelRequestParameters, ModelResult, ModelRetryExt, RetryOn, RetryPolicy,
        RetryingModel, StreamedResponse, TestModel, ToolChoice, WaitStrategy,
    };

    #[cfg(feature = "openai")]
    pub use crate::openai::{
        OpenAIChatModel, OpenAIResponsesModel, ReasoningEffort, ReasoningSummary,
    };

    #[cfg(feature = "anthropic")]
    pub use crate::anthropic::AnthropicModel;

    #[cfg(feature = "gemini")]
    pub use crate::google::GoogleModel as GeminiModel;

    #[cfg(feature = "google")]
    pub use crate::google::GoogleModel;

    #[cfg(feature = "groq")]
    pub use crate::groq::GroqModel;

    #[cfg(feature = "mistral")]
    pub use crate::mistral::MistralModel;

    #[cfg(feature = "ollama")]
    pub use crate::ollama::OllamaModel;

    #[cfg(feature = "bedrock")]
    pub use crate::bedrock::BedrockModel;

    #[cfg(feature = "openrouter")]
    pub use crate::openrouter::OpenRouterModel;

    #[cfg(feature = "huggingface")]
    pub use crate::huggingface::HuggingFaceModel;

    #[cfg(feature = "cohere")]
    pub use crate::cohere::CohereModel;
}

/// Infer a model from a string identifier.
///
/// Format: `provider:model_name` or just `model_name` (defaults to OpenAI).
///
/// # Examples
///
/// ```ignore
/// let model = infer_model("openai:gpt-4o")?;
/// let model = infer_model("anthropic:claude-3-opus")?;
/// let model = infer_model("groq:llama-3.1-70b-versatile")?;
/// let model = infer_model("ollama:llama3.1")?;
/// ```
/// Infer a model from a string identifier.
///
/// Format: `provider:model_name` or just `model_name` (defaults to OpenAI).
///
/// # Examples
///
/// ```ignore
/// let model = infer_model("openai:gpt-4o")?;
/// let model = infer_model("anthropic:claude-3-opus")?;
/// let model = infer_model("groq:llama-3.1-70b-versatile")?;
/// let model = infer_model("ollama:llama3.1")?;
/// ```
#[cfg(feature = "openai")]
pub fn infer_model(identifier: &str) -> ModelResult<std::sync::Arc<dyn Model>> {
    use std::sync::Arc;

    let (provider, model_name) = if identifier.contains(':') {
        let parts: Vec<&str> = identifier.splitn(2, ':').collect();
        (parts[0], parts[1])
    } else {
        ("openai", identifier)
    };

    match provider {
        "openai" | "gpt" => {
            #[cfg(feature = "openai")]
            {
                let model = OpenAIChatModel::from_env(model_name)?;
                Ok(Arc::new(model) as Arc<dyn Model>)
            }
            #[cfg(not(feature = "openai"))]
            {
                Err(ModelError::Configuration(
                    "OpenAI support not enabled. Enable 'openai' feature.".to_string(),
                ))
            }
        }
        "anthropic" | "claude" => {
            #[cfg(feature = "anthropic")]
            {
                let model = AnthropicModel::from_env(model_name)?;
                Ok(Arc::new(model) as Arc<dyn Model>)
            }
            #[cfg(not(feature = "anthropic"))]
            {
                Err(ModelError::Configuration(
                    "Anthropic support not enabled. Enable 'anthropic' feature.".to_string(),
                ))
            }
        }
        #[cfg(feature = "groq")]
        "groq" => {
            let model = GroqModel::from_env(model_name)?;
            Ok(Arc::new(model) as Arc<dyn Model>)
        }
        #[cfg(feature = "mistral")]
        "mistral" => {
            let model = MistralModel::from_env(model_name)?;
            Ok(Arc::new(model) as Arc<dyn Model>)
        }
        #[cfg(feature = "ollama")]
        "ollama" => {
            let model = OllamaModel::from_env(model_name)?;
            Ok(Arc::new(model) as Arc<dyn Model>)
        }
        #[cfg(feature = "bedrock")]
        "bedrock" | "aws" => {
            let model = BedrockModel::new(model_name)?;
            Ok(Arc::new(model) as Arc<dyn Model>)
        }
        #[cfg(feature = "openrouter")]
        "openrouter" | "or" => {
            let model = OpenRouterModel::from_env(model_name)?;
            Ok(Arc::new(model) as Arc<dyn Model>)
        }
        #[cfg(feature = "huggingface")]
        "huggingface" | "hf" => {
            let model = HuggingFaceModel::from_env(model_name)?;
            Ok(Arc::new(model) as Arc<dyn Model>)
        }
        #[cfg(feature = "cohere")]
        "cohere" | "co" => {
            let model = CohereModel::from_env(model_name)?;
            Ok(Arc::new(model) as Arc<dyn Model>)
        }
        _ => Err(ModelError::Configuration(format!(
            "Unknown provider: {}. Supported: openai, anthropic, groq, mistral, ollama, bedrock, openrouter, huggingface, cohere",
            provider
        ))),
    }
}

/// Build a model with custom configuration.
///
/// This is a helper function for `serdes_ai_agent::ModelConfig` that creates
/// models with custom API keys, base URLs, and timeouts.
///
/// # Arguments
///
/// * `provider` - The provider name (e.g., "openai", "anthropic")
/// * `model_name` - The model name (e.g., "gpt-4o", "claude-3-5-sonnet-20241022")
/// * `api_key` - Optional API key (overrides environment variable)
/// * `base_url` - Optional base URL (for custom endpoints)
/// * `timeout` - Optional request timeout
pub fn build_model_with_config(
    provider: &str,
    model_name: &str,
    api_key: Option<&str>,
    base_url: Option<&str>,
    timeout: Option<std::time::Duration>,
) -> ModelResult<std::sync::Arc<dyn Model>> {
    use std::sync::Arc;

    match provider {
        "openai" | "gpt" => {
            #[cfg(feature = "openai")]
            {
                let model = if let Some(key) = api_key {
                    OpenAIChatModel::new(model_name, key)
                } else {
                    OpenAIChatModel::from_env(model_name)?
                };

                let model = if let Some(url) = base_url {
                    model.with_base_url(url)
                } else {
                    model
                };

                let model = if let Some(t) = timeout {
                    model.with_timeout(t)
                } else {
                    model
                };

                Ok(Arc::new(model) as Arc<dyn Model>)
            }
            #[cfg(not(feature = "openai"))]
            {
                let _ = (model_name, api_key, base_url, timeout);
                Err(ModelError::Configuration(
                    "OpenAI support not enabled. Enable 'openai' feature.".to_string(),
                ))
            }
        }
        "anthropic" | "claude" => {
            #[cfg(feature = "anthropic")]
            {
                let model = if let Some(key) = api_key {
                    AnthropicModel::new(model_name, key)
                } else {
                    AnthropicModel::from_env(model_name)?
                };

                let model = if let Some(url) = base_url {
                    model.with_base_url(url)
                } else {
                    model
                };

                let model = if let Some(t) = timeout {
                    model.with_timeout(t)
                } else {
                    model
                };

                Ok(Arc::new(model) as Arc<dyn Model>)
            }
            #[cfg(not(feature = "anthropic"))]
            {
                let _ = (model_name, api_key, base_url, timeout);
                Err(ModelError::Configuration(
                    "Anthropic support not enabled. Enable 'anthropic' feature.".to_string(),
                ))
            }
        }
        #[cfg(feature = "groq")]
        "groq" => {
            let model = if let Some(key) = api_key {
                GroqModel::new(model_name, key)
            } else {
                GroqModel::from_env(model_name)?
            };

            // GroqModel doesn't have with_base_url/with_timeout
            let _ = (base_url, timeout);

            Ok(Arc::new(model) as Arc<dyn Model>)
        }
        #[cfg(feature = "mistral")]
        "mistral" => {
            let model = if let Some(key) = api_key {
                MistralModel::new(model_name, key)
            } else {
                MistralModel::from_env(model_name)?
            };

            let model = if let Some(url) = base_url {
                model.with_base_url(url)
            } else {
                model
            };

            let model = if let Some(t) = timeout {
                model.with_timeout(t)
            } else {
                model
            };

            Ok(Arc::new(model) as Arc<dyn Model>)
        }
        #[cfg(feature = "ollama")]
        "ollama" => {
            let model = OllamaModel::from_env(model_name)?;

            let model = if let Some(url) = base_url {
                model.with_base_url(url)
            } else {
                model
            };

            // Ollama doesn't use API keys or timeouts in the same way
            let _ = (api_key, timeout);

            Ok(Arc::new(model) as Arc<dyn Model>)
        }
        #[cfg(feature = "google")]
        "google" | "gemini" => {
            // Google model requires an API key - no from_env helper
            let key: String = if let Some(k) = api_key {
                k.to_string()
            } else {
                std::env::var("GOOGLE_API_KEY").map_err(|_| {
                    ModelError::Configuration(
                        "Google/Gemini models require an API key. Use ModelConfig::with_api_key() \
                         or set GOOGLE_API_KEY environment variable."
                            .to_string(),
                    )
                })?
            };

            let model = GoogleModel::new(model_name, key);

            let model = if let Some(url) = base_url {
                model.with_base_url(url)
            } else {
                model
            };

            let _ = timeout; // Google model doesn't have with_timeout

            Ok(Arc::new(model) as Arc<dyn Model>)
        }
        _ => Err(ModelError::Configuration(format!(
            "Unknown or unsupported provider: '{}'. Supported providers depend on enabled features: \
             openai, anthropic, groq, mistral, ollama, google",
            provider
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mock_model() {
        let model = MockModel::new("test-model");
        assert_eq!(model.name(), "test-model");
        assert_eq!(model.system(), "mock");
    }

    #[test]
    fn test_build_model_unknown_provider() {
        let result = build_model_with_config("unknown", "model", None, None, None);
        assert!(result.is_err());
    }

    /// Setting a reasoning effort builds the Responses API model; gpt-5.1
    /// reports reasoning support only on that path.
    #[cfg(feature = "openai")]
    #[test]
    fn test_build_model_extended_reasoning_effort_selects_responses_model() {
        let config = ExtendedModelConfig::new()
            .with_api_key("test-key")
            .with_reasoning_effort("xhigh");
        let model = build_model_extended("openai", "gpt-5.1", config).unwrap();

        assert_eq!(model.name(), "gpt-5.1");
        assert!(model.profile().supports_reasoning);
    }

    /// Without a reasoning effort the openai branch keeps the chat
    /// completions model, which does not report reasoning for gpt-5.1.
    #[cfg(feature = "openai")]
    #[test]
    fn test_build_model_extended_without_reasoning_effort_keeps_chat_model() {
        let config = ExtendedModelConfig::new().with_api_key("test-key");
        let model = build_model_extended("openai", "gpt-5.1", config).unwrap();

        assert_eq!(model.name(), "gpt-5.1");
        assert!(!model.profile().supports_reasoning);
    }
}

/// Extended configuration options for model building.
///
/// This struct allows configuring advanced model features like extended thinking
/// for Claude models, reasoning effort for OpenAI reasoning models, etc.
#[derive(Debug, Clone, Default)]
pub struct ExtendedModelConfig {
    /// API key (overrides environment variable)
    pub api_key: Option<String>,
    /// Base URL for custom endpoints
    pub base_url: Option<String>,
    /// Request timeout
    pub timeout: Option<std::time::Duration>,
    /// Custom HTTP client (overrides default reqwest::Client)
    pub client: Option<reqwest::Client>,
    /// Enable extended thinking (Anthropic Claude)
    pub enable_thinking: bool,
    /// Budget for thinking tokens (Anthropic Claude)
    pub thinking_budget: Option<u64>,
    /// Reasoning effort for OpenAI reasoning models (e.g. "low", "high",
    /// "xhigh", "max"); any string is sent verbatim
    pub reasoning_effort: Option<String>,
    /// Optional same-model retry policy. Retries are disabled when omitted.
    pub retry_policy: Option<RetryPolicy>,
}

impl ExtendedModelConfig {
    /// Create a new empty config
    pub fn new() -> Self {
        Self::default()
    }

    /// Set API key
    pub fn with_api_key(mut self, key: impl Into<String>) -> Self {
        self.api_key = Some(key.into());
        self
    }

    /// Set base URL
    pub fn with_base_url(mut self, url: impl Into<String>) -> Self {
        self.base_url = Some(url.into());
        self
    }

    /// Set timeout
    pub fn with_timeout(mut self, timeout: std::time::Duration) -> Self {
        self.timeout = Some(timeout);
        self
    }

    /// Set a custom HTTP client
    pub fn with_client(mut self, client: reqwest::Client) -> Self {
        self.client = Some(client);
        self
    }

    /// Enable extended thinking with optional budget
    pub fn with_thinking(mut self, budget: Option<u64>) -> Self {
        self.enable_thinking = true;
        self.thinking_budget = budget;
        self
    }

    /// Set reasoning effort for OpenAI reasoning models.
    ///
    /// Known efforts map to named variants case-insensitively; any other
    /// string is sent to the API verbatim.
    pub fn with_reasoning_effort(mut self, effort: impl Into<String>) -> Self {
        self.reasoning_effort = Some(effort.into());
        self
    }

    /// Enable same-model retries with the supplied policy.
    pub fn with_retries(mut self, policy: RetryPolicy) -> Self {
        self.retry_policy = Some(policy);
        self
    }

    /// Explicitly disable same-model retries.
    pub fn without_retries(mut self) -> Self {
        self.retry_policy = None;
        self
    }
}

/// Build a model with extended configuration options.
///
/// This function extends `build_model_with_config` to support advanced features
/// like extended thinking for Claude models and reasoning effort for OpenAI
/// reasoning models.
///
/// # Arguments
///
/// * `provider` - The provider name (e.g., "openai", "anthropic")
/// * `model_name` - The model name (e.g., "gpt-4o", "claude-3-5-sonnet-20241022")
/// * `config` - Extended configuration options
///
/// # Example
///
/// ```rust,ignore
/// use serdes_ai_models::{build_model_extended, ExtendedModelConfig};
///
/// // Build Anthropic model with thinking enabled
/// let config = ExtendedModelConfig::new()
///     .with_api_key("sk-...")
///     .with_thinking(Some(10000));
/// let model = build_model_extended("anthropic", "claude-3-5-sonnet-20241022", config)?;
///
/// // Build OpenAI reasoning model with an effort level
/// let config = ExtendedModelConfig::new()
///     .with_api_key("sk-...")
///     .with_reasoning_effort("max");
/// let model = build_model_extended("openai", "gpt-5.1", config)?;
/// ```
pub fn build_model_extended(
    provider: &str,
    model_name: &str,
    config: ExtendedModelConfig,
) -> ModelResult<std::sync::Arc<dyn Model>> {
    use std::sync::Arc;

    let retry_policy = config.retry_policy.clone();
    let model: Arc<dyn Model> = match provider {
        "openai" | "gpt" => {
            #[cfg(feature = "openai")]
            {
                // Reasoning effort exists only on the Responses API, so an
                // effort set here selects OpenAIResponsesModel over chat
                // completions.
                if config.reasoning_effort.is_some() {
                    let model = openai_responses_model_from_config(model_name, &config)?;
                    Ok(Arc::new(model) as Arc<dyn Model>)
                } else {
                    let model = if let Some(ref key) = config.api_key {
                        OpenAIChatModel::new(model_name, key)
                    } else {
                        OpenAIChatModel::from_env(model_name)?
                    };

                    let model = if let Some(ref url) = config.base_url {
                        model.with_base_url(url)
                    } else {
                        model
                    };

                    let model = if let Some(t) = config.timeout {
                        model.with_timeout(t)
                    } else {
                        model
                    };

                    let model = if let Some(ref client) = config.client {
                        model.with_client(client.clone())
                    } else {
                        model
                    };

                    Ok(Arc::new(model) as Arc<dyn Model>)
                }
            }
            #[cfg(not(feature = "openai"))]
            {
                let _ = (model_name, config);
                Err(ModelError::Configuration(
                    "OpenAI support not enabled. Enable 'openai' feature.".to_string(),
                ))
            }
        }
        "anthropic" | "claude" => {
            #[cfg(feature = "anthropic")]
            {
                let model = if let Some(ref key) = config.api_key {
                    AnthropicModel::new(model_name, key)
                } else {
                    AnthropicModel::from_env(model_name)?
                };

                let model = if let Some(ref url) = config.base_url {
                    model.with_base_url(url)
                } else {
                    model
                };

                let model = if let Some(t) = config.timeout {
                    model.with_timeout(t)
                } else {
                    model
                };

                // Enable extended thinking if requested
                let model = if config.enable_thinking {
                    model.with_thinking(config.thinking_budget)
                } else {
                    model
                };

                let model = if let Some(ref client) = config.client {
                    model.with_client(client.clone())
                } else {
                    model
                };

                Ok(Arc::new(model) as Arc<dyn Model>)
            }
            #[cfg(not(feature = "anthropic"))]
            {
                let _ = (model_name, config);
                Err(ModelError::Configuration(
                    "Anthropic support not enabled. Enable 'anthropic' feature.".to_string(),
                ))
            }
        }
        #[cfg(feature = "groq")]
        "groq" => {
            let model = if let Some(ref key) = config.api_key {
                GroqModel::new(model_name, key)
            } else {
                GroqModel::from_env(model_name)?
            };

            let model = if let Some(ref client) = config.client {
                model.with_client(client.clone())
            } else {
                model
            };

            Ok(Arc::new(model) as Arc<dyn Model>)
        }
        #[cfg(feature = "mistral")]
        "mistral" => {
            let model = if let Some(ref key) = config.api_key {
                MistralModel::new(model_name, key)
            } else {
                MistralModel::from_env(model_name)?
            };

            let model = if let Some(ref url) = config.base_url {
                model.with_base_url(url)
            } else {
                model
            };

            let model = if let Some(t) = config.timeout {
                model.with_timeout(t)
            } else {
                model
            };

            let model = if let Some(ref client) = config.client {
                model.with_client(client.clone())
            } else {
                model
            };

            Ok(Arc::new(model) as Arc<dyn Model>)
        }
        #[cfg(feature = "ollama")]
        "ollama" => {
            let model = OllamaModel::from_env(model_name)?;

            let model = if let Some(ref url) = config.base_url {
                model.with_base_url(url)
            } else {
                model
            };

            let model = if let Some(ref client) = config.client {
                model.with_client(client.clone())
            } else {
                model
            };

            Ok(Arc::new(model) as Arc<dyn Model>)
        }
        #[cfg(feature = "google")]
        "google" | "gemini" => {
            let key: String = if let Some(k) = config.api_key {
                k
            } else {
                std::env::var("GOOGLE_API_KEY").map_err(|_| {
                    ModelError::Configuration(
                        "Google/Gemini models require an API key.".to_string(),
                    )
                })?
            };

            let model = GoogleModel::new(model_name, key);

            let model = if let Some(ref url) = config.base_url {
                model.with_base_url(url)
            } else {
                model
            };

            let model = if let Some(ref client) = config.client {
                model.with_client(client.clone())
            } else {
                model
            };

            Ok(Arc::new(model) as Arc<dyn Model>)
        }
        _ => Err(ModelError::Configuration(format!(
            "Unknown or unsupported provider: '{}'. Supported providers depend on enabled features.",
            provider
        ))),
    }?;

    Ok(match retry_policy {
        Some(policy) => Arc::new(RetryingModel::from_arc(model, policy)),
        None => model,
    })
}

/// Build the OpenAI Responses API model for the extended config, applying
/// the configured reasoning effort and shared connection options.
///
/// Returns `ModelError::Configuration` when `config.reasoning_effort` is
/// unset, because the effort is what selects the Responses API, or when
/// `config.api_key` is unset and `OPENAI_API_KEY` is absent.
#[cfg(feature = "openai")]
pub(crate) fn openai_responses_model_from_config(
    model_name: &str,
    config: &ExtendedModelConfig,
) -> ModelResult<OpenAIResponsesModel> {
    let Some(effort) = config.reasoning_effort.as_deref() else {
        return Err(ModelError::Configuration(
            "Reasoning effort is required to build a Responses API model.".to_string(),
        ));
    };

    let model = if let Some(ref key) = config.api_key {
        OpenAIResponsesModel::new(model_name, key)
    } else {
        OpenAIResponsesModel::from_env(model_name)?
    }
    .with_reasoning_effort(effort);

    let model = if let Some(ref url) = config.base_url {
        model.with_base_url(url)
    } else {
        model
    };

    let model = if let Some(t) = config.timeout {
        model.with_timeout(t)
    } else {
        model
    };

    if let Some(ref client) = config.client {
        Ok(model.with_client(client.clone()))
    } else {
        Ok(model)
    }
}
