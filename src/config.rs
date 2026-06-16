//! Configuration loading and model-name routing.
//!
//! The on-disk TOML deserializes into [`RawConfig`]; we then resolve env-var
//! credentials and compile the route globs once into a [`Gateway`] used at
//! request time.

use globset::{Glob, GlobMatcher};
use serde::Deserialize;
use std::collections::HashMap;

/// Upstream wire protocol a backend speaks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Wire {
    /// OpenAI `/v1/chat/completions` (ollama, llama.cpp, vLLM, OpenAI, ...).
    Openai,
    /// Anthropic `/v1/messages`.
    Anthropic,
}

#[derive(Debug, Deserialize)]
pub struct ServerCfg {
    #[serde(default = "default_host")]
    pub host: String,
    #[serde(default = "default_port")]
    pub port: u16,
    /// Optional shared secret clients must present. None => accept any key.
    #[serde(default)]
    pub api_key: Option<String>,
}

fn default_host() -> String {
    "127.0.0.1".to_string()
}
fn default_port() -> u16 {
    8080
}

impl Default for ServerCfg {
    fn default() -> Self {
        Self {
            host: default_host(),
            port: default_port(),
            api_key: None,
        }
    }
}

#[derive(Debug, Deserialize)]
pub struct BackendCfg {
    pub name: String,
    pub wire: Wire,
    pub base_url: String,
    /// Literal upstream credential.
    #[serde(default)]
    pub api_key: Option<String>,
    /// Name of an env var to read the upstream credential from at startup.
    #[serde(default)]
    pub api_key_env: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct RouteCfg {
    /// Glob matched against the requested model name (e.g. `claude-*`, `*`).
    #[serde(rename = "match")]
    pub pattern: String,
    /// Name of the backend to route to.
    pub backend: String,
    /// Optional: rewrite the model name sent upstream.
    #[serde(default)]
    pub model: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct RawConfig {
    #[serde(default)]
    pub server: ServerCfg,
    #[serde(default, rename = "backend")]
    pub backends: Vec<BackendCfg>,
    #[serde(default, rename = "route")]
    pub routes: Vec<RouteCfg>,
}

/// A backend with its credential resolved and base_url normalized.
#[derive(Debug, Clone)]
pub struct Backend {
    pub name: String,
    pub wire: Wire,
    pub base_url: String,
    pub api_key: Option<String>,
}

/// A compiled route.
#[derive(Debug)]
pub struct Route {
    pub matcher: GlobMatcher,
    pub backend: String,
    pub model: Option<String>,
}

/// The runtime routing table: backends keyed by name + ordered routes.
#[derive(Debug)]
pub struct Gateway {
    pub server: ServerCfg,
    pub backends: HashMap<String, Backend>,
    pub routes: Vec<Route>,
    /// Concrete model ids surfaced by `GET /v1/models` (literal route patterns
    /// plus any rewrite targets).
    pub model_ids: Vec<String>,
}

/// Outcome of resolving a model name against the routing table.
pub struct Resolved<'a> {
    pub backend: &'a Backend,
    /// The model name to actually send upstream (after any rewrite).
    pub model: String,
}

impl Gateway {
    /// Load + validate config from a TOML file path.
    pub fn load(path: &str) -> Result<Self, String> {
        let text =
            std::fs::read_to_string(path).map_err(|e| format!("reading config {path}: {e}"))?;
        let raw: RawConfig =
            toml::from_str(&text).map_err(|e| format!("parsing config {path}: {e}"))?;
        Self::from_raw(raw)
    }

    pub fn from_raw(raw: RawConfig) -> Result<Self, String> {
        if raw.backends.is_empty() {
            return Err("config has no [[backend]] entries".to_string());
        }
        if raw.routes.is_empty() {
            return Err("config has no [[route]] entries".to_string());
        }

        let mut backends = HashMap::new();
        for b in raw.backends {
            let api_key = match (&b.api_key, &b.api_key_env) {
                (Some(k), _) => Some(k.clone()),
                (None, Some(env)) => match std::env::var(env) {
                    Ok(v) if !v.is_empty() => Some(v),
                    _ => {
                        tracing::warn!(
                            backend = %b.name,
                            env = %env,
                            "api_key_env is unset/empty; backend will rely on client passthrough"
                        );
                        None
                    }
                },
                (None, None) => None,
            };
            let base_url = b.base_url.trim_end_matches('/').to_string();
            backends.insert(
                b.name.clone(),
                Backend {
                    name: b.name,
                    wire: b.wire,
                    base_url,
                    api_key,
                },
            );
        }

        let mut routes = Vec::with_capacity(raw.routes.len());
        let mut model_ids: Vec<String> = Vec::new();
        for r in raw.routes {
            if !backends.contains_key(&r.backend) {
                return Err(format!(
                    "route `{}` references unknown backend `{}`",
                    r.pattern, r.backend
                ));
            }
            // Surface concrete (non-glob) model names for /v1/models.
            let is_glob = r.pattern.contains(['*', '?', '[', ']']);
            if !is_glob && !model_ids.contains(&r.pattern) {
                model_ids.push(r.pattern.clone());
            }
            if let Some(m) = &r.model {
                if !model_ids.contains(m) {
                    model_ids.push(m.clone());
                }
            }
            let matcher = Glob::new(&r.pattern)
                .map_err(|e| format!("invalid route glob `{}`: {e}", r.pattern))?
                .compile_matcher();
            routes.push(Route {
                matcher,
                backend: r.backend,
                model: r.model,
            });
        }

        Ok(Self {
            server: raw.server,
            backends,
            routes,
            model_ids,
        })
    }

    /// First route whose glob matches `model` wins.
    pub fn resolve(&self, model: &str) -> Option<Resolved<'_>> {
        for route in &self.routes {
            if route.matcher.is_match(model) {
                let backend = self.backends.get(&route.backend)?;
                let model = route.model.clone().unwrap_or_else(|| model.to_string());
                return Some(Resolved { backend, model });
            }
        }
        None
    }
}
