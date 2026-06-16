//! openchode standalone binary. Thin wrapper over the `openchode`
//! library: parse CLI/env, load config, serve. The same library powers the
//! `OpenCHODE` subcommand.

use clap::Parser;
use openchode::Gateway;

#[derive(Parser, Debug)]
#[command(
    name = "openchode",
    version,
    about = "OpenCHODE — multi-protocol LLM gateway (Claude Code / Codex / opencode)"
)]
struct Cli {
    /// Path to the TOML config file.
    #[arg(
        short,
        long,
        default_value = "config.toml",
        env = "OPENCHODE_CONFIG"
    )]
    config: String,
    /// Override the listen host from config.
    #[arg(long)]
    host: Option<String>,
    /// Override the listen port from config.
    #[arg(long)]
    port: Option<u16>,
}

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let cli = Cli::parse();

    let mut gw = match Gateway::load(&cli.config) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("openchode: config error: {e}");
            std::process::exit(1);
        }
    };
    if let Some(h) = cli.host {
        gw.server.host = h;
    }
    if let Some(p) = cli.port {
        gw.server.port = p;
    }
    let (host, port) = (gw.server.host.clone(), gw.server.port);

    if let Err(e) = openchode::serve(gw, &host, port).await {
        eprintln!("openchode: server error: {e}");
        std::process::exit(1);
    }
}
