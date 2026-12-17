use caramel_2::{CaramelEngine, Options};
use clap::Parser;
use std::path::PathBuf;

#[derive(Parser)]
#[command(about = "Synthesize English speech with Caramel-2")]
struct Cli {
    text: String,
    #[command(flatten)]
    options: Options,
    /// File name inside generations/ or an absolute path
    #[arg(short, long)]
    output: Option<PathBuf>,
}
fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    cli.options.validate(&cli.text)?;
    let r = CaramelEngine::new()?.generate(&cli.text, &cli.options, cli.output.as_deref())?;
    println!(
        "Saved {} ({:.2}s audio in {:.2}s)",
        r.path.display(),
        r.duration,
        r.elapsed
    );
    Ok(())
}
