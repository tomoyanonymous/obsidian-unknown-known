# obsidian-unknown-knowns

`obsidian-unknown-knowns` is a tool that builds an "implicit knowledge map" from an
Obsidian vault. It reads all your markdown notes, computes sentence
embeddings to capture semantic similarity, finds pairs of notes that are not
explicitly linked via wikilinks but are meaningfully related, arranges
those notes in a 2D plane, and emits a `.canvas` file that can be opened
directly in Obsidian. This allows you to visualize clusters of related
notes and discover hidden relationships in your knowledge base.

## Features

- **Vault scanning**: Recursively reads all `.md` files in your Obsidian
  vault and extracts wikilinks.
- **Semantic embeddings**: Uses sentence-transformers to compute
  embeddings for each note, capturing the meaning of the content.
- **Nearest neighbors**: Computes cosine similarity to find semantically
  close note pairs that are not already linked.
- **2D layout**: Projects high-dimensional embeddings into two
  dimensions using UMAP (or PCA as a fallback) so you can see clusters
  of related notes.
- **Canvas export**: Generates an Obsidian `.canvas` JSON file with
  nodes and edges representing potential connections between notes.

## Installation

This project uses [`uv`](https://github.com/astral-sh/uv) for managing
dependencies. To set up the environment and install the project, run:

```bash
# Clone the repository (once you've created it on GitHub).
git clone https://github.com/yourusername/obsidian-unknown-knowns.git
cd obsidian-unknown-knowns

# Sync dependencies. This will create a virtual environment and
# install all required packages defined in `pyproject.toml`.
uv sync
```

**Note for macOS users:** If the `uv sync` command fails while installing `umap-learn`, you may need to install `llvm@20`. If you are using Homebrew, you can install it with the following command:
```bash
brew install llvm@20
CMAKE_PREFIX_PATH="/opt/homebrew/opt/llvm@20" uv sync
```


To run the CLI:
```bash
# Optionally install development dependencies:
uv pip install .[dev]

# Run the CLI to generate a canvas from your vault
uv run obsidian-unknown-knowns --vault /path/to/your/vault --out obsidian-unknown-knowns.canvas
```

## Usage

Once installed, run the CLI with the path to your Obsidian vault and an
output path for the generated canvas:

```bash
uv run obsidian-unknown-knowns --vault ./path/to/vault --out ./obsidian-unknown-knowns.canvas
```

Options include:

- `--vault`: The root directory of your Obsidian vault (required).
- `--out`: The file path for the generated `.canvas` file (default
  `obsidian-unknown-knowns.canvas`).
- `--top-k`: How many similar-but-not-linked neighbors to consider for
  each note when building edges (default is 5).
- `--model`: Name of the sentence-transformers model to use for
  embeddings. You can change this to suit your needs.

After running the CLI, open the resulting `.canvas` file in Obsidian
and explore the clusters and suggested connections. Nodes represent
individual notes, and edges labelled "semantic-near" indicate that the
notes are semantically similar but not yet explicitly linked.

## Contributing

Contributions are welcome! Please open issues or pull requests with any
improvements or bug fixes. This project is an early prototype and can
certainly be expanded—for example, to handle more complex wikilink
patterns, improve layout stability, or serve results via an API.

## License

This project is licensed under the MIT License. See the `LICENSE` file
for details.