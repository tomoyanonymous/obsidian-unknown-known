"""Command-line interface for generating an implicit knowledge map.

This module defines a CLI entry point that allows users to run the
implicit knowledge map generator directly from the command line. The
CLI accepts arguments such as the vault directory, output file path,
and other optional parameters, instantiates an :class:`ImplicitMapBuilder`,
and triggers the map generation. When installed via pip or uv, this
module is exposed as the `obsidian-unknown-knowns` console script defined in
pyproject.toml.
"""

import argparse

from .builder import ImplicitMapBuilder


def main() -> None:
    """Entry point for the obsidian-unknown-knowns CLI."""
    parser = argparse.ArgumentParser(
        description="Generate an implicit semantic map (.canvas) from an Obsidian vault."
    )
    parser.add_argument(
        "--vault",
        required=True,
        help="Path to the root of the Obsidian vault.",
    )
    parser.add_argument(
        "--out",
        default="obsidian-unknown-knowns.canvas",
        help="Path to the output canvas file (defaults to obsidian-unknown-knowns.canvas).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of nearest neighbors to consider for each note.",
    )
    parser.add_argument(
        "--model",
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="SentenceTransformer model to use for embeddings.",
    )
    parser.add_argument(
        "--max-nodes",
        type=int,
        default=100,
        help="Maximum number of nodes to include in the map.",
    )
    parser.add_argument(
        "--exclude-dirs",
        nargs="+",
        default=["node_modules", ".git", ".obsidian"],
        help="Directories to exclude from scanning.",
    )
    parser.add_argument(
        "--umap-min-dist",
        type=float,
        default=0.3,
        help="UMAP min_dist parameter to control node spacing.",
    )
    args = parser.parse_args()
    builder = ImplicitMapBuilder(
        vault_dir=args.vault,
        top_k=args.top_k,
        model_name=args.model,
        max_nodes=args.max_nodes,
        exclude_dirs=set(args.exclude_dirs),
        umap_min_dist=args.umap_min_dist,
    )
    result = builder.build_canvas_file(args.out)
    print(
        f"Generated canvas with {result['notes']} notes and {result['edges']} edges at {result['output']}"
    )


if __name__ == "__main__":
    main()