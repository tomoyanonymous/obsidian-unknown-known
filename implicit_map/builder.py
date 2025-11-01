"""implicit_map.builder
-----------------------

Core logic for building an "implicit knowledge" map from an Obsidian vault.

This module provides a class, :class:`ImplicitMapBuilder`, which handles
reading markdown files from an Obsidian vault, extracting existing
wikilinks, generating semantic embeddings via sentence-transformers,
identifying semantically similar note pairs that are not already linked,
reducing dimensionality to lay out notes on a 2D plane, and finally
assembling an Obsidian Canvas JSON representation of the discovered
"hidden" relationships. The resulting `.canvas` file can be opened in
Obsidian to explore clusters of notes and potential new connections.

Example usage:

    from implicit_map.builder import ImplicitMapBuilder

    builder = ImplicitMapBuilder(vault_dir="./my-vault")
    result = builder.build_canvas_file("./obsidian-unknown-knowns.canvas")
    print(f"Generated canvas with {result['notes']} notes and {result['edges']} edges")

The builder is configurable via parameters such as `top_k` for
determining how many similar neighbors to consider, `node_size` for
Canvas node sizing, `random_state` for reproducibility in layout, and
`model_name` for swapping out the embedding model.
"""

from __future__ import annotations

import json
import math
import os
import pathlib
import re
from typing import Dict, List, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer

WIKILINK_RE = re.compile(r"\[\[([^\]]+)\]\]")


class ImplicitMapBuilder:
    """Build an implicit semantic map from an Obsidian vault.

    Parameters
    ----------
    vault_dir: str
        The root directory of the Obsidian vault to scan. All `.md`
        files beneath this directory will be processed.
    top_k: int, optional
        For each note, how many similar-but-not-linked neighbors to
        consider when adding semantic edges. Defaults to 5.
    node_size: tuple of int, optional
        Width and height of the nodes on the Canvas in pixels. Defaults
        to (300, 200).
    random_state: int, optional
        Seed for random number generators used in dimensionality
        reduction. Setting this ensures reproducible layouts. Defaults
        to 42.
    max_chars: int, optional
        Maximum number of characters from each note to embed. Longer
        notes will be truncated to this length. Defaults to 4000.
    model_name: str, optional
        The name of the sentence-transformers model to use for
        embeddings. Defaults to "sentence-transformers/all-MiniLM-L6-v2".
    max_nodes: int, optional
        The maximum number of nodes to include in the generated canvas.
        If the vault contains more notes, only the most central notes
        will be kept. Defaults to 100.
    """

    def __init__(
        self,
        vault_dir: str,
        top_k: int = 5,
        node_size: Tuple[int, int] = (250, 60),
        node_height_range: Tuple[int, int] = (60, 200),
        random_state: int = 42,
        max_chars: int = 4000,
        min_chars: int = 100,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        max_nodes: int | None = 100,
        exclude_dirs: set | None = None,
        umap_min_dist: float = 0.3,
        edge_color: str | None = "2",
        similarity_threshold_min: float = 0.7,
        similarity_threshold_max: float = 0.9,
    ) -> None:
        self.vault_dir = os.path.abspath(vault_dir)
        self.top_k = top_k
        self.node_size = node_size
        self.node_height_range = node_height_range
        self.random_state = random_state
        self.max_chars = max_chars
        self.min_chars = min_chars
        self.model = SentenceTransformer(model_name)
        self.max_nodes = max_nodes
        self.exclude_dirs = exclude_dirs or {"node_modules", ".git", ".obsidian"}
        self.umap_min_dist = umap_min_dist
        self.edge_color = edge_color
        self.similarity_threshold_min = similarity_threshold_min
        self.similarity_threshold_max = similarity_threshold_max

    # ---------- Vault scanning and wikilink extraction ----------

    @staticmethod
    def _normalize_note_name(path: str) -> str:
        """Normalise a note's path to a canonical lowercase identifier.

        Obsidian notes are usually referenced by their file name without
        extension. We convert the stem to lowercase and strip whitespace
        to obtain a simple ID for internal use.

        Parameters
        ----------
        path: str
            Relative or absolute path to a markdown file.

        Returns
        -------
        str
            A lowercase canonical identifier.
        """
        stem = pathlib.Path(path).stem
        return stem.strip().lower()

    @staticmethod
    def _extract_wikilinks(md_text: str) -> List[str]:
        """Extract wikilink targets from markdown text.

        Finds all occurrences of `[[...]]` in the text. For links with
        display aliases like `[[foo|bar]]`, only the target (`foo`) is
        returned. The result is normalised to lowercase.

        Parameters
        ----------
        md_text: str
            The markdown content of a note.

        Returns
        -------
        list[str]
            A list of wikilink target names in lowercase.
        """
        out: List[str] = []
        for match in WIKILINK_RE.finditer(md_text):
            target = match.group(1).strip()
            if "|" in target:
                target = target.split("|", 1)[0].strip()
            out.append(target.lower())
        return out

    def load_vault(self) -> Dict[str, Dict]:
        """Scan the vault directory for markdown files and load their contents.

        This method reads all `.md` files under `vault_dir`, extracting
        the file's relative path, title (file stem), truncated text,
        and any wikilinks present. Notes are keyed by a canonical
        identifier derived from the file name.

        Returns
        -------
        dict
            A mapping from note ID to a dictionary containing note
            metadata and content.
        """
        notes: Dict[str, Dict] = {}
        for root, dirs, files in os.walk(self.vault_dir):
            # Exclude specified directories
            dirs[:] = [d for d in dirs if d not in self.exclude_dirs]
            for filename in files:
                if not filename.endswith(".md"):
                    continue
                full_path = os.path.join(root, filename)
                relative = os.path.relpath(full_path, self.vault_dir).replace("\\", "/")
                with open(full_path, "r", encoding="utf-8", errors="ignore") as fh:
                    text = fh.read()

                if len(text) < self.min_chars:
                    continue

                links = set(self._extract_wikilinks(text))
                canonical_id = self._normalize_note_name(relative)
                truncated = text[: self.max_chars]
                notes[canonical_id] = {
                    "path": relative,
                    "title": pathlib.Path(relative).stem,
                    "text": truncated,
                    "links": links,
                }
        return notes

    # ---------- Embedding and similarity ----------

    def embed_notes(self, notes: Dict[str, Dict]) -> Dict[str, np.ndarray]:
        """Compute sentence embeddings for each note using the chosen model.

        Parameters
        ----------
        notes: dict
            A mapping from note IDs to note metadata and content.

        Returns
        -------
        dict
            A mapping from note ID to its embedding vector.
        """
        note_ids = list(notes.keys())
        contents = [notes[nid]["text"] for nid in note_ids]
        embeddings = self.model.encode(contents, convert_to_numpy=True, show_progress_bar=False)
        return {nid: emb for nid, emb in zip(note_ids, embeddings)}

    @staticmethod
    def _cosine_sim_matrix(vecs: np.ndarray) -> np.ndarray:
        """Compute the full cosine similarity matrix for a set of vectors."""
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1e-9
        normed = vecs / norms
        return np.dot(normed, normed.T)

    def build_candidate_edges(
        self,
        notes: Dict[str, Dict],
        embeddings: Dict[str, np.ndarray],
    ) -> List[Tuple[str, str, float]]:
        """Identify semantically similar note pairs that are not yet linked.

        For each note, we find its `top_k` most similar notes based on
        cosine similarity. If two notes already reference each other
        through a wikilink, the edge is discarded. To avoid duplicate
        edges, we canonicalize pairs in lexicographic order and keep
        only the strongest score for each unique pair.

        Parameters
        ----------
        notes: dict
            Mapping of note metadata and content.
        embeddings: dict
            Mapping of note IDs to embedding vectors.

        Returns
        -------
        list of tuple
            Each tuple contains (note_a, note_b, similarity_score).
        """
        note_ids = list(notes.keys())
        vectors = np.stack([embeddings[nid] for nid in note_ids], axis=0)
        sim_matrix = self._cosine_sim_matrix(vectors)
        edges: List[Tuple[str, str, float]] = []

        for i, src_id in enumerate(note_ids):
            sims = sim_matrix[i]
            # Indices sorted by descending similarity
            sorted_indices = np.argsort(-sims)
            picked = 0
            for j in sorted_indices:
                if j == i:
                    continue
                dst_id = note_ids[j]
                # Skip if already linked (in either direction)
                if (dst_id in notes[src_id]["links"]) or (src_id in notes[dst_id]["links"]):
                    continue
                score = float(sims[j])
                edges.append((src_id, dst_id, score))
                picked += 1
                if picked >= self.top_k:
                    break
        # Deduplicate edges by treating (a,b) and (b,a) as the same
        unique: Dict[Tuple[str, str], Tuple[str, str, float]] = {}
        for a, b, s in edges:
            key = tuple(sorted([a, b]))
            if key not in unique or s > unique[key][2]:
                unique[key] = (a, b, s)
        return list(unique.values())

    # ---------- Dimensionality reduction ----------

    def _reduce_dimensionality(self, vecs: np.ndarray) -> np.ndarray:
        """Reduce high-dimensional vectors to 2D using UMAP or PCA."""
        if vecs.shape[0] == 0:
            return np.zeros((0, 2))
        if vecs.shape[0] == 1:
            return np.zeros((1, 2))
        # Try UMAP first
        try:
            import umap  # type: ignore

            reducer = umap.UMAP(
                n_components=2,
                random_state=self.random_state,
                min_dist=self.umap_min_dist,
            )
            coords = reducer.fit_transform(vecs)
            return coords
        except Exception:
            pass
        # Fall back to PCA
        try:
            from sklearn.decomposition import PCA  # type: ignore

            pca = PCA(n_components=2, random_state=self.random_state)
            coords = pca.fit_transform(vecs)
            return coords
        except Exception as e:
            raise RuntimeError(
                "Failed to perform dimensionality reduction. Ensure `umap-learn` or"
                " `scikit-learn` is installed."
            ) from e

    def compute_layout(self, embeddings: Dict[str, np.ndarray]) -> Dict[str, Tuple[float, float]]:
        """Compute 2D coordinates for each note based on its embedding."""
        note_ids = list(embeddings.keys())
        if not note_ids:
            return {}
        vecs = np.stack([embeddings[nid] for nid in note_ids], axis=0)
        raw2d = self._reduce_dimensionality(vecs)  # (N,2)
        xs = raw2d[:, 0]
        ys = raw2d[:, 1]

        def normalize(arr: np.ndarray, scale: float = 1500.0) -> np.ndarray:
            lo = float(np.min(arr))
            hi = float(np.max(arr))
            if math.isclose(lo, hi):
                return np.zeros_like(arr)
            return (arr - lo) / (hi - lo) * (2 * scale) - scale

        norm_x = normalize(xs, scale=2500.0)
        norm_y = normalize(ys, scale=2500.0)
        coords: Dict[str, Tuple[float, float]] = {}
        for nid, x, y in zip(note_ids, norm_x, norm_y):
            coords[nid] = (float(x), float(y))
        return coords

    # ---------- Canvas generation ----------

    def build_canvas_json(
        self,
        notes: Dict[str, Dict],
        coords: Dict[str, Tuple[float, float]],
        edges: List[Tuple[str, str, float]],
    ) -> Dict:
        """Assemble the Obsidian Canvas JSON structure."""
        nodes_json = []

        all_lens = [len(note.get("title", "")) for note in notes.values()]
        min_len = min(all_lens) if all_lens else 0
        max_len = max(all_lens) if all_lens else 1
        min_h, max_h = self.node_height_range

        for nid, note in notes.items():
            x, y = coords.get(nid, (0.0, 0.0))

            title_len = len(note.get("title", ""))
            if max_len > min_len:
                ratio = (title_len - min_len) / (max_len - min_len)
                height = min_h + ratio * (max_h - min_h)
            else:
                height = self.node_size[1]

            node_obj = {
                "id": nid,
                "type": "file",
                "file": note["path"],  # relative to vault
                "x": x,
                "y": y,
                "width": self.node_size[0],
                "height": height,
            }
            nodes_json.append(node_obj)
        edges_json = []
        edge_id_counter = 0
        for a, b, score in edges:
            edge_data = {
                "id": f"edge_{edge_id_counter}",
                "fromNode": a,
                "toNode": b,
            }
            if self.edge_color:
                edge_data["color"] = self.edge_color
            # if self.show_edge_labels:
            #     edge_data["label"] = f"semantic-near (cos={score:.2f}, not linked yet)"
            edges_json.append(edge_data)
            edge_id_counter += 1
        return {"nodes": nodes_json, "edges": edges_json}

    # ---------- Top-level API ----------

    def build_canvas_file(self, output_path: str) -> Dict[str, object]:
        """Generate a Canvas file from the vault and write it to disk.

        This orchestrates the entire pipeline: scanning the vault,
        embedding notes, finding candidate edges, computing layout,
        constructing the JSON, and writing it to `output_path`.

        Parameters
        ----------
        output_path: str
            File path where the `.canvas` JSON should be written.

        Returns
        -------
        dict
            Summary information containing the number of notes, number
            of edges, and the path of the written file.
        """
        notes = self.load_vault()
        if len(notes) == 0:
            raise RuntimeError("No markdown files found in the provided vault.")

        embeddings = self.embed_notes(notes)
        cand_edges = self.build_candidate_edges(notes, embeddings)

        # Filter out nodes that have no edges
        nodes_with_edges = set()
        for a, b, _ in cand_edges:
            nodes_with_edges.add(a)
            nodes_with_edges.add(b)

        # If max_nodes is specified, further filter by edge count
        if self.max_nodes is not None and len(nodes_with_edges) > self.max_nodes:
            edge_counts = {nid: 0 for nid in nodes_with_edges}
            for a, b, _ in cand_edges:
                edge_counts[a] += 1
                edge_counts[b] += 1
            
            # Sort nodes by edge count descending
            sorted_nodes = sorted(nodes_with_edges, key=lambda nid: edge_counts[nid], reverse=True)
            
            # Keep only the top N nodes
            final_node_ids = set(sorted_nodes[:self.max_nodes])
        else:
            final_node_ids = nodes_with_edges

        # Filter notes, embeddings, and edges to the final set of nodes
        final_notes = {nid: notes[nid] for nid in final_node_ids}
        final_embeddings = {nid: embeddings[nid] for nid in final_node_ids}
        final_edges = [(a, b, s) for a, b, s in cand_edges if a in final_node_ids and b in final_node_ids]

        coords = self.compute_layout(final_embeddings)
        canvas_json = self.build_canvas_json(final_notes, coords, final_edges)
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as fh:
            json.dump(canvas_json, fh, ensure_ascii=False, indent=2)
        return {
            "notes": len(final_notes),
            "edges": len(final_edges),
            "output": output_path,
        }