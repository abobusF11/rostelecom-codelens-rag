"""
CodeLens RAG — AST-based code indexer.

Parses Python source files using the `ast` module and extracts
semantically meaningful chunks (functions, classes, methods).
Each chunk is enriched with contextual information (file path,
imports, parent class docstring) to improve embedding quality.

Chunk ID format:  {relative_path}:{name}:{start_line}
Method format:    {relative_path}:{ClassName.method_name}:{start_line}
"""
import ast
import re
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from src.config import CODE_DIR, REPO_ROOT


@dataclass
class CodeChunk:
    """A single indexed code fragment."""
    chunk_id: str
    file_path: str          # relative path from repo root
    name: str               # function / Class / Class.method
    chunk_type: str          # "function" | "class" | "method"
    start_line: int
    end_line: int
    source_code: str         # raw source of the chunk
    docstring: Optional[str] # extracted docstring
    enriched_text: str       # code + context for embedding
    parent_class: Optional[str] = None


def _get_docstring(node: ast.AST) -> Optional[str]:
    """Extract docstring from a function/class node, if present."""
    return ast.get_docstring(node)


def _extract_imports(source: str) -> str:
    """Extract top-level import lines from a module source."""
    lines = []
    for line in source.splitlines():
        stripped = line.strip()
        if stripped.startswith(("import ", "from ")):
            lines.append(stripped)
    return "\n".join(lines)


def _extract_references(code: str) -> List[str]:
    """Extract cross-references from code: function calls, attribute accesses.

    This captures patterns like `settings.ACCESS_TOKEN_EXPIRE_MINUTES`,
    `user_crud.authenticate_user()`, `training_plan_crud.get_one()`, etc.
    """
    refs = set()
    # Dotted attribute access: obj.attr or obj.method()
    for match in re.finditer(r'(\w+)\.(\w+)', code):
        obj, attr = match.groups()
        if obj not in ('self', 'cls', 'db', 'log', 'e', 'f', 'str', 'int',
                       'dict', 'list', 'set', 'True', 'False', 'None'):
            refs.add(f"{obj}.{attr}")
    # Direct function calls: func_name(
    for match in re.finditer(r'(?<!\.)(\w+)\s*\(', code):
        name = match.group(1)
        if name not in ('print', 'len', 'str', 'int', 'float', 'dict',
                         'list', 'set', 'type', 'isinstance', 'range',
                         'enumerate', 'zip', 'sorted', 'min', 'max',
                         'super', 'sum', 'round', 'abs', 'any', 'all',
                         'if', 'for', 'while', 'return', 'raise',
                         'not', 'and', 'or', 'in'):
            refs.add(name)
    return sorted(refs)


def _enrich(
    code: str,
    rel_path: str,
    name: str,
    chunk_type: str,
    imports: str,
    parent_class_name: Optional[str] = None,
    parent_docstring: Optional[str] = None,
) -> str:
    """Build enriched text for embedding: context + cross-refs + code."""
    parts = [f"# File: {rel_path}"]
    if imports:
        parts.append(f"# Imports:\n{imports}")
    if parent_class_name:
        parts.append(f"# Class: {parent_class_name}")
    if parent_docstring:
        parts.append(f'# Class docstring: """{parent_docstring}"""')
    # Cross-references help connect related chunks across modules
    refs = _extract_references(code)
    if refs:
        parts.append(f"# References: {', '.join(refs)}")
    parts.append(code)
    return "\n\n".join(parts)


def _node_source(lines: List[str], node: ast.AST) -> str:
    """Extract source code for an AST node."""
    start = node.lineno - 1
    end = node.end_lineno
    chunk_lines = lines[start:end]
    # Dedent to remove leading whitespace (for methods inside classes)
    return textwrap.dedent("\n".join(chunk_lines))


def extract_chunks_from_file(
    py_file: Path,
    repo_root: Path = REPO_ROOT,
) -> List[CodeChunk]:
    """Parse a single Python file and return all code chunks."""
    rel_path = py_file.relative_to(repo_root).as_posix()
    source = py_file.read_text(encoding="utf-8", errors="replace")

    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    lines = source.splitlines()
    imports = _extract_imports(source)
    chunks: List[CodeChunk] = []

    for node in ast.iter_child_nodes(tree):
        # ── Top-level function ────────────────────────────────────────
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            code = _node_source(lines, node)
            doc = _get_docstring(node)
            chunk_id = f"{rel_path}:{node.name}:{node.lineno}"
            enriched = _enrich(code, rel_path, node.name, "function", imports)
            chunks.append(CodeChunk(
                chunk_id=chunk_id,
                file_path=rel_path,
                name=node.name,
                chunk_type="function",
                start_line=node.lineno,
                end_line=node.end_lineno,
                source_code=code,
                docstring=doc,
                enriched_text=enriched,
            ))

        # ── Class ─────────────────────────────────────────────────────
        elif isinstance(node, ast.ClassDef):
            class_code = _node_source(lines, node)
            class_doc = _get_docstring(node)
            class_id = f"{rel_path}:{node.name}:{node.lineno}"
            enriched_class = _enrich(
                class_code, rel_path, node.name, "class", imports,
            )
            chunks.append(CodeChunk(
                chunk_id=class_id,
                file_path=rel_path,
                name=node.name,
                chunk_type="class",
                start_line=node.lineno,
                end_line=node.end_lineno,
                source_code=class_code,
                docstring=class_doc,
                enriched_text=enriched_class,
            ))

            # ── Methods inside the class ──────────────────────────────
            for item in ast.iter_child_nodes(node):
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    method_code = _node_source(lines, item)
                    method_doc = _get_docstring(item)
                    method_name = f"{node.name}.{item.name}"
                    method_id = f"{rel_path}:{method_name}:{item.lineno}"
                    enriched_method = _enrich(
                        method_code, rel_path, method_name, "method",
                        imports, node.name, class_doc,
                    )
                    chunks.append(CodeChunk(
                        chunk_id=method_id,
                        file_path=rel_path,
                        name=method_name,
                        chunk_type="method",
                        start_line=item.lineno,
                        end_line=item.end_lineno,
                        source_code=method_code,
                        docstring=method_doc,
                        enriched_text=enriched_method,
                        parent_class=node.name,
                    ))

    return chunks


def index_codebase(
    code_dir: Path = CODE_DIR,
    repo_root: Path = REPO_ROOT,
) -> List[CodeChunk]:
    """Index all Python files in the codebase directory.

    Returns a flat list of CodeChunk objects covering every function,
    class, and method found under *code_dir*.
    """
    all_chunks: List[CodeChunk] = []
    py_files = sorted(code_dir.rglob("*.py"))

    for py_file in py_files:
        file_chunks = extract_chunks_from_file(py_file, repo_root)
        all_chunks.extend(file_chunks)

    return all_chunks


# ── CLI helper ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    chunks = index_codebase()
    print(f"Indexed {len(chunks)} chunks from {CODE_DIR}")
    for c in chunks[:10]:
        print(f"  {c.chunk_id}  [{c.chunk_type}]  lines {c.start_line}-{c.end_line}")
