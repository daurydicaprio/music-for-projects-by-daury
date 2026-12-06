#!/usr/bin/env python3
"""Scans projects/* in music-for-projects-by-daury and generates catalog.js."""

import json
import re
from datetime import datetime, timezone
from pathlib import Path

AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".aac"}
ROOT = Path(__file__).resolve().parent
PROJECTS_DIR = ROOT / "projects"

PROJECT_COLORS = {
    "01-finanzas-con-libertad": "#10b981",
    "02-techdicto": "#06b6d4",
    "03-racionalitico": "#f59e0b",
    "04-racionadicto": "#8b5cf6",
    "05-edicion-y-lives": "#ef4444",
    "06-referencias-groove-107bpm": "#64748b",
    "07-vibloner": "#ec4899",
}


def format_size(num_bytes: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if num_bytes < 1024.0:
            return f"{num_bytes:.1f} {unit}" if unit != "B" else f"{num_bytes} B"
        num_bytes /= 1024.0
    return f"{num_bytes:.1f} TB"


def parse_project_readme(readme_path: Path) -> dict:
    """Extracts title, summary, palette bullets, and track notes from a project's README.md."""
    info = {"title": "", "description": "", "palette": [], "trackNotes": {}}
    if not readme_path.is_file():
        return info

    lines = readme_path.read_text(encoding="utf-8").splitlines()
    section = ""
    desc_lines = []

    for raw in lines:
        line = raw.strip()
        if line.startswith("# ") and not info["title"]:
            info["title"] = line[2:].strip()
            section = "intro"
            continue
        if line.startswith("## "):
            section = line[3:].strip().lower()
            continue

        if section == "intro" and line and not line.startswith("*("):
            desc_lines.append(re.sub(r"\*\*(.*?)\*\*", r"\1", line))
        elif "paleta" in section and line.startswith("- "):
            clean = re.sub(r"\*\*(.*?)\*\*", r"\1", line[2:].strip())
            clean = clean.replace("`", "")
            info["palette"].append(clean)
        elif "catálogo" in section and line.startswith("|") and "`" in line:
            parts = [p.strip() for p in line.strip("|").split("|")]
            if len(parts) >= 2:
                fname = parts[0].strip("` ")
                note = re.sub(r"\*(.*?)\*", r"\1", parts[1].strip())
                info["trackNotes"][fname] = note

    info["description"] = " ".join(desc_lines)
    return info


def build_catalog() -> dict:
    projects = []
    total_files = 0
    total_bytes = 0

    if not PROJECTS_DIR.is_dir():
        raise FileNotFoundError(f"No se encontró la carpeta {PROJECTS_DIR}")

    for entry in sorted(PROJECTS_DIR.iterdir(), key=lambda p: p.name.lower()):
        if not entry.is_dir() or entry.name.startswith("."):
            continue

        meta = parse_project_readme(entry / "README.md")
        tracks = []

        for file_path in sorted(entry.iterdir(), key=lambda p: p.name.lower()):
            if file_path.is_file() and file_path.suffix.lower() in AUDIO_EXTENSIONS:
                stat = file_path.stat()
                total_files += 1
                total_bytes += stat.st_size
                tracks.append(
                    {
                        "name": file_path.stem,
                        "filename": file_path.name,
                        "ext": file_path.suffix.lower().lstrip("."),
                        "path": f"projects/{entry.name}/{file_path.name}",
                        "note": meta["trackNotes"].get(file_path.name, ""),
                        "sizeBytes": stat.st_size,
                        "sizeFormatted": format_size(stat.st_size),
                    }
                )

        if not tracks:
            continue

        label = meta["title"] or entry.name.replace("-", " ").title()
        projects.append(
            {
                "id": entry.name,
                "label": label,
                "description": meta["description"] or f"Archivos de audio del proyecto {label}.",
                "palette": meta["palette"],
                "color": PROJECT_COLORS.get(entry.name, "#38bdf8"),
                "count": len(tracks),
                "tracks": tracks,
            }
        )

    return {
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "totalTracks": total_files,
        "totalSizeBytes": total_bytes,
        "totalSizeFormatted": format_size(total_bytes),
        "projects": projects,
    }


def main() -> None:
    catalog = build_catalog()
    js_path = ROOT / "catalog.js"
    js_content = f"window.SOUND_CATALOG = {json.dumps(catalog, ensure_ascii=False, indent=2)};\n"
    js_path.write_text(js_content, encoding="utf-8")
    print(
        f"Catálogo actualizado: {catalog['totalTracks']} sonidos en "
        f"{len(catalog['projects'])} proyectos ({catalog['totalSizeFormatted']})."
    )


if __name__ == "__main__":
    main()
