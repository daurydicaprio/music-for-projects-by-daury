#!/usr/bin/env python3
"""Scans projects/* in music-for-projects-by-daury and generates catalog.js."""

import json
import re
import subprocess
import wave
from datetime import datetime, timezone
from pathlib import Path

AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".aac"}
ROOT = Path(__file__).resolve().parent
PROJECTS_DIR = ROOT / "projects"

PROJECT_COLORS = {
    "01-daury-dicaprio": "#eab308",
    "02-finanzas-con-libertad": "#10b981",
    "03-un-inversionista": "#14b8a6",
    "04-vibloner": "#ec4899",
    "05-racionalitico": "#f59e0b",
    "06-racionadicto": "#8b5cf6",
    "07-techdicto": "#06b6d4",
    "08-sfx-edicion-y-lives": "#ef4444",
    "09-inspiracion-y-referencias": "#64748b",
}


def format_size(num_bytes: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if num_bytes < 1024.0:
            return f"{num_bytes:.1f} {unit}" if unit != "B" else f"{num_bytes} B"
        num_bytes /= 1024.0
    return f"{num_bytes:.1f} TB"


def read_wav_duration(file_path: Path) -> float:
    if file_path.suffix.lower() == ".wav":
        try:
            with wave.open(str(file_path), "rb") as w:
                frames = w.getnframes()
                rate = w.getframerate()
                return frames / float(rate) if rate > 0 else 0.0
        except Exception:
            return 0.0
    try:
        res = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(file_path)],
            capture_output=True, text=True, check=True,
        )
        return float(res.stdout.strip())
    except Exception:
        return 0.0


def format_duration(seconds: float) -> str:
    if seconds <= 0:
        return "0:00"
    total = int(round(seconds))
    m, s = divmod(total, 60)
    return f"{m}:{s:02d}"


def infer_category(project_id: str, stem: str) -> str:
    s = stem.lower()
    if "referencia" in project_id:
        return "referencia"
    if "sfx" in project_id:
        return "sfx"
    if "espera" in s:
        return "espera"
    if "fondo" in s or "groove" in s or "reto" in s or "loop" in s:
        return "fondo"
    if "logo" in s or "intro" in s or "outro" in s:
        return "logo"
    return "sfx"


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
            cleaned = re.sub(r"\*\*(.*?)\*\*", r"\1", line).replace("`", "")
            desc_lines.append(cleaned)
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


def get_git_ignored(paths: list[Path]) -> set[Path]:
    """Returns subset of paths that are ignored by git (.gitignore)."""
    if not paths:
        return set()
    rel_list = [str(p.relative_to(ROOT)) for p in paths]
    try:
        res = subprocess.run(
            ["git", "check-ignore", "--stdin"],
            cwd=str(ROOT),
            input="\n".join(rel_list) + "\n",
            capture_output=True,
            text=True,
        )
        return {(ROOT / line.strip()).resolve() for line in res.stdout.splitlines() if line.strip()}
    except Exception:
        return set()


def build_catalog() -> dict:
    projects = []
    total_files = 0
    total_bytes = 0

    if not PROJECTS_DIR.is_dir():
        raise FileNotFoundError(f"No se encontró la carpeta {PROJECTS_DIR}")

    all_candidates = [
        fp
        for entry in PROJECTS_DIR.iterdir()
        if entry.is_dir() and not entry.name.startswith(".")
        for fp in entry.iterdir()
        if fp.is_file() and fp.suffix.lower() in AUDIO_EXTENSIONS
    ]
    ignored = get_git_ignored(all_candidates)

    for entry in sorted(PROJECTS_DIR.iterdir(), key=lambda p: p.name.lower()):
        if not entry.is_dir() or entry.name.startswith("."):
            continue

        meta = parse_project_readme(entry / "README.md")
        tracks = []

        for file_path in sorted(entry.iterdir(), key=lambda p: p.name.lower()):
            if file_path.is_file() and file_path.suffix.lower() in AUDIO_EXTENSIONS:
                if file_path.resolve() in ignored:
                    continue
                stat = file_path.stat()
                dur_s = read_wav_duration(file_path)
                total_files += 1
                total_bytes += stat.st_size
                tracks.append(
                    {
                        "name": file_path.stem,
                        "filename": file_path.name,
                        "ext": file_path.suffix.lower().lstrip("."),
                        "path": f"projects/{entry.name}/{file_path.name}",
                        "note": meta["trackNotes"].get(file_path.name, ""),
                        "category": infer_category(entry.name, file_path.stem),
                        "isLoop": "loop" in file_path.stem.lower(),
                        "durationSec": round(dur_s, 2),
                        "durationFormatted": format_duration(dur_s),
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


def update_readme_stats(catalog: dict) -> None:
    """Updates the repository size & quota summary in the root README.md."""
    readme_path = ROOT / "README.md"
    if not readme_path.is_file():
        return

    # Total tracked/project working size (excluding .git, .venv and git-ignored local files)
    all_files = [
        p
        for p in ROOT.rglob("*")
        if p.is_file() and ".git" not in p.parts and ".venv" not in p.parts
    ]
    ignored_all = get_git_ignored(all_files)
    work_bytes = sum(p.stat().st_size for p in all_files if p.resolve() not in ignored_all)
    limit_gb = 1024 * 1024 * 1024
    pct = (work_bytes / limit_gb) * 100.0

    block = (
        "<!-- REPO_STATS_START -->\n"
        "## Tamaño del repositorio\n\n"
        f"- **Proyectos activos:** {len(catalog['projects'])} ({catalog['totalTracks']} pistas finales en la web)\n"
        f"- **Tamaño de pistas finales:** {catalog['totalSizeFormatted']}\n"
        f"- **Tamaño total del repositorio (sin `.git`/`.venv`):** {format_size(work_bytes)} "
        f"({pct:.1f}% del límite recomendado de 1.0 GB en GitHub / GitHub Pages)\n"
        "<!-- REPO_STATS_END -->"
    )

    content = readme_path.read_text(encoding="utf-8")
    pattern = re.compile(r"<!-- REPO_STATS_START -->.*?<!-- REPO_STATS_END -->", re.DOTALL)
    if pattern.search(content):
        new_content = pattern.sub(block, content)
    else:
        new_content = content.rstrip() + "\n\n" + block + "\n"
    readme_path.write_text(new_content, encoding="utf-8")


def main() -> None:
    catalog = build_catalog()
    js_path = ROOT / "catalog.js"
    js_content = f"window.SOUND_CATALOG = {json.dumps(catalog, ensure_ascii=False, indent=2)};\n"
    js_path.write_text(js_content, encoding="utf-8")
    update_readme_stats(catalog)

    index_path = ROOT / "index.html"
    if index_path.is_file():
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
        idx_txt = index_path.read_text(encoding="utf-8")
        idx_new = re.sub(
            r'(<script src="catalog\.js(?:\?v=[^"]*)?"></script>|\?v=[0-9]{14})',
            lambda m: f'<script src="catalog.js?v={stamp}"></script>' if m.group(0).startswith("<script") else f"?v={stamp}",
            idx_txt,
        )
        if idx_new != idx_txt:
            index_path.write_text(idx_new, encoding="utf-8")

    print(
        f"Catálogo actualizado: {catalog['totalTracks']} sonidos en "
        f"{len(catalog['projects'])} proyectos ({catalog['totalSizeFormatted']})."
    )


if __name__ == "__main__":
    main()
