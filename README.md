# Music for Projects by Daury

Biblioteca central de identidades sonoras, música de sala de espera (*pre-stream*), fondos para voz y efectos de edición (*stingers*, *plecas*, *whooshes*) para podcasts, *live streams* y videos.

Todas las piezas finales están renderizadas en **WAV estéreo de 48 kHz / 24 bits (`pcm_s24le`)**, normalizadas a **~`-16 LUFS`** con **`0` clips**.

## Estructura del repositorio

```text
music-for-projects-by-daury/
├── projects/
│   ├── 01-finanzas-con-libertad/     # Educación financiera y bienestar mental (72–107 BPM)
│   ├── 02-techdicto/                 # Tecnología, gadgets e IA (synthwave/cyber, 96–120 BPM)
│   ├── 03-racionalitico/             # Política y análisis (broadcast/documental, 92–108 BPM)
│   ├── 04-racionadicto/              # Sabiduría, filosofía y reflexión (zen/cuencos/arpa, 60–80 BPM)
│   ├── 05-edicion-y-lives/           # SFX universales para edición de video y streaming
│   ├── 06-referencias-groove-107bpm/ # Pruebas de estilo groove funk/pop a 107 BPM
│   ├── 07-vibloner/                  # Tutoriales, cursos, VPS, UX/UI, IA y lives (80–108 BPM)
│   └── 08-daury-dicaprio/            # Marca personal, El Taller, Academia y Recursos (107 BPM)
├── scripts/                          # Generadores DSP en Python + masterización con ffmpeg
├── skills/
│   └── sonic-identity-dsp/           # Skill y referencias para replicar este sistema en nuevos proyectos
├── index.html                        # Reproductor web de la biblioteca (por proyecto + descarga)
├── catalog.js                        # Catálogo autogenerado para index.html
└── update_catalog.py                 # Regenera catalog.js desde projects/*/README.md y .wav
```

Cada carpeta dentro de `projects/` incluye su propio `README.md` con la paleta sonora, reglas e inventario de uso.

## Biblioteca web

Para abrir la biblioteca localmente:
```bash
python3 -m http.server 8000
```
Y cada vez que agregues o modifiques pistas, actualiza el catálogo antes de hacer commit:
```bash
python3 update_catalog.py
```

## Requisitos y uso rápido

1. Instalar `uv` y `ffmpeg` (con soporte `libebur128` / `loudnorm`).
2. Crear entorno y dependencias:
   ```bash
   uv venv .venv
   uv pip install --python .venv/bin/python numpy scipy
   ```
3. Generar y masterizar:
   ```bash
   .venv/bin/python scripts/generate_v2_library.py
   .venv/bin/python scripts/master_all_packs.py
   ```

## Cómo crear la identidad de un proyecto nuevo

Consulta la skill en [skills/sonic-identity-dsp/SKILL.md](skills/sonic-identity-dsp/SKILL.md) y sus guías en [skills/sonic-identity-dsp/references/](skills/sonic-identity-dsp/references/).

<!-- REPO_STATS_START -->
## Tamaño del repositorio

- **Proyectos activos:** 8 (67 pistas finales en la web)
- **Tamaño de pistas finales:** 428.2 MB
- **Tamaño total del repositorio (sin `.git`/`.venv`):** 535.1 MB (52.3% del límite recomendado de 1.0 GB en GitHub / GitHub Pages)
<!-- REPO_STATS_END -->
