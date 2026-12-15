# Music for Projects by Daury

> **Reproductor web online:** https://daurydicaprio.github.io/music-for-projects-by-daury/

Biblioteca central de identidades sonoras, música de sala de espera (*pre-stream*), fondos para voz y efectos de edición (*stingers*, *plecas*, *whooshes*) para podcasts, *live streams* y videos.

Todas las piezas finales están renderizadas en **WAV estéreo de 48 kHz / 24 bits (`pcm_s24le`)**, normalizadas a **~`-16 LUFS`** con **`0` clips**.

## Estructura del repositorio

```text
music-for-projects-by-daury/
├── projects/
│   ├── 01-daury-dicaprio/            # Marca personal, El Taller, Academia y Recursos (107 BPM)
│   ├── 02-finanzas-con-libertad/     # Educación financiera y bienestar mental (72–107 BPM)
│   ├── 03-un-inversionista/          # Inversión, mercados y estrategia (saxo/nylon, 88–96 BPM)
│   ├── 04-vibloner/                  # Tutoriales, cursos, VPS, UX/UI, IA y lives (80–108 BPM)
│   ├── 05-racionalitico/             # Política y análisis (broadcast/documental, 92–108 BPM)
│   ├── 06-racionadicto/              # Sabiduría, filosofía y reflexión (zen/cuencos/arpa, 60–80 BPM)
│   ├── 07-techdicto/                 # Tecnología, gadgets e IA (synthwave/cyber, 96–120 BPM)
│   ├── 08-sfx-edicion-y-lives/       # SFX universales para edición de video y streaming
│   └── 09-inspiracion-y-referencias/ # Pruebas de estilo y referencias musicales (107 BPM)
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
2. Configurar el entorno automáticamente con `./setup.sh` (o manualmente):
   ```bash
   ./setup.sh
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

- **Proyectos activos:** 9 (94 pistas finales en la web)
- **Tamaño de pistas finales:** 688.5 MB
- **Tamaño total del repositorio (sin `.git`/`.venv`):** 795.6 MB (77.7% del límite recomendado de 1.0 GB en GitHub / GitHub Pages)
<!-- REPO_STATS_END -->
