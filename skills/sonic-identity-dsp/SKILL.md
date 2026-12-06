---
name: sonic-identity-dsp
description: Sistema para diseñar, sintetizar por DSP en Python y masterizar a 48 kHz / 24 bits identidades sonoras completas para podcasts, live streams y videos (logo tipo Netflix, fondos en bucle, música de espera, transiciones, plecas y SFX).
---

# Sonic Identity DSP

Usa esta skill cuando necesites crear desde cero la identidad sonora de un proyecto audiovisual nuevo, manteniendo coherencia entre piezas y diferenciación real entre proyectos.

## Reglas de oro

1. **Prohibido repetir "piano / teclado" por defecto:** Nunca uses el mismo timbre protagonista entre proyectos. Si un proyecto anterior ya usa piano, Rhodes o teclas, el nuevo proyecto debe explorar **otras familias instrumentales** (vientos/flautas con aire, saxofón/brass expresivo, órgano Hammond, guitarra Karplus-Strong, electrónica/house/arpegios FM o percusión melódica) y declarar explícitamente qué instrumentos quedan *prohibidos*.
2. **Especificación técnica única:** Exporta siempre en **WAV estéreo, 48 000 Hz, 24 bits (`pcm_s24le`)**, normalizado por dos pasadas con `loudnorm` (`I=-16.0:TP=-1.5:LRA=11.0:linear=true`) y `0` muestras recortadas.
3. **Bucles sin cortes ni clics:** Calcula el BPM y el número de compases para que la duración sea exacta, y renderiza la reverberación por convolución (`scipy.signal.oaconvolve`) sobre un **buffer duplicado (`2 × N`)** tomando la segunda mitad.
4. **Convención de nombres:** `NN-tipo-descripcion-corta.wav` en minúsculas con guiones dentro de `projects/<nn>-<slug>/`.
5. **Documentación, README raíz y catálogo obligatorios:**
   - Crea `projects/<nn>-<slug>/README.md` con concepto, paleta tímbrica (permitidos/prohibidos, BPM, tonalidad) y tabla de uso por pista.
   - Agrega el proyecto al árbol del `README.md` raíz y a `PROJECT_COLORS` en `update_catalog.py`.
   - Ejecuta `python3 update_catalog.py` para regenerar `catalog.js` y actualizar el conteo de tamaño total del repositorio en `README.md`.

## Piezas estándar de una identidad completa

1. **`00-logo-*.wav` (4.5–5.5 s):** Golpe/pulso inicial de atención + florecimiento armónico + motivo breve + cola natural.
2. **`01-fondo-*.wav` (60–120 s, bucle):** Cama discreta para hablar encima; sin melodía protagonista aguda ni cambios bruscos.
3. **`02-espera-*.wav` (30–40 s, bucle):** Música de sala de espera (*Starting Soon*); más rítmica y con gancho repetitivo agradable.
4. **`transicion / whoosh` (1.5–3.5 s):** Cambio de bloque o escena.
5. **`pleca / alerta / campana` (0.8–2.0 s):** Entrada de gráfica, dato clave, cita o superchat en vivo.

## Referencias

- [Paletas y motores de síntesis DSP](references/paletas-y-sintesis.md)
- [Fórmulas de bucles, masterización y verificación](references/mastering-y-bucles.md)
