# 09 — Inspiración y Referencias (107 BPM)

Carpeta de **referencias musicales, grabaciones originales y variantes de estudio** a ~107 BPM (`107.14 BPM`) usadas como base rítmica, tímbrica y armónica para inspirar pistas de proyectos (como *El Taller* de Daury DiCaprio y *Finanzas Con Libertad*).

## Paleta sonora y análisis de la referencia original (`musica.m4a`)

- **Tempo exacto del original:** `107.143 BPM` (bucle de 4 compases = `8.9600 s`)
- **Progresión armónica real (1 acorde por compás):** `Dmaj9 -> E6/9 -> F#m9 -> C#7`
- **Bolsillo rítmico original:** *French-Touch / Nu-Disco Offbeat* — bombo *four-on-the-floor* (`1, 2, 3, 4`) + caja/clap seca en `2` y `4` con bombeo *sidechain*, y golpes principales de piano eléctrico, piano de estudio, guitarra funk Stratocaster y *open disco hi-hat* (`psshh!`) en los contratiempos **`1&, 2&, 3&, 4&`**.

## Catálogo de piezas

| Archivo | Descripción |
| :--- | :--- |
| `01_funk_organo_107bpm.wav` | Boceto inicial funk con órgano a 107 BPM |
| `02_funk_guitarra_rhodes_107bpm.wav` | Boceto inicial funk con guitarra y Rhodes a 107 BPM |
| `03_pop_chill_marimba_107bpm.wav` | Boceto inicial pop chill con marimba a 107 BPM |
| `04_musica_original_limpia.wav` | Extracto corto de 18 s de la grabación original con teléfono |
| `musica.m4a` | Grabación original completa de referencia (3:40, fuente para el análisis de 22 ciclos) |
| `music-original-desde-cero.wav` | Nueva interpretación instrumental generada 100% desde cero en Python (`scripts/music_original_desde_cero.py`) a partir de una partitura de 4 compases (`107.143 BPM`, 368 notas) |
| `music-original-groove-sincronizado.wav` | Interpretación 100% desde cero en Python (`scripts/music_original_groove_sincronizado.py`) con micro-bolsillo sincronizado por pulso en la melodía, ataque de brillo suavizado (sin campana seca), cuerdas controladas y pandereta afinada (`107.143 BPM`, 4 compases × 24 vueltas) |
| `05-variante-funk-piano-strat-107bpm-loop.wav` | Variante rescatada de estudio: Funk Piano + Guitarra Stratocaster + Clavinet (`107 BPM`, `E -> F#m7 -> A6 -> C#7 -> D -> E`, bucle 16 compases) |
| `06-recreacion-exacta-original-offbeat-disco-loop.wav` | Recreación fiel 1:1 de `musica.m4a` desde cero (`107.14 BPM`, `Dmaj9 -> E6/9 -> F#m9 -> C#7`, bolsillo offbeat `1&, 2&, 3&, 4&`, charles disco abierto y sidechain, bucle 16 compases) |
| `07-variante-fiel-rhodes-hammond-warm-loop.wav` | Variante fiel cálida con Fender Rhodes + Órgano Hammond B3 + Strat suave (`107.14 BPM`, ideal para hablar encima en directos, bucle 16 compases) |
| `08-variante-fiel-clavinet-guitar-funk-loop.wav` | Variante fiel energética con Doble Guitarra Strat + Hohner Clavinet D6 + Poly-Synth (`107.14 BPM`, ideal para sala de espera o intro, bucle 16 compases) |
| `09-variante-fiel-nu-disco-sincopado-loop.wav` | Variante fiel Nu-Disco con síncopa `1.0 + 2.&` sobre la misma progresión `Dmaj9 -> E6/9 -> F#m9 -> C#7` (`107.14 BPM`, bucle 16 compases) |
