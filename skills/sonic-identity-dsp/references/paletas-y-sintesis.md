# Paletas Tímbricas y Motores DSP por Tipo de Proyecto

| Perfil del Proyecto | Tempo típico | Tonalidad / Modo | Motores DSP recomendados | Instrumentos a evitar |
| :--- | :--- | :--- | :--- | :--- |
| **Bienestar / Finanzas personales** (`FinanzasConLibertad`) | 72–104 BPM | Mayor (`F`, `G`) con `maj7` | Piano de fieltro suave, guitarra Karplus-Strong, Rhodes cálido, shaker tenue | Batería agresiva, supersaws brillantes |
| **Tecnología / IA / Gadgets** (`Techdicto`) | 96–120 BPM | Menor / Dórico (`Am`, `Cm`) | `synth_supersaw_pad`, `synth_fm_bell`, `synth_synth_bass`, `synth_ekick`, `synth_tick` | Piano de fieltro, guitarra acústica folclórica |
| **Política / Datos / Periodismo** (`Racionalitico`) | 92–108 BPM | Menor armónica/natural (`Dm`) | `synth_bowed_strings`, `synth_marimba`, `synth_timpani`, `synth_tick` | Pads lo-fi suaves, campanas zen |
| **Filosofía / Sabiduría / Reflexión** (`Racionadicto`) | 60–80 BPM | Dórico / Lidio (`D Dorian`, `G`) | `synth_singing_bowl`, `synth_harp`, dron de cuerdas, `synth_whoosh` suave | Bombo electrónico, arpegios synth rápidos |
| **Tutoriales / Cursos / Maker** (`VIBLONER`) | 80–108 BPM | Mayor (`Abmaj9` / `Fm9`) | `synth_crystal_keys`, `synth_wood_pluck`, `synth_air_pad`, `synth_round_sub` | Supersaws agresivos, timbales de tensión |
| **Marca Personal / El Taller** (`Daury DiCaprio`) | 84–107 BPM | Mayor (`Emaj9` / `C#m9`) | `rhodes_chord` (trémolo), `fingered_bass`, `guitar_stab`, `warm_bell` | Supersaws cyber, cuencos zen |
| **Inversión / Mercados** (`Un Inversionista`) | 88–96 BPM | Menor (`Dm9` / `Bbmaj7`) | `synth_tenor_sax`, `synth_nylon_guitar`, `synth_upright_bass`, `synth_brass_swell` | Piano, Rhodes, supersaws cyber |

## Motores DSP alternativos (para NO caer siempre en piano/teclas)

1. **Flauta traversa / Viento con aire:**
   - Senoide + 2.º/3.º armónico suaves con **vibrato LFO (4.5–5.5 Hz)** de entrada retardada + **ruido de aliento filtrado en banda (`1.5–4.0 kHz`)** en el ataque y cuerpo.
2. **Saxofón / Brass cálido expresivo:**
   - Onda diente de sierra o *waveshaping* `tanh(k * sin)` pasando por un **filtro paso-bajo resonante dinámico** (el cutoff abre en el ataque y cae en el sostén) + vibrato + pequeño *pitch glide* inicial (`-2%` a `0%` en 35 ms).
3. **Órgano Hammond / Drawbars:**
   - Suma aditiva pura de armónicos de órgano (`0.5f`, `1f`, `1.5f`, `2f`, `3f`, `4f`) sin decaimiento de piano + *key-click* de 4 ms al inicio + efecto Leslie (modulación estéreo de fase/amplitud a `1.2 Hz` / `6 Hz`).
4. **Electrónica (Deep House / UK Garage / Synthwave):**
   - Bajo *pluck* con envolvente exponencial en el cutoff del filtro (`2200 Hz -> 180 Hz` en 180 ms), *sidechain* bombeado al bombo (`1 - 0.7 * exp(-t/0.12)`), arpegios FM/pulse y *filter sweeps*.
5. **Guitarras y cuerdas pulsadas (Karplus-Strong / Nylon / Funk):**
   - Línea de retardo con filtro promedio en el lazo (`scipy.signal.lfilter`) y excitación por ruido filtrado para evitar el timbre sintético de teclado.

## Notas de rendimiento en Python (`scipy`)

- **Karplus-Strong en C:** Nunca iteres muestra por muestra en Python. Usa `scipy.signal.lfilter([1.0], a, x)` con los coeficientes de retardo fraccionario en `a[N]`, `a[N+1]`, `a[N+2]`.
- **Reverberación rápida sin pérdida de fase:** Usa `scipy.signal.oaconvolve` con una respuesta al impulso Mid/Side (`mid ± 0.45 * side`), `~12 ms` de pre-delay y **normaliza cada canal del IR por su energía L2 (`np.sqrt(np.sum(ir[:, ch]**2))`)**, nunca por `max(abs(ir))`, para que la cola no opaque la señal seca ni genere correlación estéreo negativa.
