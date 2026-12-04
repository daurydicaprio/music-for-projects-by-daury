# Paletas Tímbricas y Motores DSP por Tipo de Proyecto

| Perfil del Proyecto | Tempo típico | Tonalidad / Modo | Motores DSP recomendados | Instrumentos a evitar |
| :--- | :--- | :--- | :--- | :--- |
| **Bienestar / Finanzas personales** (`FinanzasConLibertad`) | 72–104 BPM | Mayor (`F`, `G`) con `maj7` | Piano de fieltro suave, guitarra Karplus-Strong, Rhodes cálido, shaker tenue | Batería agresiva, supersaws brillantes |
| **Tecnología / IA / Gadgets** (`Techdicto`) | 96–120 BPM | Menor / Dórico (`Am`, `Cm`) | `synth_supersaw_pad`, `synth_fm_bell`, `synth_synth_bass`, `synth_ekick`, `synth_tick` | Piano de fieltro, guitarra acústica folclórica |
| **Política / Datos / Periodismo** (`Racionalitico`) | 92–108 BPM | Menor armónica/natural (`Dm`) | `synth_bowed_strings`, `synth_marimba`, `synth_timpani`, `synth_tick` | Pads lo-fi suaves, campanas zen |
| **Filosofía / Sabiduría / Reflexión** (`Racionadicto`) | 60–80 BPM | Dórico / Lidio (`D Dorian`, `G`) | `synth_singing_bowl`, `synth_harp`, dron de cuerdas, `synth_whoosh` suave | Bombo electrónico, arpegios synth rápidos |

## Notas de rendimiento en Python (`scipy`)

- **Karplus-Strong en C:** Nunca iteres muestra por muestra en Python. Usa `scipy.signal.lfilter([1.0], a, x)` con los coeficientes de retardo fraccionario en `a[N]`, `a[N+1]`, `a[N+2]`.
- **Reverberación rápida:** Usa `scipy.signal.oaconvolve` con una respuesta al impulso estéreo de ruido filtrado exponencial en lugar de bancos IIR de retardos largos.
