# Fórmulas de Bucles, Masterización y Verificación

## 1. Compases exactos para bucles sin cortes (4/4)

Para que un bucle de `T` segundos cierre en compases enteros exactos:

$$\text{BPM} = \frac{240 \times \text{compases}}{T}$$

Ejemplos probados en este repositorio:
- `60.0 s` exactos: `64 BPM` (16 compases), `68 BPM` (17 compases), `92 BPM` (23 compases), `96 BPM` (24 compases), `104 BPM` (26 compases), `112 BPM` (28 compases), `116 BPM` (29 compases).
- `30.0 s` exactos: `72 BPM` (9 compases), `96 BPM` (12 compases), `104 BPM` (13 compases).
- `120.0 s` exactos: `72 BPM` (36 compases), `80 BPM` (40 compases).

## 2. Masterización a 48 kHz / 24 bits (`ffmpeg`)

1. Medición (pasada 1):
   ```bash
   ffmpeg -y -i input.wav -af "loudnorm=I=-16.0:TP=-1.5:LRA=11.0:print_format=json" -f null -
   ```
2. Exportación lineal sin bombeo (pasada 2):
   ```bash
   ffmpeg -y -i input.wav -af "loudnorm=I=-16.0:TP=-1.5:LRA=11.0:measured_I=...:measured_TP=...:measured_LRA=...:measured_thresh=...:offset=...:linear=true" -ar 48000 -ac 2 -c:a pcm_s24le output.wav
   ```

## 3. Verificación obligatoria

- `ffprobe`: `codec_name=pcm_s24le`, `sample_rate=48000`, `channels=2`, `bits_per_raw_sample=24`.
- `ebur128` + `astats`: `Number of clipped samples: 0`, `Peak <= -1.0 dBFS`, `I` cercano a `-16.0 LUFS`.
- **Fase y bucles:** Correlación estéreo L/R positiva (`corr >= 0.5` en pistas musicales, nunca negativa) y salto en borde de bucle `|x[-1] - x[0]| < 0.03`.
