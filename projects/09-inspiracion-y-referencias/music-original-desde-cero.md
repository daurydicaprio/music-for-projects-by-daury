# music-original-desde-cero

[Escuchar la interpretación nueva](music-original-desde-cero.wav) · [Comparar con la versión aprobada](music-original-rehecha.wav) · [Abrir el generador](../../scripts/music_original_desde_cero.py)

**Para editar en Audacity** · [Carpeta con los 13 FLAC](audacity-desde-cero/) · [Lista de pistas LOF](audacity-desde-cero/abrir-en-audacity.lof) · [Marcas de escucha](audacity-desde-cero/escucha.txt) · [Las 16 notas principales](audacity-desde-cero/melodia.txt) · [Partitura detallada en CSV](audacity-desde-cero/partitura.csv)

La composición y el ritmo proceden de la referencia. Esta interpretación se genera íntegramente en Python. Durante la transcripción se analizaron la grabación y la versión aprobada para estimar las notas, la afinación, los ataques y el volumen relativo de los instrumentos. Los timbres son aproximaciones diseñadas para esta versión.

El generador contiene una partitura y sintetizadores. **Puede producir el WAV sin tener acceso a ningún archivo de audio.** Se reutilizaron las fórmulas del bajo, el bombo y el cuerpo de la caja de la versión aprobada. El resto de la instrumentación se programó para esta interpretación.

## Cómo localizar la nota que parece alargarse

Empieza por **0,285–0,613 s**. La pista 06 toca un Mi5 de 253 ms. A los 0,462 s entra otro Mi5 en la pista 07a, cuando al primero aún le quedan 76 ms. El segundo termina 75 ms después del primero. Los dos ataques pueden percibirse como una sola nota larga. Es una hipótesis que se puede probar sin modificar el WAV.

1. Crea un proyecto vacío. Usa **Archivo → Importar → Audio** (`Ctrl+Mayús+I` en Linux) y selecciona juntos los 13 archivos `.flac` de [audacity-desde-cero](audacity-desde-cero/). Quedarán alineados desde el segundo cero como pistas separadas en una sola ventana. Seleccionar los FLAC desde **Archivo → Abrir** puede abrir un proyecto por archivo. Para cargar la lista de una vez, selecciona únicamente `abrir-en-audacity.lof` en el diálogo de importación y conserva los FLAC en la misma carpeta. [Importar audio](https://manual.audacityteam.org/man/file_menu_import.html) · [Guía de listas LOF](https://manual.audacityteam.org/man/lof_files.html).
2. Usa **Archivo → Importar → Etiquetas** para añadir [escucha.txt](audacity-desde-cero/escucha.txt). Puedes importar [melodia.txt](audacity-desde-cero/melodia.txt) como segunda pista de etiquetas. Ambas usan segundos desde el inicio del audio. [Guía de etiquetas](https://manual.audacityteam.org/man/importing_and_exporting_labels.html).
3. Reproduce el primer segundo en bucle. Silencia **07a-Respuesta-Mi5** y vuelve a activarla. Si la nota sigue sonando larga, prueba por separado **07b-Respuesta-Mi4**, **05-Cuerdas** y **04-Teclado**. Para identificar la melodía por sí sola, usa **Solo** en 06.
4. Si encuentras la voz, guarda una copia del proyecto y usa la [herramienta de envolvente](https://manual.audacityteam.org/man/envelope_tool.html) para bajar suavemente el final de esa nota. Conserva la duración de la pista para que las demás sigan sincronizadas. Puedes dejar la mezcla tal como está si prefieres el sonido original.

Usa **Archivo → Guardar proyecto** para reunir las pistas y las etiquetas en un solo archivo editable `.aup3`. [Guardar un proyecto de Audacity](https://manual.audacityteam.org/man/file_menu_save_project.html).

La sesión cubre **una vuelta completa de 8,96 s**. El WAV de 3:35,04 contiene 24 vueltas idénticas. Para llevar un cambio a toda la pieza, exporta los 8,96 s completos y repite esa vuelta 23 veces más. Hay sonidos que cruzan el final del bucle, por lo que conviene escuchar también la unión.

### Dónde escuchar en la primera vuelta

| Tiempo desde el inicio | Qué ocurre | Pista que conviene aislar |
|---|---|---|
| 0,462–0,538 · 2,705–2,781 · 4,948–5,024 · 7,191–7,267 s | Dos Mi5 se superponen 76 ms en el primer pulso de cada compás | 06 y 07a |
| 1,588 · 3,831 · 6,074 · 8,317 s | La pandereta entra unos 5 ms después de una respuesta en Mi5 | 10 y 07a |
| 2,273 · 4,516 · 6,759 s | Campana en La5 de 196 ms | 07c |
| 4,209 y 8,695 s | El Si4 baja ligeramente de afinación durante la nota. La pandereta empieza 4 ms antes | 06 y 10 |
| 7,008–7,174 s | Mi5, Fa5 y Fa♯5 coinciden en el acompañamiento. Pueden producir una vibración áspera | 05 |
| 8,135–8,314 s | Mi5 con la intensidad más alta de la frase, 111 | 06 |
| 8,598 · 8,691 · 8,877 s | Tres golpes del remate de pandereta | 10 |
| 8,872–8,960 y 0–0,063 s | El último Mi5 de respuesta continúa al principio del bucle | 07a |

## Instrumentos y pistas de Audacity

El generador usa diez grupos. Para poder editar los adornos sin silenciar todo el grupo 07, se separaron sus cuatro partes. Los 13 FLAC son estéreo de 48 kHz y 24 bits. Ya incluyen el nivel de mezcla y el ambiente de cada parte. Deja la ganancia a 0 dB y el panorama centrado al abrirlos.

| Pista | Grupo del código | Qué se escucha |
|---|---|---|
| 01 Bajo | `bass` | Bajo sintetizado con fundamental y tres armónicos |
| 02 Bombo | `kick` | Golpe grave que desciende hacia 49 Hz |
| 03 Caja | `shell` | Cuerpo de la caja que desciende hacia 181 Hz |
| 04 Teclado | `chords` | Acordes de teclado eléctrico y notas pulsadas |
| 05 Cuerdas | `strings` | Acompañamiento sostenido y ataques de cuerda pulsada |
| 06 Melodía | `tune` | Las 16 notas principales, con ligera caída de afinación |
| 07a Respuesta Mi5 | `grace / answer` | Mi5 de 151 ms, unos 659 Hz |
| 07b Respuesta Mi4 | `grace / answer` | Mi4 de 107 ms, unos 330 Hz, entra 2 ms después del Mi5 |
| 07c Campana La5 | `grace / bell` | Campanilla de unos 880 Hz |
| 07d Adornos | `grace / reed, pick` | Notas de teclado y cuerda que completan las respuestas |
| 08 Palmadas y ataques | `hits` | Palmadas, ataque de madera, bordona y rasgueo apagado |
| 09 Charles | `hats` | Golpes agudos cortos y aperturas más largas |
| 10 Pandereta | `fills` | Acentos metálicos y remates |

## La frase de cuatro compases

El bucle dura 8,96 segundos en 4/4, con un tempo medio de 107,14 BPM. El bombo marca los cuatro pulsos y la caja con palmada acentúa el segundo y el cuarto. La melodía entra a contratiempo, unos 285 ms después de cada pulso.

La afinación de referencia es La4 = 440 Hz. El pulso interno sigue 107 BPM con ligeras anticipaciones. La duración exacta del bucle da una media de 107,143 BPM. El estilo de referencia es funk / nu-disco y el centro tonal estimado es Fa♯ menor.

Cada número entre paréntesis es la intensidad de la nota en el generador. Se divide por 100 antes de mezclar el grupo. Por ejemplo, 111 equivale a un factor de 1,11. Las duraciones incluyen el desvanecimiento programado de la voz, antes de las reflexiones de la sala.

| Compás | Bajo | Primer contratiempo | Segundo | Tercero | Cuarto |
|---|---|---|---|---|---|
| 1 | Re2 · 73,12 Hz | Mi5 (100) | Do♯5 (87) | Mi5 (106) | Do♯5 (80) |
| 2 | Mi2 · 82,13 Hz | Mi5 (84) | Do♯5 (60) | Mi5 (96) | Si4 (79) |
| 3 | Fa♯1 · 45,95 Hz | Mi5 (80) | Do♯5 (66) | Mi5 (97) | Do♯5 (72) |
| 4 | Do♯2 · 69,15 Hz | Mi5 (76) | Do♯5 (78) | Mi5 (111) | Si4 (84) |
| Duración | | 253 ms | 221 ms | 179 ms | 155 ms |

La [partitura CSV](audacity-desde-cero/partitura.csv) recoge los 368 eventos de teclado, cuerdas, melodía y adornos. Incluye pista, compás, pulso, inicio, final, duración, nota, número MIDI e intensidad. Si el final supera los 8,96 s, la cola continúa al inicio. El bajo y la batería se programan por separado.

Los acordes combinan un teclado de lengüeta sintetizado, notas pulsadas y una capa de sonido sostenido. Las respuestas agudas usan un timbre de campana. La percusión combina osciladores, resonancias y ruido filtrado para imitar golpes de madera, palmadas, charles y pandereta.

## Editar y volver a generar

En el [script](../../scripts/music_original_desde_cero.py), `SCORE` contiene los 16 pulsos. Cada fila especifica el grupo, el instrumento, el retardo y la duración en milisegundos, seguidos de pares de nota MIDI e intensidad. `PATCHES` controla el timbre y `LEVELS` ajusta el volumen de cada grupo. Las funciones `foundation` y `percussion` contienen los patrones de bajo y batería.

Para generar otra copia desde la raíz del proyecto, con NumPy, SciPy y FFmpeg instalados, usa un nombre libre. El generador protege los archivos existentes.

```sh
.venv/bin/python scripts/music_original_desde_cero.py --output /tmp/mi-interpretacion.wav
```

## Comprobaciones

Se ejecutó el generador en el proyecto y también en una carpeta que solo contenía el script, con Python en modo aislado. Los dos WAV resultaron idénticos byte por byte en este entorno.

| Medición | Resultado |
|---|---|
| Archivo | WAV PCM estéreo, 48 kHz, 24 bits |
| Duración | 3 min 35,04 s, 24 repeticiones completas |
| Sonoridad integrada | −14,0 LUFS |
| Pico real máximo | −3,2 dBTP |

Ambas versiones están al mismo nivel de sonoridad integrada para facilitar la comparación. En los primeros nueve segundos se escucha la frase entera, incluido el remate de percusión del cuarto compás.
