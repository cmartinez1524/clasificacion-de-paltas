# Data card: "Hass" Avocado Ripening Photographic Dataset

**Origen.** Xavier, P., Rodrigues, P. y Silva, C. L. M. (2024), Universidade Católica
Portuguesa, Porto. Mendeley Data V1, DOI [10.17632/3xd9n945v8.1](https://doi.org/10.17632/3xd9n945v8.1).
Fotos tomadas en abril de 2022.

**Licencia y permiso de uso.** CC BY 4.0: permite usar, modificar y redistribuir, incluso con
fines comerciales, citando a los autores. El dataset no se sube al repositorio; se descarga
desde la fuente original.

**Número de imágenes.** 14.710 fotos JPEG de 800×800 px de 478 paltas Hass, fotografiadas a
diario por ambas caras durante hasta 26 días, en tres condiciones: 10 °C (192 frutas), 20 °C
(143) y ambiente (143). Etiqueta: índice de madurez de 1 (verde) a 5 (sobremaduro), asignado
por evaluación visual experta. Clases entre 15 % y 24 % de las fotos. Se descartaron 12 filas
de la planilla sin imagen.

**División train / val / test.** Por **fruta**, no por foto, para que el modelo no reconozca
la misma palta en días seguidos: 70/15/15 de las 478 frutas, estratificado por condición de
almacenamiento (semilla 42). Resultado: 334 / 72 / 72 frutas y 10.208 / 2.240 / 2.262 fotos,
con proporciones de clase a menos de 2 puntos entre particiones.

**Sesgos conocidos.**
- Todas las fotos son de laboratorio: fondo blanco, una sola fruta centrada y luz controlada.
  Una foto de celular en una feria queda fuera de lo que el modelo vio.
- Un solo lote portugués, una sola cosecha y un solo cultivar (Hass).
- Las etiquetas son visuales y subjetivas, sin acuerdo entre evaluadores reportado; los estados
  3 a 5 se distinguen sobre todo por firmeza, que no se ve en la foto.
- La fruta refrigerada (10 °C) aporta el 60 % de las fotos y abunda en la clase 1.
- Como las paltas se cosecharon juntas, la temperatura y el día de almacenamiento ya predicen
  la madurez en el 78 % de las fotos.

Versión detallada: [`data_card_detallada.md`](data_card_detallada.md).
