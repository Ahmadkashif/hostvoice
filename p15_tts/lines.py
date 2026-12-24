"""The Spanish lines every voice reads, written for an invented podcast.

What it is: 10 dev lines for choosing settings, 40 test lines for the score,
and the demo paragraph in both languages. Lines with numbers carry a spoken
form written by hand, so the normalizer never checks its own work.
Why it exists in a voice agent: a voice that reads plain sentences well can
still fail on a price. The test has to include what the show really says.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

DEMO_ENGLISH = ("Welcome back to the show. Today I want to tell you about a small bakery at the end of a long street. "
                "For years, nobody outside the town knew about it. Then one driver told his friends.")
DEMO_SPANISH = ("Bienvenidos de nuevo al programa. Hoy quiero hablarles de una pequeña panadería al final de una calle larga. "
                "Durante años, nadie fuera del pueblo la conocía. Luego, un conductor se lo contó a sus amigos.")


@dataclass(frozen=True)
class Line:
    key: str
    kind: str           # plain, numbers, long or chat
    text: str
    spoken: str = ""    # by hand, only where it differs from the text

    @property
    def reference(self) -> str:
        return self.spoken or self.text


DEV = [Line(f"dev{i:02d}", *row) for i, row in enumerate([
    ("plain", "La lluvia empezó justo cuando cerramos la puerta."),
    ("plain", "Mi abuela guardaba las recetas en una caja de zapatos."),
    ("plain", "El mercado abre temprano y huele a café."),
    ("plain", "Nadie recuerda quién pintó la pared de azul."),
    ("numbers", "Vendieron 340 panes en 2 horas.", "Vendieron trescientos cuarenta panes en dos horas."),
    ("numbers", "La entrada cuesta $4.50 y el café, $2.", "La entrada cuesta cuatro dólares con cincuenta centavos y el café, dos dólares."),
    ("numbers", "Nos vemos el 14/3 a las 19:15.", "Nos vemos el catorce de marzo a las diecinueve y quince."),
    ("long", "Cuando por fin llegamos a la costa, después de tres días de viaje y dos ruedas pinchadas, el mar estaba tan tranquilo que parecía un espejo."),
    ("chat", "¿En serio? ¡No me lo puedo creer!"),
    ("chat", "Bueno, pues eso, que al final salió bien."),
])]

TEST = [Line(f"test{i:02d}", *row) for i, row in enumerate([
    ("plain", "El tren sale de la estación antes del amanecer."),
    ("plain", "Mi vecino toca la guitarra todas las noches."),
    ("plain", "La historia comienza en un pueblo junto al río."),
    ("plain", "Los pescadores vuelven cuando cambia el viento."),
    ("plain", "Encontré una carta vieja dentro del libro."),
    ("plain", "El jardín necesita agua y un poco de paciencia."),
    ("plain", "Ella aprendió a cocinar mirando a su padre."),
    ("plain", "La ciudad parece otra después de la tormenta."),
    ("plain", "Guardamos silencio hasta que terminó la canción."),
    ("plain", "El camino sube despacio entre los árboles."),
    ("plain", "Una buena pregunta cambia toda la conversación."),
    ("plain", "Los niños corrieron hacia la plaza."),
    ("plain", "El reloj de la torre dejó de funcionar en invierno."),
    ("plain", "Nuestra invitada escribe novelas de misterio."),
    ("plain", "La mesa estaba puesta, pero nadie llegó."),
    ("numbers", "El episodio dura 47 minutos.", "El episodio dura cuarenta y siete minutos."),
    ("numbers", "Este mes nos escucharon 21.500 personas.", "Este mes nos escucharon veintiún mil quinientas personas."),
    ("numbers", "El micrófono costó $89.99 en una tienda pequeña.", "El micrófono costó ochenta y nueve dólares con noventa y nueve centavos en una tienda pequeña."),
    ("numbers", "Grabamos el 12/10/2026 a las 18:30.", "Grabamos el doce de octubre de dos mil veintiséis a las dieciocho y treinta."),
    ("numbers", "El 63% de los oyentes prefiere la mañana.", "El sesenta y tres por ciento de los oyentes prefiere la mañana."),
    ("numbers", "La Dra. Molina vive a 3,5 km del estudio.", "La doctora Molina vive a tres coma cinco kilómetros del estudio."),
    ("numbers", "Es el 3.º programa de la temporada.", "Es el tercer programa de la temporada."),
    ("numbers", "Compraron la casa por 1.200.000 €.", "Compraron la casa por un millón doscientos mil euros."),
    ("numbers", "El libro tiene 231 páginas y 14 mapas.", "El libro tiene doscientas treinta y una páginas y catorce mapas."),
    ("numbers", "Nació en 1987 y se mudó a EE. UU. en 2004.", "Nació en mil novecientos ochenta y siete y se mudó a Estados Unidos en dos mil cuatro."),
    ("long", "Cuando mi abuelo abrió la tienda, en una esquina donde nadie quería alquilar, todos pensaron que cerraría antes del verano, y sin embargo sigue abierta."),
    ("long", "Lo que más me sorprendió no fue el silencio del desierto, sino la cantidad de estrellas que aparecieron en cuanto apagamos las luces del coche."),
    ("long", "Si alguna vez han intentado hacer pan en casa, saben que la masa tiene su propio carácter, y que el calor de la cocina importa tanto como la receta."),
    ("long", "Durante meses buscamos a la persona que había dejado las flores en la estación, hasta que una tarde, sin decir nada, se sentó a nuestro lado."),
    ("long", "Hay quien dice que una historia termina cuando se cierra el libro, pero yo creo que termina mucho después, cuando dejamos de contarla."),
    ("chat", "Hola a todos, qué alegría estar aquí otra vez."),
    ("chat", "A ver, espera, ¿cómo que no había nadie?"),
    ("chat", "Claro, claro, eso mismo pensé yo."),
    ("chat", "¡Qué barbaridad! ¿Y qué hiciste entonces?"),
    ("chat", "Pues mira, la verdad es que no lo sé."),
    ("chat", "Vamos a hacer una pausa muy corta."),
    ("chat", "Si les gustó el programa, cuéntenselo a un amigo."),
    ("chat", "Oye, ¿y tú crees que volverán a abrir?"),
    ("chat", "No se vayan, que ahora viene lo mejor."),
    ("chat", "Gracias por escuchar, y hasta la semana que viene."),
])]


def lines_hash(lines: list[Line]) -> str:
    """Changes if any word of the set changes. Recorded before the test runs."""
    rows = [[line.key, line.kind, line.text, line.spoken] for line in lines]
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False).encode()).hexdigest()[:16]
