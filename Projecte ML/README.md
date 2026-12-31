Actua com un Enginyer de Dades Sènior i Quant Developer especialitzat en models predictius d'esports. El meu objectiu és auditar i refactoritzar aquest repositori (un bot de Machine Learning que prediu el nombre d'aces en partits d'ATP per detectar valor a les línies de cases d'apostes com Winamax).

Abans d'editar o crear cap fitxer, explora tot el repositori i executa una auditoria en dues fases. Presenta'm primer un informe detallat amb el pla de canvis i espera la meva confirmació abans d'aplicar la refactorització.

### FASE 1: Auditoria de dades i detecció d'errors

Analitza el pipeline d'extracció, neteja, enginyeria de característiques (feature engineering) i entrenament per identificar:

1. **Data Leakage (Fugues de dades):** Comprova si alguna variable utilitzada per entrenar o predir conté informació que només se sap un cop acabat el partit (per exemple, estadístiques consolidades del propi partit, durada real del matx o quotes de tancament no disponibles prèviament).
2. **Validació temporal:** Verifica si la divisió entre train i test respecta l'ordre cronològic estricte (evitant `train_test_split` aleatori que barregi partits del futur al conjunt d'entrenament).
3. **Tractament de superfícies:** Identifica on s'agrupa `Hard` de manera genèrica sense distingir entre pista dura exterior (`Hard_Outdoor`) i pista dura coberta (`Hard_Indoor`).
4. **Lògica de decisió actual:** Revisa on s'apliquen regles rígides o llindars fixos d'aces (com sumar +1 ace a l'over o restar -3.5 aces a l'under respecte a la línia de la casa) en lloc de treballar amb probabilitats calibrades.

### FASE 2: Pla de refactorització proposat

Dissenya una proposta d'arquitectura modular que incorpori aquestes millores:

1. **Separació `Hard_Outdoor` vs. `Hard_Indoor` i velocitat de pista:**
   - Crea una lògica fiable per classificar els tornejos entre `Hard_Outdoor` i `Hard_Indoor` (mitjançant metadades del torneig/recinte o un diccionari de mapeig dels tornejos ATP).
   - Afegeix una variable històrica de **velocitat del torneig** calculada de forma estrictament retrospectiva (rolling window dels últims 3 anys d'aquell mateix torneig: mitjana d'aces per joc al servei), sense fuga de dades del torneig en curs.
2. **Desacoblament de la taxa d'aces i la durada del partit:**
   - Refactoritza el model perquè predigui la **taxa esperada d'aces per joc al servei** de cada jugador (i no el recompte brut total d'aces), combinant-ho amb una estimació del nombre esperat de jocs al servei del partit (derivable de les quotes prèvies de total de jocs o hàndicap).
3. **Modelatge probabilístic (Distribució Binomial Negativa) i Valor Esperat (EV):**
   - Substitueix els llindars fixos d'aces per una funció que projecti la predicció puntual sobre una distribució Binomial Negativa (per capturar l'asimetria i la sobredispersió dels recomptes d'aces).
   - Calcula la probabilitat exacta $P(X > \text{línia})$ per a l'Over i $P(X < \text{línia})$ per a l'Under per a les línies individuals de cada jugador, el total del partit i el mercat de "més aces / empat".
   - Compara aquestes probabilitats amb la probabilitat implícita de les quotes (`1 / quota`) i filtra les entrades únicament quan el Valor Esperat ($EV$) superi un llindar configurable (ex. `EV > 0.05`).
4. **Tests unitaris:**
   - Inclou la creació d'una suite bàsica amb `pytest` que verifiqui que no hi ha fuga temporal en el càlcul de les mitjanes històriques i que la suma de probabilitats de la distribució és coherent.

Comença ara inspeccionant l'estructura del projecte i mostra'm l'informe d'auditoria.