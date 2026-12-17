# Oracle ATP Aces Prediction (V2.0 Fixed)

Pipeline modular de Machine Learning i bot de Telegram per predir aces de tennis ATP i detectar valor en línies de mercat (Over, Under i H2H), preparat per evolucionar cap a **Oracle V3.0**.

## Estructura del projecte

- `src/config.py`: rutes, càrrega segura de `.env`, paràmetres del model, overrides de pistes indoor i regles editables d'apostes.
- `src/data_loader.py`: càrrega validada dels CSV (`2023.csv`–`2026.csv` i `ongoing_tourneys.csv`), identificadors únics (`match_id`), ordenació cronològica per data/ronda/partit i filtratge explícit de pistes sense superfície/condició.
- `src/features.py`: càlcul estrictament causal (`t-1`) de les EMA de 15 i 5 partits per `(Jugador, Superfície_Condició)` amb priors jeràrquics, exclusió de retirades (`RET`) de `P_Svpt` i estat d'inferència `t+1` separat.
- `src/train.py`: entrenament del `RandomForestRegressor` i serialització amb `joblib` a `models/`.
- `src/predict.py`: inferència ràpida des de disc, simètrica, normalització de superfícies i cerca difusa d'accents (`RapidFuzz`).
- `src/betting_rules.py`: motor independent de regles de valor, llista negra de sacadors d'alta variància i avisos de transició de gira (`> 14` dies).
- `src/backtest.py`: validació *walk-forward* estrictament cronològica (aïllada per `match_id`) que genera `reports/baseline_v2_fixed.md`.
- `src/bot.py`: bot de Telegram amb `parse_mode="HTML"`, control d'accés (`ALLOWED_CHAT_ID`) i logging a `logs/bot.log`.
- `tests/`: bateria de tests automàtics amb `pytest`.
- `archive/`: còpia intacta del notebook original (`main_v2_backup.ipynb`) i documentació anterior.

## Configuració i instal·lació

1. Activa l'entorn virtual existent:
   ```bash
   source enviroment/bin/activate
   ```
2. Instal·la/verifica dependències:
   ```bash
   pip install -r requirements.txt
   ```
3. Configura les variables d'entorn (sense fer commit de `.env`):
   ```bash
   cp .env.example .env
   # Omple TELEGRAM_BOT_TOKEN i ALLOWED_CHAT_ID dins .env
   ```

## Comandes principals

- **Entrenar i desar el model a `models/`:**
  ```bash
  ./enviroment/bin/python -m src.train
  ```
- **Executar el backtest cronològic (*walk-forward*):**
  ```bash
  ./enviroment/bin/python -m src.backtest
  ```
- **Passar la bateria de tests:**
  ```bash
  ./enviroment/bin/pytest -v
  ```
- **Engegar el bot de Telegram:**
  ```bash
  ./enviroment/bin/python -m src.bot
  ```

## Ús del bot de Telegram

- Comanda bàsica:
  ```text
  /aces Jannik Sinner, Carlos Alcaraz, Hard, 1, 3, 22.5
  ```
- Comanda amb línies i quotes opcionals (també amb `/analitza`):
  ```text
  /aces Jannik Sinner, Carlos Alcaraz, Hard, 1, 3, 22.5, l1=8.5, l2=5.5, lt=14.5, h1=1.90, h2=1.90
  ```
