# Oracle ATP Aces Prediction (V3.0)

Pipeline modular de Machine Learning i bot de Telegram per predir aces de tennis ATP amb **XGBoost + calibració probabilística Negative Binomial** i detectar valor calibrat (`+EV%`) en línies de mercat (Over, Under i H2H), amb persistència d'apostes en SQLite.

## Estructura del projecte

- `src/config.py`: rutes, càrrega segura de `.env`, paràmetres del model (`MODEL_FEATURES_V3`, `XGB_MODEL_PARAMS`), overrides de pistes indoor i regles editables d'apostes (`BettingConfig`).
- `src/data_loader.py`: càrrega validada dels CSV (`2023.csv`–`2026.csv` i `ongoing_tourneys.csv`), identificadors únics (`match_id`), ordenació cronològica per data/ronda/partit i filtratge explícit de pistes sense superfície/condició.
- `src/features.py`: càlcul estrictament causal (`t-1`) de les EMA de 15 i 5 partits per `(Jugador, Superfície_Condició)` amb priors jeràrquics (shrinkage), exclusió de retirades (`RET`) de `P_Svpt` i estat d'inferència `t+1` separat.
- `src/calibration.py`: calibrador jeràrquic de sobredispersió (`OverdispersionCalibrator`) i simulació Monte Carlo Negative Binomial amb longitud de partit compartida per obtenir quantils P10–P90, `P(Over)`, `P(Under)`, `P(Push)` i `H2H`.
- `src/train.py`: entrenament de l'Oracle V3.0 (`XGBRegressor` + calibrador NegBin) i serialització amb `joblib` a `models/oracle_v3_xgb.joblib`.
- `src/predict.py`: inferència ràpida des de disc, simètrica, normalització de superfícies i cerca difusa d'accents (`RapidFuzz`).
- `src/betting_rules.py`: motor independent de regles de valor (`+EV%` i Kelly fraccional quan hi ha quotes, amb fallback als marges V2), llista negra de sacadors d'alta variància i avisos de transició de gira (`> 14` dies).
- `src/storage.py`: capa de persistència SQLite (`data/bets.db`) per registrar apostes (`/log`), actualitzar resultats i consultar estadístiques (`/stats`).
- `src/backtest.py`: validació *walk-forward* estrictament cronològica (aïllada per `match_id`) i calibració probabilística.
- `src/bot.py`: bot de Telegram amb `parse_mode="HTML"`, control d'accés (`ALLOWED_CHAT_ID`), comandes `/aces`, `/analitza`, `/log`, `/stats` i logging a `logs/bot.log`.
- `scripts/update_data.py`: actualitzador segur dels CSV ATP amb validació d'esquema/dates i reemplaçament atòmic.
- `Dockerfile` i `deploy/oracle-bot.service`: configuració per executar el bot amb Docker o `systemd`.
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

- **Entrenar i desar el model V3.0 a `models/`:**
  ```bash
  ./enviroment/bin/python -m src.train
  ```
- **Actualitzar dades ATP de forma segura (amb validació d'esquema):**
  ```bash
  ./enviroment/bin/python -m scripts.update_data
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
- **Engegar la interfície web local (Streamlit):**
  ```bash
  ./run_web.sh
  ```

## Ús del bot de Telegram

- Comanda bàsica (`/aces` o `/analitza`):
  ```text
  /aces Jannik Sinner, Carlos Alcaraz, Hard, 1, 3, 22.5
  ```
- Comanda amb línies i quotes opcionals (mostra probabilitats NegBin i `+EV%`):
  ```text
  /analitza Jannik Sinner, Carlos Alcaraz, Hard, 1, 3, 22.5, l1=8.5, o1=1.90, u1=1.90, l2=5.5, lt=14.5, h1=1.90, h2=1.90
  ```
- Registrar o tancar apostes a SQLite (`data/bets.db`) i consultar estadístiques:
  ```text
  /log Sinner vs Alcaraz, OVER_IND, 8.5, 1.90, 1.0, PENDING
  /log 1, WON
  /stats
  ```
