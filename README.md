# AutoPrix

Plateforme d'estimation du prix des voitures d'occasion, avec un modèle LightGBM servi par FastAPI.

## Fonctionnalités

- Estimation d'un prix à partir des caractéristiques du véhicule
- Affichage en TND, EUR ou USD
- Enregistrement des estimations dans SQLite
- Saisie des prix réels et réentraînement du modèle
- Mise en service d'un nouveau modèle seulement s'il est meilleur, sans redémarrage

## Structure

```
autoprix/
├── app/
│   ├── main.py        # API
│   ├── db.py          # base SQLite
│   └── index.html     # interface web
├── data/              # vehicles.csv et app.db (non versionnés)
├── models/            # modèles entraînés (non versionnés)
├── train.py
└── requirements.txt
```

## Installation (Windows PowerShell)

Python 3.12 est recommandé.

```powershell
git clone https://github.com/VOTRE_NOM/autoprix.git
cd autoprix
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Téléchargez le [jeu de données Kaggle](https://www.kaggle.com/datasets/austinreese/craigslist-carstrucks-data) et placez `vehicles.csv` dans `data\`.

Créez la clé administrateur :

```powershell
"ADMIN_KEY=$([guid]::NewGuid().ToString('N'))" | Set-Content .env -Encoding ascii
```

## Utilisation

```powershell
.\.venv\Scripts\python.exe train.py
$env:ADMIN_KEY = (Get-Content .env).Split('=')[1]
.\.venv\Scripts\python.exe -m uvicorn app.main:app --port 8000
```

Interface : http://localhost:8000. Documentation de l'API : http://localhost:8000/docs.

## API

| Méthode | Route | Rôle | Clé requise |
|---|---|---|---|
| GET | `/health` | État et version du modèle | Non |
| GET | `/catalog` | Marques et modèles | Non |
| GET | `/rates` | Taux de change | Non |
| POST | `/predict` | Estimer un prix | Non |
| POST | `/feedback` | Saisir un prix réel | Oui |
| GET | `/stats` | Suivi du modèle | Oui |

La clé se transmet dans l'en-tête `x-api-key`.

## Limites

- Les données viennent d'annonces américaines : les prix ne reflètent pas le marché tunisien.
- Le modèle apprend des prix demandés, pas des prix de vente confirmés.
- La conversion en TND et en EUR est indicative.
- Avant une mise en ligne publique : HTTPS, limitation des requêtes et sauvegarde de la base.

## Crédits

- Données : Craigslist Cars and Trucks (Austin Reese, Kaggle)
- Taux de change : [Rates By Exchange Rate API](https://www.exchangerate-api.com)