# ForgeSight: Workshop Machine Failure Forecaster (ML-10)

Warns of possible machine faults within the next 24 operating hours and queues inspections
within technician capacity. It only recommends inspection and never controls machinery.

## Run on your computer (Python 3.13)
```
python -m venv .venv
.venv\Scripts\activate          (Windows)   |   source .venv/bin/activate   (Mac/Linux)
pip install -r requirements.txt
set ADMIN_PASSWORD=choose-one    (Windows)   |   export ADMIN_PASSWORD=choose-one
python -m ml.train
python wsgi.py
```
Open http://127.0.0.1:5000

## Get a public link on Render
1. Create a free account at github.com and a new repository.
2. Unzip this project. Upload **the contents of the folder** (`render.yaml` must be at the top level).
   With Git: `git init`, `git add .`, `git commit -m "first version"`, then follow GitHub's push lines.
3. Sign up at render.com with your GitHub account.
4. Choose **New +**, then **Blueprint**, and pick your repository.
5. When asked for `ADMIN_PASSWORD`, type a strong password (8+ characters). Apply.
6. Wait for the build. Your link appears at the top, like `https://forgesight-forecaster.onrender.com`
   (Render may add letters to the name).

Free plan: the service sleeps when idle, so the first visit can take about a minute. Accounts,
decisions, audit entries and uploaded data are erased on each restart. For permanent storage use
a paid instance with a disk, and point `DB_PATH` at it.

## Sign-ins
| Role | Page | Username | Password |
|---|---|---|---|
| Demo technician | /login | technician | demo1234 |
| New user | /register | your choice | your choice |
| Admin | /admin/login | admin | your ADMIN_PASSWORD |

Anyone with the link can use the demo account. Set `DEMO_LOGIN=0` to turn it off.

## Use your own data file
Required columns (one row per machine per reading, ideally one per operating hour):

| Column | Meaning |
|---|---|
| machine_id | letters, digits, _ or -, up to 20 |
| timestamp | date and time |
| operating_hours | running-hour counter that only increases |
| temperature, vibration, load | numbers; blanks allowed; load from 0 to 1 |
| maintenance_event | none, preventive or corrective (corrective = fault) |
| fault_date | time of the fault on the fault row, else blank |
| censoring_flag | 1 if the record ends before an outcome is known, else 0 |

Features count rows (8 and 24), so hourly rows work best. You need faults in both the first 60%
and the following 20% of the time span. Data with different sensor names must be renamed first.

* **Quick try:** admin, then Data and model, then Upload (up to 8 MB).
* **Permanent:** save it as `data/my_data.csv`, commit it, and change the build command in
  `render.yaml` to `pip install -r requirements.txt && python -m ml.train --csv data/my_data.csv`.

## Your team's variant
Edit `ml/config.py`: horizon, machine count, technician hours, costs, held-out machines.

## Tests and report
```
python -m unittest -v tests.test_acceptance
pip install -r requirements-report.txt
python tools/make_report.py
```

## Layout
`ml/` simulator, features, training, scoring · `webapp/` pages, logins, styling, artwork ·
`tests/` acceptance tests · `docs/` report and evidence · `data/` manifest
