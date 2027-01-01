# Polaris API (backend)

FastAPI backend for Polaris. It signs users in with Clerk, stores their data in Neon Postgres, and serves market data, plans and the AI desk to the Next.js frontend (`algo-trader-frontend`). Some names in the code, such as `flint_api` and `flint_app`, come from Flint, the project's first name.

Institutions, the paid part of Polaris, isn't in this project. The API and all its tests run without it.

This guide goes from a fresh machine to a deployed backend on Vercel. Commands are for **PowerShell** on Windows, run from the `algo-trader-backend` folder.

---

## 0. What you need

| Thing | Where to get it |
|---|---|
| Python 3.14 | python.org |
| A Neon project (Postgres) | neon.tech, Dashboard, Connect |
| A Clerk application | clerk.com, API keys |
| A Gemini API key | aistudio.google.com |
| A Vercel account linked to GitHub | vercel.com |

---

## 1. Install (once per machine)

```powershell
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

The commands here are for PowerShell. On a Mac, write `./venv/bin/python` for `.\venv\Scripts\python.exe`, `export NAME="value"` for `$env:NAME = "value"`, and `bash run.sh` for `./run.sh`.

---

## 2. Create `.env` (once)

The app reads only `.env` and `.env.clerk`. It never reads `.env.example`, which is just a template.

**These files are for work on your own machine.** Every value in them belongs to a Neon `dev` branch and to Clerk's development instance. Production values live only on Vercel, so a mistake here can't reach real users. To give the `dev` branch today's tables and data, open it in Neon under **Branches** and choose **Reset from parent**.

A new branch starts with production's passwords, so give it its own. Then a lost laptop doesn't open production. In Neon, open the `dev` branch, then **Postgres database, Roles**, and reset the password of `neondb_owner`. In step 3, use `--rotate-app-password` instead of `--app-role`. Do both again after each reset, and change nothing on Vercel.

Create `.env` with **one value per line and no comments on the same line**. A trailing `# comment` becomes part of the value.

```
DATABASE_URL_UNPOOLED=postgresql://neondb_owner:...@ep-xxxx.neon.tech/neondb?sslmode=require
CLERK_PUBLISHABLE_KEY=pk_test_...
CLERK_SECRET_KEY=sk_test_...
AUTHORIZED_PARTIES=http://localhost:3000
GEMINI_API_KEY=...
BROKER_TOKEN_KEY=...
ADMIN_USER_IDS=
```

- `DATABASE_URL_UNPOOLED` is the **owner** connection string from Neon, with the direct host (no `-pooler` in its name). It is used only to set up the database in step 3, never by the running API.
- `DATABASE_URL_APP` is not written by hand. Step 3 creates it.
- `BROKER_TOKEN_KEY` encrypts the broker cookies. Without it, every broker route answers 503. Make one with `.\venv\Scripts\python.exe -c "import os,base64;print(base64.b64encode(os.urandom(32)).decode())"` and keep it: a new key disconnects every broker.
- Leave `DATABASE_URL` out entirely unless you paste a real Neon URL into it.

> **Never commit real values in `.env.example`.** It is tracked by git. Keep only the names and blank values there.

---

## 3. Set up the database (once per Neon database)

```powershell
.\venv\Scripts\python.exe -m db.migrate --app-role
```

It prints the host, the database name and the pending files. If the database isn't on your machine, it then asks you to type the first part of the host name before it changes anything. Every Neon branch has the same database name, so the host is what tells production from a copy. Expected output:

```
host      ep-xxxx.neon.tech
database  neondb
pending   0001_init.sql, 0002_fills_fx_and_idempotency.sql, ...
This database isn't on this machine. Type its host name, up to the first dot, to change it: ep-xxxx
flint_app role ready; DATABASE_URL_APP written to .env
applied 0001_init.sql
applied 0002_fills_fx_and_idempotency.sql
...
```

There is one `applied` line for each file in `db/migrations`.

On a branch of production, `flint_app` came along with its password. Use `--rotate-app-password` there instead of `--app-role`.

This does three things:
1. Creates `flint_app`, a limited login role the API runs as. Row-level security means it can only see the signed-in user's rows.
2. Writes `DATABASE_URL_APP` (the `flint_app` connection string) into `.env`.
3. Creates the tables.

**Later, when new migration files are added**, run it without the flag:

```powershell
.\venv\Scripts\python.exe -m db.migrate
```

For production, do it in this order: take a Neon snapshot (step 7), run the migration, then deploy the code that needs it. Give the production address to that one command instead of saving it in `.env`:

```powershell
$env:DATABASE_URL_UNPOOLED = "<production owner address, direct host>"
.\venv\Scripts\python.exe -m db.migrate
Remove-Item Env:DATABASE_URL_UNPOOLED
```

For the first production deploy, set `$env:DATABASE_URL` to the pooled address in the same way and add `--app-role`. First copy your `dev` value of `DATABASE_URL_APP` out of `.env`, because the command writes production's over it. Move that one to Vercel, then put the `dev` value back.

There is no command that undoes a migration, so keep each one safe to leave in place. A new column or table goes in before the code that needs it. An old one goes out one release after the last code that used it, so that you can always go back one release.

Running `--app-role` again changes nothing if `flint_app` already exists. To give it a new password, see step 7.

---

## 4. Run locally

```powershell
.\venv\Scripts\python.exe -m uvicorn flint_api.main:app --host 127.0.0.1 --port 5000
```

(In Git Bash, `./run.sh` does the same.)

Check it in a browser: <http://127.0.0.1:5000/api/health> should show `{"status":"ok"}`.

- `http://127.0.0.1:5000/` shows 404. That is normal: there is no page at `/`.
- Routes like `/api/me` return **401 "Sign in to continue"** when opened directly. That is also normal: they need a Clerk login and are meant to be called through the frontend.
- Stop the server with **Ctrl+C**.

Then start the frontend in a second terminal (`algo-trader-frontend\frontend`):

```powershell
npm run dev
```

Open <http://localhost:3000> and sign in.

---

## 5. Deploy the backend to Vercel

The repo already contains what Vercel needs:

| File | Purpose |
|---|---|
| `index.py` | Exposes `flint_api.main:app` where Vercel looks for it. |
| `vercel.json` | Allows requests up to 300 s (the AI desk streams for a while), keeps tests out of the bundle, and runs the API in `cle1` (Cleveland, AWS us-east-2), the Neon database's region, so each query stays inside one region. If the database moves, move this too. |
| `.vercelignore` | Keeps `.env*`, venv and caches out of CLI uploads. |
| `.python-version` | Python 3.14. |
| `requirements.txt` | Runtime packages at exact versions, made from `requirements.in`; test tools live in `requirements-dev.txt` to keep the bundle under Vercel's 500 MB limit. |

### 5.1 Push the code

```powershell
git push origin main
```

### 5.2 Create the Vercel project

1. In Vercel, click **Add New, then Project** and import `Sevith-NS/algo-trader-backend`.
2. **Framework Preset** should detect **FastAPI**. **Root Directory** stays as the repo root.
3. Open **Environment Variables** and add these for the **Production** environment only. They are production's own values, not the ones in your local files. Save the keys and addresses as secrets, so nobody can read them back:

   | Name | Value |
   |---|---|
   | `DATABASE_URL_APP` | production's `flint_app` address |
   | `CLERK_PUBLISHABLE_KEY` | `pk_...` |
   | `CLERK_SECRET_KEY` | `sk_...` |
   | `GEMINI_API_KEY` | your key |
   | `BROKER_TOKEN_KEY` | 32 random bytes in base64 (step 2). Without it, every broker route answers 503 |
   | `CLERK_JWT_KEY` | the PEM public key from Clerk's API keys page, so sign-in checks need no call to Clerk. Change it whenever Clerk's signing key changes |
   | `AUTHORIZED_PARTIES` | the frontend's address (step 6 sets it if you don't have it yet) |
   | `AI_DAILY_TOTAL` | optional; AI calls a day for all users together. 600 if unset, and 0 switches AI off |
   | `ADMIN_USER_IDS` | optional; your Clerk user id(s), comma-separated |

   The other optional ones, such as the AI model names and the `OMNIROUTE_*` fallback, are described in `.env.example`.

   For the **Preview** environment, use the values from your local files (the `dev` branch and Clerk's development keys) or leave it empty. A preview build that holds production's values can change real data.

   **Do not** add `DATABASE_URL_UNPOOLED`. That is the owner login, used only from your machine for migrations.
4. Click **Deploy**.

### 5.3 Make it deploy from your branch

Vercel deploys `main` to production. Check that **Settings, Git, Production Branch** says `main`.

### 5.4 Check it

Open `https://<your-backend>.vercel.app/api/health` and look for `{"status":"ok"}`. That only says the API is running. `/api/health/ready` also checks the database and that the newest migration is applied, and answers 503 if either is wrong. The reason is in the Vercel log.

The first request after a while can take several seconds, because the instance is starting and loading pandas and scipy. Later requests are fast.

---

## 6. Connect the frontend

In the **frontend's** Vercel project, under **Settings, Environment Variables**:

| Name | Value |
|---|---|
| `FLINT_API_URL` | `https://<your-backend>.vercel.app` (no trailing slash) |
| `NEXT_PUBLIC_CLERK_PUBLISHABLE_KEY` | same `pk_...` as the backend |
| `CLERK_SECRET_KEY` | same `sk_...` as the backend |

Redeploy the frontend.

Then go back to the **backend's** Vercel project and set `AUTHORIZED_PARTIES` to the frontend's address. Separate several with commas, and leave `localhost` out:

```
https://<your-frontend>.vercel.app
```

Redeploy the backend. **This step is required:** without it, every signed-in request returns 401 in production, because the backend rejects login tokens issued for sites it doesn't know.

Environment variable changes on Vercel only take effect after a redeploy (**Deployments, ⋯, Redeploy**).

---

## 7. Keep it running

### Know when it breaks

Point an uptime monitor at `https://<your-backend>.vercel.app/api/health/ready`. It answers 503 when the database is out of reach or a migration is missing. Each check wakes the Neon database, so do this once Neon is on a paid plan.

Every 5xx answer carries a `ref`. The same reference is in the Vercel log, next to the route and the cause.

### Get data back

Neon keeps the past state of the database: 6 hours on the free plan, and 1 day on a paid plan until you raise it under **Settings, Postgres, History window**. Set it to 7 days before you invite anyone.

1. In Neon, open **Postgres database, Backup & Restore** and choose the production branch.
2. Under **Restore from history**, pick a moment just before the mistake.
3. Select **Preview data** and check that what you lost is there.
4. Select **Restore**. The address stays the same, and Neon keeps the state you replaced as a branch named `<branch>_old_<time>`.
5. If that moment is older than the last migration, run `.\venv\Scripts\python.exe -m db.migrate` again (step 3).

Everything written after that moment is gone from the live branch. Copy what you still need from the `_old_` branch.

On the same page, **Create snapshot** saves the database before a migration, and **Edit schedule** takes one every day on a paid plan. Practice one restore on the `dev` branch before you need it.

### Replace a key

Do this when a key may have been seen by somebody else, and when somebody with access leaves.

| Key | Where it is set | How to replace it | What people notice |
|---|---|---|---|
| `CLERK_SECRET_KEY` | both Vercel projects | In Clerk, open **API keys** and add a new secret key. Update both projects and redeploy. Delete the old key once Clerk shows it is no longer used. | Nothing |
| `CLERK_JWT_KEY` | backend | Copy the PEM public key from Clerk's **API keys** page again, then redeploy. | Every request fails to sign in until it matches Clerk's signing key |
| `GEMINI_API_KEY`, `OMNIROUTE_API_KEY` | backend | Make a new key at the provider, update Vercel, redeploy, then delete the old key. | Nothing |
| `DATABASE_URL_APP` | backend | Copy your `dev` value out of `.env` first. Run `.\venv\Scripts\python.exe -m db.migrate --rotate-app-password` with production's `DATABASE_URL` and `DATABASE_URL_UNPOOLED` set for that command, as in step 3. It writes the new address over the `dev` one. Move it to Vercel, redeploy straight away, then put the `dev` value back. | Pages with personal data fail until the redeploy is done |
| The database owner's password | nowhere, it is only for migrations | In Neon, open **Postgres database, Roles** and choose **Reset password**. | Nothing |
| `BROKER_TOKEN_KEY` | backend | Make 32 new random bytes (step 2), update Vercel, then redeploy. | Every broker is disconnected, and people connect again |

### Take down an AI write-up

A research desk run or a Deep Dive is saved for the day and shown to everyone who asks about that symbol. To remove a bad one, run this in Neon's SQL editor on the production branch:

```sql
select kind, symbol, variant, day, payload->'context'->>'run_id' as run
  from research_runs where symbol = 'AAPL' order by day desc;
delete from research_runs where symbol = 'AAPL' and kind = 'teardown' and day = '2026-12-24';
```

`kind` is `desk` or `teardown`. The next person who asks gets a new one. Until then, the page shows the last Deep Dive from an earlier day, so delete that one too if it's just as bad.

Everyone who ran the desk also has its summary in their own notes. Remove those with the `run` from the list above:

```sql
delete from journal_entries where entry->>'source_run_id' = '<run>';
```

---

## 8. Troubleshooting

| You see | Cause | Fix |
|---|---|---|
| `relation "users" does not exist` | Tables were never created on this database. | Step 3. |
| `role "flint_app" does not exist` | Migrated without creating the role first. | `.\venv\Scripts\python.exe -m db.migrate --app-role`. It never changes an existing password. |
| `missing "=" after ... @None` | `DATABASE_URL_APP` was built from a broken `DATABASE_URL` line, such as a comment pasted as the value. | Delete the `DATABASE_URL=` line from `.env`, then run `.\venv\Scripts\python.exe -m db.migrate --rotate-app-password` (step 3). |
| 503 errors on every signed-in page, health is fine | The database is unreachable, or `DATABASE_URL_APP` is wrong or names the owner role. | Open `/api/health/ready` and read the Vercel log. Production's address isn't the one in `.env`. If it's wrong, make a new one with step 7. |
| 401 on every signed-in request in production only | The frontend URL is missing from `AUTHORIZED_PARTIES`, or `CLERK_JWT_KEY` isn't the key Clerk signs with. | Step 6 or step 7, then redeploy the backend. |
| The frontend gets a Vercel login page or 401 from the backend | `FLINT_API_URL` points to a **preview** URL, which Vercel protects. | Use the production URL. Leave Deployment Protection on. |
| Build fails with a function size error | The bundle is over 500 MB. | Make sure test tools stay in `requirements-dev.txt`, not `requirements.txt`. |
| Market caches seem to reset | Vercel's disk is read-only, so caches live only as long as an instance. | Expected. Nothing breaks; the data is fetched again. |

---

## Reference

- Entry point: `flint_api/main.py` (`app`)
- Migrations: `db/migrations/*.sql`, applied by `db/migrate.py`
- Tests: `.\venv\Scripts\python.exe -m pip install -r requirements-dev.txt`, then `.\venv\Scripts\python.exe -m pytest`. The database tests never use `.env`. They run only when `TEST_DATABASE_URL_APP` points at a throwaway database, as GitHub does on every push (`.github/workflows/ci.yml`)
- Environment variables: `flint_api/settings.py`
