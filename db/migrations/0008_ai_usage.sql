-- Daily AI allowances, plus three small rights the API needs: to refuse a
-- deleted account that polls again, to purge old deleted notes, and to check
-- that this file has been applied.

-- ---------------------------------------------------------------- ai usage --
-- One row per user, feature and Indian calendar day (flint_api/usage.py).
create table ai_usage (
  user_id  text not null references users (id) on delete cascade,
  day      date not null,
  feature  text not null check (feature in ('chat', 'desk', 'deep_dive')),
  used     integer not null check (used > 0),
  primary key (user_id, day, feature)
);
alter table ai_usage enable row level security;
alter table ai_usage force row level security;
create policy own_rows on ai_usage
  using (user_id = app_user_id()) with check (user_id = app_user_id());
grant select, insert, update (used) on ai_usage to flint_app;

-- The app-wide count. No row-level security: a day's total belongs to no one.
create table ai_usage_totals (
  day   date primary key,
  used  integer not null check (used > 0)
);
grant select, insert, update (used) on ai_usage_totals to flint_app;

-- -------------------------------------------------------- deleted accounts --
-- A sign-in token outlives its account by up to a minute, and an open tab
-- would create the account again. Only a hash of the id is kept, and rows over
-- an hour old go when the next account is deleted.
create table deleted_users (
  id_hash     bytea primary key check (length(id_hash) = 32),
  deleted_at  timestamptz not null default now()
);
alter table deleted_users enable row level security;
alter table deleted_users force row level security;
create policy own_or_expired on deleted_users
  using (id_hash = sha256(convert_to(app_user_id(), 'UTF8')) or deleted_at < now() - interval '1 hour')
  with check (id_hash = sha256(convert_to(app_user_id(), 'UTF8')));
grant select, insert, delete on deleted_users to flint_app;

-- ----------------------------------------------------------- journal purge --
-- 0001 promised a purge job that never existed. The API removes these rows
-- when their user opens the journal. Restrictive, so it narrows own_rows: a
-- live note, or one that can still be restored, can't be removed.
grant delete on journal_entries to flint_app;
create policy purge_after_restore_window on journal_entries as restrictive for delete
  using (deleted_at < now() - interval '30 days');

-- --------------------------------------------------------- readiness check --
grant select on schema_migrations to flint_app;
