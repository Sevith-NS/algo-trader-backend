-- What an alert was set to when it fired. Without these, history shows the
-- alert's level as it is now, which is wrong once the alert is edited.
-- Older firings stay null: their level at the time isn't known.
alter table alert_firings
  add column kind text check (kind in ('price_above', 'price_below', 'move_pct')),
  add column threshold numeric(24, 8);
