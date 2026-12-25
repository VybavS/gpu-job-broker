# Runbook

For whoever looks after the broker. Run the commands in the repository folder.

## Every day

| Task | Command |
|---|---|
| Start | `docker compose up -d --wait` |
| Stop, keeping all data | `docker compose down` |
| Is it healthy? | `curl http://localhost:8000/healthz` |
| Follow the decisions | `docker compose logs -f broker` |
| Everything about one team or job | `docker compose logs broker \| grep team=nlp` |
| Alerts and graphs | `docker compose --profile monitoring up -d`, then http://localhost:9090/alerts |

**Never** run `docker compose down -v`: `-v` deletes the database. **Never** run two
copies of the broker: each keeps its own state and they would overwrite each other.

Settings are variables in `.env` or the shell, for example `BROKER_IDLE_MINUTES=5`. All of
them are in `compose.yaml`. Apply a change with `docker compose up -d`.

## Deploy and roll back

```
BROKER_TAG=v2 docker compose build broker    # build a version from the current code
scripts/deploy.sh v2                         # deploy it
scripts/deploy.sh v1                         # roll back: deploy the older version
```

`deploy.sh` makes a backup, starts the new version and waits until it is healthy. If it
does not get healthy, the script goes back to the previous version by itself and fails. The
service is away for a few seconds. Jobs and nodes are not affected.

A version refuses a database with a different schema version. If a release changed the
schema, rolling back also means restoring the backup from before the deployment.

## Back up and restore

```
docker compose exec broker python -m broker.backup save
docker compose cp broker:/data/backups ./backups
```

The first command is safe while the service runs. It checks the copy and keeps the newest 7.
The second copies them off the volume, because a backup on the same disk is lost with it.
Run both every hour from cron, and copy the folder to another machine.

To restore, stop the service first:

```
docker compose stop broker
docker compose run --rm broker python -m broker.backup restore /data/backups/<file>
docker compose up -d --wait broker
```

A damaged file is refused. The replaced database is kept as `before-restore-<time>.db`, and
can be restored in the same way.

Everything after the backup is lost: those jobs must be submitted again. With a real cloud,
compare its list of nodes with `GET /nodes` and end the ones the broker does not know,
because they keep costing money.

## Alerts

### BrokerNotWorking

**Page. Fix it now.** Nothing is scheduled and idle nodes keep costing money. Running jobs
are not affected.

1. `docker compose ps -a`. If it is not running: `docker compose up -d`.
2. `docker compose logs --tail 50 broker`.
   - `event=save_failed`: the disk is full or not writable. Check `df -h` and free some
     space. The broker recovers by itself within seconds.
   - `has schema`: the version does not match the database. Roll back, see above.
   - `database disk image is malformed`: restore the newest backup.
3. Did it start after a deployment? Roll back first and look for the cause later.
4. Running but not healthy, with no cause in the logs: `docker compose restart broker`.
   This is safe, because everything is saved.

### NoCloudCapacity

**Ticket. The next working day is fine.** The provider has refused every launch for about an
hour. The broker keeps trying every 5 minutes, and jobs still start on existing nodes.

1. Check the provider's status page and tell the waiting teams (`GET /queue`).
2. Do not restart the broker. It changes nothing.
3. If it lasts for days, ask the provider for capacity or another region.

### JobsWaitTooLong

**Ticket. The next working day is fine.** The normal worst case is about 2 hours, after a
burst of one team.

1. `GET /queue` and `GET /nodes`: who waits, and who holds the nodes?
2. The team itself holds up to 8 nodes and has a long queue: this is a burst. Nothing is
   broken. Ask the team whether some jobs can be cancelled.
3. Other teams hold all 10 nodes with long jobs: ask the owners of the longest ones.
   `broker_overrunning_jobs` shows who has jobs far over their estimate. Only the owner
   decides whether to cancel a job.
4. `NoCloudCapacity` fires too: start there.
5. If it happens every week, 10 nodes are not enough. Raise that with Finance, using
   `GET /costs`.
