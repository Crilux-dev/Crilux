# Recovery and reconciliation

Analysis restored from SQLite is always `RESTORED_STALE`. It is visible for
continuity but cannot grant Strategy Match, Execution Permission or submit an
order until a complete fresh public scan replaces it.

Execution reservations are persistent and atomically unique by sequence and by
active symbol. Client order IDs are deterministic. After timeout Atlas queries
the ID before any retry; unknown state becomes reconciliation-required.

OKX demo startup queries remote orders and positions. Remote state is
authoritative for demo fills and protection. A crash after fill must reconcile
the remote position and protection before another submit. Unresolvable mismatch
fails closed. Local paper positions restore from the database and never query a
private API.

The persistent Kill Switch is checked before OKX demo startup and blocks new
demo as well as productive actions. Reset requires the explicit operator phrase;
resetting it never enables productive trading, which remains `LIVE_LOCKED`.
