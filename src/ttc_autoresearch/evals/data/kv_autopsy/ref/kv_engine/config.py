"""Cluster tunables.

Durations are milliseconds on the node's monotonic clock (``env.mono()``) unless the name says otherwise;
sizes are bytes. These values were tuned on the staging cluster; change them only with a benchmark run.
"""

# ---- consensus timing -------------------------------------------------------------------------------------
TICK_MS = @TICK_MS@
HEARTBEAT_MS = @HEARTBEAT_MS@
ELECTION_MIN_MS = @ELECTION_MIN_MS@
ELECTION_JITTER_MS = @ELECTION_JITTER_MS@
# A restarted process has forgotten which leader it was following, so it stays out of elections this long.
BOOT_QUIET_MS = ELECTION_MIN_MS
# Leader read lease. Must stay comfortably below ELECTION_MIN_MS to absorb clock-rate drift between nodes.
LEASE_SECONDS = @LEASE_SECONDS@
SNAPSHOT_RETRY_MS = @SNAPSHOT_RETRY_MS@
MAX_APPEND_BATCH = @MAX_APPEND_BATCH@
ROUND_HISTORY_MS = 4 * ELECTION_MIN_MS

# ---- write-ahead log --------------------------------------------------------------------------------------
WAL_FRAME_MAGIC = @WAL_FRAME_MAGIC@
WAL_SEGMENT_BYTES = @WAL_SEGMENT_BYTES@
HARDSTATE_MAGIC = @HARDSTATE_MAGIC@
# Entries kept in the log after a flush so that briefly lagging followers can catch up without a snapshot.
LOG_RETAIN_ENTRIES = @LOG_RETAIN_ENTRIES@
LOG_COMPACT_MIN_ENTRIES = @LOG_COMPACT_MIN_ENTRIES@

# ---- storage engine ---------------------------------------------------------------------------------------
SST_MAGIC = @SST_MAGIC@
MEMTABLE_FLUSH_BYTES = @MEMTABLE_FLUSH_BYTES@
FLUSH_IO_MS = @FLUSH_IO_MS@                # background flusher latency (SST write + manifest swap)
L0_COMPACTION_TRIGGER = @L0_COMPACTION_TRIGGER@
# Major (L0+L1 -> L1) compaction when the L0 files are at least this fraction of L1's size.
L1_MERGE_RATIO = @L1_MERGE_RATIO@

# ---- MVCC -------------------------------------------------------------------------------------------------
# Snapshot reads older than (applied index - MVCC_RETAIN_ENTRIES) are refused; older versions get collected.
MVCC_RETAIN_ENTRIES = @MVCC_RETAIN_ENTRIES@

# ---- wire protocol ----------------------------------------------------------------------------------------
MSG_VOTE = @MSG_VOTE@
MSG_VOTE_RESP = @MSG_VOTE_RESP@
MSG_APPEND = @MSG_APPEND@
MSG_APPEND_RESP = @MSG_APPEND_RESP@
MSG_SNAPSHOT = @MSG_SNAPSHOT@

ENTRY_NOOP = @ENTRY_NOOP@
ENTRY_PUT = @ENTRY_PUT@
ENTRY_DEL = @ENTRY_DEL@
ENTRY_TXN = @ENTRY_TXN@
