# Order Management System (OMS)

OMS is a downstream execution subsystem. It consumes persisted Layer 3
proposals and Layer 4 authorizations; neither Layer 1, Layer 2, nor Layer 3
can submit broker commands or alter OMS execution state directly.

The pure lifecycle reducer models authorized, submitted, working, partially
filled, cancel pending, filled, cancelled, rejected, expired, and unknown
states. Fill events are idempotent by broker fill ID, accepted fills are
immutable, overfills and fills worse than the authorized limit are rejected,
and fills received during cancel races remain in the ledger.

The persistence store is append-only and assigns monotonic sequence IDs.
Every new execution history must begin with an authorized state referencing a
persisted Layer 3 proposal and a persisted Layer 4 authorization. OMS verifies
the authorization's proposal, side, limit price, tick size, quantity, protective
prices, policy version, account snapshot, and expiry before accepting the
initial execution snapshot. Subsequent snapshots must preserve order identity,
authorized quantity, broker order identity, fill history, and legal state
transitions. Unknown broker state is never treated as cancelled or safe to
resubmit; reconciliation is required.

The OMS reducer and persistence do not call a broker. Broker submission,
acknowledgment, cancellation, reconciliation, protective-order placement, and
emergency close execution require separate supervised adapters. Layer 4
authorization persistence is the next integration boundary.
