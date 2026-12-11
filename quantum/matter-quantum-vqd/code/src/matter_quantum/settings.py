"""Fixed settings: QOS connection, QPU names, limits.

Values marked PLACEHOLDER are first guesses to be replaced when the real figure is known.
"""

from __future__ import annotations

from typing import Dict, Optional

# ---------------------------------------------------------------- QOS connection
QOS_DEFAULT_BASE_URL = "https://quantum-os.example.com/v1"   # your QOS endpoint
QOS_KEY_VAR = "QOS_API_KEY"            # the platform (server-role) key; deployment configuration
QOS_BASE_URL_VAR = "QOS_BASE_URL"
QOS_ENV_FILE_VAR = "QOS_ENV_FILE"      # optional path of a .env file (scripts, local runs)

REQUEST_TIMEOUT_SECONDS = 60.0
RETRY_WINDOW_SECONDS = 300.0           # 423/429/502/503/504 and connection errors: retried this long
RETRYABLE_HTTP = frozenset({423, 429, 502, 503, 504})
POLL_INITIAL_SECONDS = 1.0
POLL_MAX_SECONDS = 5.0
# QPU runs in a QOS session (the QPU booked for the run). OFF: QOS asked us not to use sessions
# for now (4 Dec 2026). Without one, every job queues on its own; the run still checks that all
# its jobs ran on the same chip. Turn on when QOS says sessions are ready.
USE_SESSIONS = False
SESSION_TTL_SECONDS = 21600            # QOS clamps ttl_sec to 60 .. 21600
SESSION_MAX_JOBS = 5000                # QOS clamps max_jobs to 1 .. 5000

# ---------------------------------------------------------------- QPU names
# The QPUs users may choose (the forms list the same). QPU2 ("QpiAI Indus 2") is not offered
# for now (4 Dec 2026); its status cannot be read (QOS gives no public name in /health).
OFFERED_QPUS = ("QPU1",)
# QOS's display names, not shown to users yet: QPU1 = "QpiAI Indus 1", QPU2 = "QpiAI Indus 2".

# Public QPU name (what users see and QOS accepts on /run, /sessions, /backends) -> QOS's
# internal chip name (the key of GET /health). Used only to read maintenance and queue
# length; chip names never reach outputs or user-facing logs. None: not known yet, so the
# run cannot check maintenance or queue length up front (it warns and continues; QOS
# refuses jobs on a QPU under maintenance itself). Update together with the task forms.
QPU_CHIPS: Dict[str, Optional[str]] = {
    "QPU1": "chip-1",
    "QPU2": None,   # QOS gives no mapping (4 Dec 2026); not offered (OFFERED_QPUS)
}

# ---------------------------------------------------------------- queue and time limit
# QOS's average job time, for the expected queue wait (jobs ahead x this). PLACEHOLDER
# until QOS gives its figure (3 Dec 2026); our own jobs took 32-38 s of QOS worker time.
QOS_AVERAGE_JOB_SECONDS = 60.0
DEFAULT_MAX_QUEUE_WAIT_MINUTES = 30.0
TIME_LIMIT_MARGIN_SECONDS = 120.0      # stop this long before the task's time limit
ABORT_WAIT_FOR_RUNNING_JOB_SECONDS = 600.0   # a running job cannot be cancelled: wait this long
MAINTENANCE_WAIT_SECONDS = 900.0       # a job ended by maintenance: wait this long, resubmit once
HEALTH_POLL_SECONDS = 30.0

# Our own job duration on QOS, for the time-limit checks: worker overhead per job plus
# QPU time per shot (measured 24-30 Nov 2026: ~38 s per job, 0.5-1.2 ms per shot).
QOS_JOB_OVERHEAD_SECONDS = 40.0
QOS_SECONDS_PER_SHOT = 0.0012

# ---------------------------------------------------------------- limits
LOCAL_MAX_QUBITS = 20                  # local simulator (design 5.3)
QOS_H2_QUBITS = (1, 2, 4)              # the only problems allowed on QOS backends (design 5.3)
QOS_MIN_SHOTS = 100
QOS_MAX_SHOTS = 50000                  # per energy evaluation; QOS itself allows up to 200000
QOS_DEFAULT_SHOTS = 4000
QOS_MAX_ENERGY_EVALUATIONS = 40        # per VQE, final measurement included
QOS_MAX_PES_POINTS = 7
MAX_ENERGY_EVALUATIONS = 5000          # local simulator

# ---------------------------------------------------------------- optimizers
LOCAL_OPTIMIZERS = ("L-BFGS-B", "COBYLA", "Nelder-Mead", "SPSA")
QOS_OPTIMIZERS = ("SPSA", "COBYLA", "Nelder-Mead")
DEFAULT_LOCAL_OPTIMIZER = "L-BFGS-B"
DEFAULT_QOS_OPTIMIZER = "SPSA"
CHEMICAL_ACCURACY_HA = 1.6e-3

# ---------------------------------------------------------------- excited states (run_vqd)
VQD_MAX_QUBITS = 12                    # local simulator; every built-in molecule fits
VQD_MAX_STATES = 8                     # ground state included
VQD_MAX_STARTS = 5                     # starting points per excited state
VQD_MIN_PENALTY_HA = 1.0               # the default penalty is at least this (Hartree)
VQD_OVERLAP_WARNING = 1e-3             # |<psi_j|psi_k>|^2 above this: the penalty was too small
VQD_SPIN_TOLERANCE = 0.1               # <S^2> further than this from S(S+1): spin "mixed"
