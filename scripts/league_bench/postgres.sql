-- Disposable benchmark only. All writes, including prehistory, use logged tables.
CREATE TABLE league_entries (
    id bigint PRIMARY KEY,
    role text NOT NULL,
    display_name text NOT NULL,
    architecture text NOT NULL DEFAULT 'benchmark',
    model_params jsonb NOT NULL DEFAULT '{}',
    checkpoint_path text NOT NULL,
    created_epoch integer NOT NULL DEFAULT 0,
    created_at timestamptz NOT NULL DEFAULT now(),
    flavour_facts jsonb NOT NULL DEFAULT '[]',
    elo_rating double precision NOT NULL DEFAULT 1000,
    elo_frontier double precision NOT NULL DEFAULT 1000,
    elo_dynamic double precision NOT NULL DEFAULT 1000,
    elo_recent double precision NOT NULL DEFAULT 1000,
    elo_historical double precision NOT NULL DEFAULT 1000,
    games_played bigint NOT NULL DEFAULT 0,
    games_vs_frontier bigint NOT NULL DEFAULT 0,
    games_vs_dynamic bigint NOT NULL DEFAULT 0,
    games_vs_recent bigint NOT NULL DEFAULT 0,
    protection_remaining integer NOT NULL DEFAULT 0,
    last_match_at timestamptz,
    update_count integer NOT NULL DEFAULT 0,
    last_train_at timestamptz
);
CREATE INDEX standings ON league_entries (elo_rating DESC);

CREATE TABLE tournament_pairing_queue (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    round_id bigint NOT NULL,
    entry_a_id bigint NOT NULL REFERENCES league_entries,
    entry_b_id bigint NOT NULL REFERENCES league_entries,
    games_target integer NOT NULL CHECK (games_target > 0),
    status text NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'playing', 'done')),
    worker_id text,
    claimed_at timestamptz,
    completed_at timestamptz,
    enqueued_epoch integer NOT NULL,
    priority double precision NOT NULL DEFAULT 0
);
CREATE INDEX next_job ON tournament_pairing_queue (priority DESC, id) WHERE status = 'pending';
CREATE INDEX active_jobs ON tournament_pairing_queue (status, round_id) WHERE status IN ('pending', 'playing');
CREATE INDEX round_jobs ON tournament_pairing_queue (round_id);
CREATE INDEX job_epochs ON tournament_pairing_queue (enqueued_epoch);

CREATE TABLE tournament_gauntlet_queue (
    epoch integer PRIMARY KEY,
    learner_entry_id bigint NOT NULL REFERENCES league_entries,
    historical_entry_id bigint NOT NULL REFERENCES league_entries,
    games_per_matchup integer NOT NULL,
    status text NOT NULL DEFAULT 'pending'
);

CREATE TABLE league_results (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    epoch integer NOT NULL,
    pairing_id bigint UNIQUE REFERENCES tournament_pairing_queue,
    local_id bigint,
    entry_a_id bigint NOT NULL REFERENCES league_entries,
    entry_b_id bigint NOT NULL REFERENCES league_entries,
    match_type text NOT NULL,
    role_a text NOT NULL,
    role_b text NOT NULL,
    num_games integer NOT NULL CHECK (num_games > 0),
    wins_a integer NOT NULL CHECK (wins_a >= 0),
    wins_b integer NOT NULL CHECK (wins_b >= 0),
    draws integer NOT NULL CHECK (draws >= 0),
    elo_before_a double precision,
    elo_after_a double precision,
    elo_before_b double precision,
    elo_after_b double precision,
    training_updates_a integer,
    training_updates_b integer,
    recorded_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    CHECK (num_games = wins_a + wins_b + draws),
    CHECK (epoch = 0 OR num_nonnulls(pairing_id, local_id) = 1),
    UNIQUE (epoch, local_id)
);
CREATE INDEX result_times ON league_results (recorded_at);
CREATE INDEX results_a ON league_results (entry_a_id);
CREATE INDEX results_b ON league_results (entry_b_id);

CREATE TABLE elo_history (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    entry_id bigint NOT NULL REFERENCES league_entries,
    epoch integer NOT NULL,
    elo_rating double precision NOT NULL,
    recorded_at timestamptz NOT NULL DEFAULT clock_timestamp()
);
CREATE INDEX rating_series ON elo_history (entry_id, epoch, id);

CREATE TABLE head_to_head (
    entry_a_id bigint NOT NULL REFERENCES league_entries,
    entry_b_id bigint NOT NULL REFERENCES league_entries,
    wins_a bigint NOT NULL,
    wins_b bigint NOT NULL,
    draws bigint NOT NULL,
    games bigint NOT NULL,
    last_epoch integer NOT NULL,
    updated_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    PRIMARY KEY (entry_a_id, entry_b_id),
    CHECK (entry_a_id < entry_b_id)
);

CREATE TABLE game_features (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    checkpoint_id bigint NOT NULL REFERENCES league_entries,
    opponent_id bigint NOT NULL REFERENCES league_entries,
    epoch integer NOT NULL,
    side text NOT NULL,
    result text NOT NULL,
    total_plies integer NOT NULL,
    first_action integer,
    opening_seq_3 text,
    opening_seq_6 text,
    rook_moved_ply integer,
    king_displacement_20 integer NOT NULL DEFAULT 0,
    first_capture_ply integer,
    first_check_ply integer,
    first_drop_ply integer,
    num_checks integer NOT NULL DEFAULT 0,
    num_captures integer NOT NULL DEFAULT 0,
    num_drops integer NOT NULL DEFAULT 0,
    num_promotions integer NOT NULL DEFAULT 0,
    num_early_drops integer NOT NULL DEFAULT 0,
    rook_moves_in_20 integer NOT NULL DEFAULT 0,
    king_moves_in_30 integer NOT NULL DEFAULT 0,
    num_repetitions integer NOT NULL DEFAULT 0,
    termination_reason integer NOT NULL DEFAULT 0,
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX checkpoint_features ON game_features (checkpoint_id);
CREATE INDEX opponent_features ON game_features (opponent_id);
CREATE INDEX feature_epochs ON game_features (epoch);
CREATE TABLE style_profiles (
    checkpoint_id bigint PRIMARY KEY REFERENCES league_entries,
    profile jsonb NOT NULL,
    updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE training_state (
    id integer PRIMARY KEY CHECK (id = 1),
    learner_entry_id bigint NOT NULL REFERENCES league_entries,
    epoch integer NOT NULL,
    step bigint NOT NULL
);
CREATE TABLE metrics (
    epoch integer PRIMARY KEY,
    step bigint NOT NULL,
    policy_loss double precision NOT NULL
);
