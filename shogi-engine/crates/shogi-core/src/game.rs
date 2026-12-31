//! GameState — make/unmake moves, legal move generation, and game lifecycle.

use std::collections::HashMap;

use crate::attack::{AttackMap, compute_attack_map};
use crate::movegen::{generate_pseudo_legal_board_moves, generate_pseudo_legal_drops};
use crate::movelist::MoveList;
use crate::piece::Piece;
use crate::position::Position;
use crate::types::{Color, GameResult, HandPieceType, Move, PieceType, ShogiError, Square};
use crate::zobrist::ZOBRIST;

// ---------------------------------------------------------------------------
// UndoInfo
// ---------------------------------------------------------------------------

/// Information needed to reverse a `make_move` call.
#[derive(Debug, Clone)]
pub struct UndoInfo {
    pub captured: Option<Piece>,
    pub prev_result: GameResult,
    pub prev_hash: u64,
    pub prev_attack_map: AttackMap,
    pub was_in_check: bool,
}

// ---------------------------------------------------------------------------
// Helper: compute pawn columns from scratch
// ---------------------------------------------------------------------------

/// Scan the board for unpromoted pawns and return a per-color, per-column presence map.
pub fn compute_pawn_columns(pos: &Position) -> [[bool; 9]; 2] {
    let mut cols = [[false; 9]; 2];
    for idx in 0..Square::NUM_SQUARES {
        let sq = Square::new_unchecked(idx as u8);
        if let Some(piece) = pos.piece_at(sq)
            && piece.piece_type() == PieceType::Pawn
            && !piece.is_promoted()
        {
            cols[piece.color() as usize][sq.col() as usize] = true;
        }
    }
    cols
}

// ---------------------------------------------------------------------------
// GameState
// ---------------------------------------------------------------------------

pub struct GameState {
    pub position: Position,
    pub attack_map: AttackMap,
    pub pawn_columns: [[bool; 9]; 2],
    pub repetition_map: HashMap<u64, u8>,
    pub check_history: Vec<bool>,
    pub hash_history: Vec<u64>,
    pub ply: u32,
    pub max_ply: u32,
    pub result: GameResult,
}

impl Default for GameState {
    fn default() -> Self {
        Self::with_max_ply(500)
    }
}

impl GameState {
    // -----------------------------------------------------------------------
    // Constructors
    // -----------------------------------------------------------------------

    /// Standard starting position with max_ply = 500.
    pub fn new() -> GameState {
        Self::default()
    }

    /// Standard starting position with a custom max_ply.
    pub fn with_max_ply(max_ply: u32) -> GameState {
        let position = Position::startpos();
        Self::from_position(position, max_ply)
    }

    /// Parse a playable SFEN position. Unlike structural `Position` parsing,
    /// this requires both kings, physically possible material totals, and a
    /// turn consistent with the nonmoving king being safe. Unpromoted pieces
    /// must have room to move, and each player may have only one unpromoted pawn
    /// per file.
    pub fn from_sfen(sfen: &str, max_ply: u32) -> Result<GameState, ShogiError> {
        Self::from_sfen_with_ply_offset(sfen, max_ply).map(|(game, _)| game)
    }

    /// Parse a playable SFEN and return the preceding ply count separately.
    /// Only moves made from this position count toward history and termination.
    pub fn from_sfen_with_ply_offset(
        sfen: &str,
        max_ply: u32,
    ) -> Result<(GameState, u32), ShogiError> {
        let (position, ply_offset) = Position::from_sfen_with_ply_offset(sfen)?;
        let mut kings = [0u8; 2];
        let mut material = [0u16; HandPieceType::COUNT];
        let mut pawn_files = [[false; 9]; 2];
        for (idx, raw) in position.board.iter().copied().enumerate() {
            if let Some(piece) = Piece::from_u8(raw) {
                if !piece.is_promoted() {
                    if crate::movegen::must_promote(
                        piece.piece_type(),
                        (idx / 9) as u8,
                        piece.color(),
                    ) {
                        return Err(ShogiError::InvalidSfen(
                            "unpromoted piece on a rank where it cannot move".into(),
                        ));
                    }
                    if piece.piece_type() == PieceType::Pawn {
                        let file = &mut pawn_files[piece.color() as usize][idx % 9];
                        if *file {
                            return Err(ShogiError::InvalidSfen(
                                "multiple unpromoted pawns of one player on the same file".into(),
                            ));
                        }
                        *file = true;
                    }
                }
                if let Some(hpt) = HandPieceType::from_piece_type(piece.piece_type()) {
                    material[hpt.index()] += 1;
                } else {
                    kings[piece.color() as usize] += 1;
                }
            }
        }
        if kings != [1, 1] {
            return Err(ShogiError::InvalidSfen(
                "playable position requires exactly one king per player".into(),
            ));
        }
        let maxima = [18, 4, 4, 4, 4, 2, 2];
        for hpt in HandPieceType::ALL {
            let idx = hpt.index();
            for color in [Color::Black, Color::White] {
                material[idx] += u16::from(position.hand_count(color, hpt));
            }
            if material[idx] > maxima[idx] {
                return Err(ShogiError::InvalidSfen(format!(
                    "too many {hpt:?} pieces in playable position"
                )));
            }
        }
        let game = Self::from_position(position, max_ply);
        if game.is_color_in_check(game.position.current_player.opponent()) {
            return Err(ShogiError::InvalidSfen(
                "nonmoving player's king cannot be in check".into(),
            ));
        }
        Ok((game, ply_offset))
    }

    /// Build a GameState from an already-constructed Position.
    pub fn from_position(position: Position, max_ply: u32) -> GameState {
        let attack_map = compute_attack_map(&position);
        let pawn_columns = compute_pawn_columns(&position);
        let mut repetition_map = HashMap::with_capacity(max_ply as usize);
        repetition_map.insert(position.hash, 1);

        GameState {
            position,
            attack_map,
            pawn_columns,
            repetition_map,
            check_history: Vec::new(),
            hash_history: Vec::new(),
            ply: 0,
            max_ply,
            result: GameResult::InProgress,
        }
    }

    // -----------------------------------------------------------------------
    // Queries
    // -----------------------------------------------------------------------

    /// O(1) check detection: is the current player's king attacked by the opponent?
    pub fn is_in_check(&self) -> bool {
        self.is_color_in_check(self.position.current_player)
    }

    /// Is the given player's king attacked by their opponent?
    /// Unlike `is_in_check()`, this checks a specific player regardless of whose turn it is.
    pub fn is_color_in_check(&self, color: Color) -> bool {
        let opponent = color.opponent();
        if let Some(king_sq) = self.position.find_king(color) {
            self.attack_map[opponent as usize][king_sq.index()] > 0
        } else {
            false
        }
    }

    // -----------------------------------------------------------------------
    // make_move
    // -----------------------------------------------------------------------

    /// Apply `mv` to the position, returning undo information.
    ///
    /// This is the hot path. Hash updates are incremental via XOR.
    pub fn make_move(&mut self, mv: Move) -> UndoInfo {
        let z = &*ZOBRIST;

        // Save state for undo.
        let prev_hash = self.position.hash;
        let prev_result = self.result;
        let prev_attack_map = self.attack_map;
        let was_in_check = self.is_in_check();

        // Record history BEFORE the move.
        self.hash_history.push(self.position.hash);
        self.check_history.push(was_in_check);

        let mover_color = self.position.current_player;
        let mut captured: Option<Piece> = None;

        match mv {
            Move::Board { from, to, promote } => {
                let moving_piece = self
                    .position
                    .piece_at(from)
                    .expect("make_move: no piece at from square");

                // 1. Remove piece from `from`.
                self.position.hash ^= z.hash_piece_at(from, moving_piece);
                self.position.clear_square(from);

                // 2. Handle capture at `to`.
                if let Some(cap) = self.position.piece_at(to) {
                    captured = Some(cap);
                    self.position.hash ^= z.hash_piece_at(to, cap);
                    self.position.clear_square(to);

                    // Add base piece type to mover's hand.
                    // Promoted pieces revert to their unpromoted type in hand.
                    let hand_type = HandPieceType::from_piece_type(cap.piece_type())
                        .expect("captured piece must have a valid hand type (not king)");
                    let old_count = self.position.hand_count(mover_color, hand_type);
                    // XOR out old hand hash, XOR in new hand hash.
                    if old_count > 0 {
                        self.position.hash ^= z.hash_hand(mover_color, hand_type, old_count);
                    }
                    let new_count = old_count + 1;
                    self.position.hash ^= z.hash_hand(mover_color, hand_type, new_count);
                    self.position
                        .set_hand_count(mover_color, hand_type, new_count);
                }

                // 3. Place piece at `to` (possibly promoted).
                let placed_piece = if promote {
                    moving_piece.promote()
                } else {
                    moving_piece
                };
                self.position.set_piece(to, placed_piece);
                self.position.hash ^= z.hash_piece_at(to, placed_piece);

                // 4. Update pawn_columns if relevant.
                let pt = moving_piece.piece_type();
                if pt == PieceType::Pawn && !moving_piece.is_promoted() {
                    // Pawn left `from` column.
                    // We need to check if there's still an unpromoted pawn of
                    // the same color on that column.
                    self.update_pawn_column_for(mover_color, from.col());
                }
                if let Some(cap) = captured
                    && cap.piece_type() == PieceType::Pawn
                    && !cap.is_promoted()
                {
                    let opp = mover_color.opponent();
                    self.update_pawn_column_for(opp, to.col());
                }
                // If a pawn was placed (not promoted), mark the destination column.
                if pt == PieceType::Pawn && !promote && !moving_piece.is_promoted() {
                    self.pawn_columns[mover_color as usize][to.col() as usize] = true;
                }
                // If the pawn promoted, the destination column loses our pawn.
                if pt == PieceType::Pawn && promote && !moving_piece.is_promoted() {
                    // Already handled by the from-column update above if same column.
                    // If different column... well, pawns only move forward, same column.
                    // But to be safe, update the to-column too.
                    self.update_pawn_column_for(mover_color, to.col());
                }
            }

            Move::Drop {
                to,
                piece_type: hpt,
            } => {
                // 1. Decrement hand count with hash updates.
                let old_count = self.position.hand_count(mover_color, hpt);
                debug_assert!(old_count > 0, "make_move: dropping piece not in hand");
                self.position.hash ^= z.hash_hand(mover_color, hpt, old_count);
                let new_count = old_count - 1;
                if new_count > 0 {
                    self.position.hash ^= z.hash_hand(mover_color, hpt, new_count);
                }
                self.position.set_hand_count(mover_color, hpt, new_count);

                // 2. Place piece on board.
                let piece = Piece::new(hpt.to_piece_type(), mover_color, false);
                self.position.set_piece(to, piece);
                self.position.hash ^= z.hash_piece_at(to, piece);

                // 3. Update pawn_columns if pawn.
                if hpt == HandPieceType::Pawn {
                    self.pawn_columns[mover_color as usize][to.col() as usize] = true;
                }
            }
        }

        // 5. Flip side to move.
        self.position.hash ^= z.side_to_move;
        self.position.current_player = mover_color.opponent();

        // 6. Recompute attack map from scratch.
        self.attack_map = compute_attack_map(&self.position);

        // 7. Update repetition map.
        *self.repetition_map.entry(self.position.hash).or_insert(0) += 1;

        // 8. Increment ply.
        self.ply += 1;

        UndoInfo {
            captured,
            prev_result,
            prev_hash,
            prev_attack_map,
            was_in_check,
        }
    }

    // -----------------------------------------------------------------------
    // unmake_move
    // -----------------------------------------------------------------------

    /// Reverse a `make_move` call using the provided undo information.
    pub fn unmake_move(&mut self, mv: Move, undo: UndoInfo) {
        // 1. Decrement repetition count for current hash.
        let count = self
            .repetition_map
            .get_mut(&self.position.hash)
            .expect("unmake_move: current hash not in repetition map");
        if *count <= 1 {
            self.repetition_map.remove(&self.position.hash);
        } else {
            *count -= 1;
        }

        // 2. Flip side to move back.
        self.position.current_player = self.position.current_player.opponent();
        let mover_color = self.position.current_player;

        // 3. Reverse the board changes.
        match mv {
            Move::Board { from, to, promote } => {
                // Remove placed piece from `to`.
                let placed = self
                    .position
                    .piece_at(to)
                    .expect("unmake_move: no piece at to square");

                // Restore original piece at `from`.
                let original = if promote { placed.unpromote() } else { placed };
                self.position.set_piece(from, original);
                self.position.clear_square(to);

                // Restore captured piece at `to` if any.
                if let Some(cap) = undo.captured {
                    self.position.set_piece(to, cap);

                    // Restore hand: decrement the captured piece's base type from mover's hand.
                    let hand_type = HandPieceType::from_piece_type(cap.piece_type())
                        .expect("captured piece must have valid hand type");
                    let cur_count = self.position.hand_count(mover_color, hand_type);
                    debug_assert!(cur_count > 0, "unmake_move: hand count already 0");
                    self.position
                        .set_hand_count(mover_color, hand_type, cur_count - 1);
                }
            }

            Move::Drop {
                to,
                piece_type: hpt,
            } => {
                // Remove dropped piece from board.
                self.position.clear_square(to);

                // Restore hand count.
                let cur_count = self.position.hand_count(mover_color, hpt);
                self.position
                    .set_hand_count(mover_color, hpt, cur_count + 1);
            }
        }

        // 4. Restore hash.
        self.position.hash = undo.prev_hash;

        // 5. Restore attack map.
        self.attack_map = undo.prev_attack_map;

        // 6. Recompute pawn columns from scratch (simpler than tracking incrementally).
        self.pawn_columns = compute_pawn_columns(&self.position);

        // 7. Pop history.
        self.hash_history.pop();
        self.check_history.pop();

        // 8. Restore lifecycle state, including any adjudication after make_move.
        self.ply -= 1;
        self.result = undo.prev_result;
    }

    // -----------------------------------------------------------------------
    // legal_moves
    // -----------------------------------------------------------------------

    /// Generate all legal moves for the current player.
    ///
    /// Uses make/unmake to filter pseudo-legal moves by king safety.
    pub fn legal_moves(&mut self) -> Vec<Move> {
        let color = self.position.current_player;

        // Generate pseudo-legal moves.
        let mut candidates = Vec::with_capacity(128);
        generate_pseudo_legal_board_moves(&self.position, color, &mut candidates);
        generate_pseudo_legal_drops(&self.position, color, &mut candidates);

        // Filter by nifu for pawn drops, then by king safety.
        let mut legal = Vec::with_capacity(candidates.len());
        for mv in candidates {
            // Nifu and uchi-fu-zume checks for pawn drops.
            if let Move::Drop {
                to,
                piece_type: HandPieceType::Pawn,
            } = mv
            {
                if self.pawn_columns[color as usize][to.col() as usize] {
                    continue; // Already have an unpromoted pawn on this column.
                }
                if crate::rules::is_uchi_fu_zume(self, to, color) {
                    continue; // Pawn drop would deliver checkmate (illegal).
                }
            }

            // King safety: make the move and check if our king is safe.
            let undo = self.make_move(mv);

            // After make_move, current_player has flipped. The "mover" is now the
            // opponent from the perspective of the new current_player.
            // We need to check that the mover's king is NOT attacked by the new
            // current player (i.e., the mover left their king in check).
            let mover = self.position.current_player.opponent(); // == color
            let king_safe = if let Some(king_sq) = self.position.find_king(mover) {
                self.attack_map[self.position.current_player as usize][king_sq.index()] == 0
            } else {
                // No king — shouldn't happen, but treat as illegal.
                false
            };

            self.unmake_move(mv, undo);

            if king_safe {
                legal.push(mv);
            }
        }

        legal
    }

    // -----------------------------------------------------------------------
    // Hot-path move generation API
    // -----------------------------------------------------------------------

    /// Hot-path API: generate legal moves into a caller-owned `MoveList`.
    ///
    /// Clears `move_list` before filling it. Avoids all heap allocation.
    pub fn generate_legal_moves_into(&mut self, move_list: &mut MoveList) {
        move_list.clear();
        let color = self.position.current_player;

        // Generate pseudo-legal moves into a temporary Vec.
        // We reuse the same filtering logic as legal_moves().
        let mut candidates = Vec::with_capacity(128);
        generate_pseudo_legal_board_moves(&self.position, color, &mut candidates);
        generate_pseudo_legal_drops(&self.position, color, &mut candidates);

        for mv in candidates {
            // Nifu and uchi-fu-zume checks for pawn drops.
            if let Move::Drop {
                to,
                piece_type: HandPieceType::Pawn,
            } = mv
            {
                if self.pawn_columns[color as usize][to.col() as usize] {
                    continue;
                }
                if crate::rules::is_uchi_fu_zume(self, to, color) {
                    continue;
                }
            }

            // King safety check via make/unmake.
            let undo = self.make_move(mv);
            let mover = self.position.current_player.opponent();
            let king_safe = if let Some(king_sq) = self.position.find_king(mover) {
                self.attack_map[self.position.current_player as usize][king_sq.index()] == 0
            } else {
                false
            };
            self.unmake_move(mv, undo);

            if king_safe {
                move_list.push(mv);
            }
        }
    }

    /// Hot-path API: write a legal action mask into a caller-owned buffer.
    ///
    /// Sets `mask[encode_fn(mv)] = true` for every legal move `mv`.
    /// Fills the rest of the mask with `false` first.
    pub fn write_legal_mask_into(&mut self, mask: &mut [bool], encode_fn: &dyn Fn(Move) -> usize) {
        mask.fill(false);
        let mut move_list = MoveList::new();
        self.generate_legal_moves_into(&mut move_list);
        for mv in move_list.iter() {
            let idx = encode_fn(*mv);
            debug_assert!(idx < mask.len(), "encoded action index out of mask bounds");
            mask[idx] = true;
        }
    }

    // -----------------------------------------------------------------------
    // check_termination
    // -----------------------------------------------------------------------

    /// Check if the game has ended. Updates `self.result` if a terminal condition
    /// is detected.
    ///
    /// Checks in order:
    /// 1. Sennichite / perpetual check
    /// 2. Checkmate / stalemate (no legal moves)
    /// 3. Impasse (automatic 24-point adjudication)
    /// 4. Max ply reached, only if the game has no genuine terminal outcome
    pub fn check_termination(&mut self) {
        self.adjudicate_position();
        if !self.result.is_terminal() && self.ply >= self.max_ply {
            self.result = GameResult::MaxMoves;
        }
    }

    /// Apply board and history rules and return the moves still playable.
    /// Recorded games are not subject to a training environment's ply cutoff.
    pub fn adjudicate_position(&mut self) -> Vec<Move> {
        if self.result.is_terminal() {
            return Vec::new();
        }
        if let Some(result) = crate::rules::check_sennichite(self) {
            self.result = result;
            return Vec::new();
        }
        let moves = self.legal_moves();
        if moves.is_empty() {
            // In Shogi both checkmate and stalemate lose for the side to move.
            self.result = GameResult::Checkmate {
                winner: self.position.current_player.opponent(),
            };
        } else if let Some(result) = crate::rules::check_impasse(self) {
            self.result = result;
        } else {
            return moves;
        }
        Vec::new()
    }

    // -----------------------------------------------------------------------
    // Internal helpers
    // -----------------------------------------------------------------------

    /// Recompute `pawn_columns[color][col]` by scanning that column.
    fn update_pawn_column_for(&mut self, color: Color, col: u8) {
        let color_idx = color as usize;
        let col_idx = col as usize;
        self.pawn_columns[color_idx][col_idx] = false;
        for row in 0u8..9 {
            let sq = Square::from_row_col(row, col).unwrap();
            if let Some(piece) = self.position.piece_at(sq)
                && piece.color() == color
                && piece.piece_type() == PieceType::Pawn
                && !piece.is_promoted()
            {
                self.pawn_columns[color_idx][col_idx] = true;
                return;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attack::compute_attack_map;
    use crate::movelist::MoveList;
    use crate::piece::Piece;

    #[test]
    fn undo_after_adjudication_restores_live_game() {
        let mut game = GameState::with_max_ply(1);
        let before = game.position.clone();
        let mv = game.legal_moves()[0];
        let undo = game.make_move(mv);
        game.check_termination();
        assert_eq!(game.result, GameResult::MaxMoves);
        game.unmake_move(mv, undo);
        assert!(game.position == before);
        assert_eq!(game.ply, 0);
        game.check_termination();
        assert_eq!(
            game.result,
            GameResult::InProgress,
            "undo leaves a terminal result on the restored initial position"
        );
    }

    #[test]
    fn undo_checkmate_does_not_poison_another_branch() {
        let mut game = GameState::from_sfen("k8/9/1K7/9/9/9/9/9/9 b G 1", 500).unwrap();
        let mate = Move::Drop {
            to: Square::from_row_col(1, 0).unwrap(),
            piece_type: HandPieceType::Gold,
        };
        assert!(game.legal_moves().contains(&mate));
        let undo = game.make_move(mate);
        game.check_termination();
        assert_eq!(
            game.result,
            GameResult::Checkmate {
                winner: Color::Black
            }
        );
        game.unmake_move(mate, undo);
        let quiet = Move::Drop {
            to: Square::from_row_col(4, 4).unwrap(),
            piece_type: HandPieceType::Gold,
        };
        assert!(game.legal_moves().contains(&quiet));
        game.make_move(quiet);
        assert!(!game.is_in_check());
        assert!(!game.legal_moves().is_empty());
        game.check_termination();
        assert_eq!(
            game.result,
            GameResult::InProgress,
            "a quiet sibling branch inherits the previous branch's checkmate"
        );
    }

    #[test]
    fn test_playable_sfen_pawn_files_respect_color_and_promotion() {
        for color in [Color::Black, Color::White] {
            for other_color in [color, color.opponent()] {
                for promoted in [false, true] {
                    let mut pos = Position::from_sfen("8k/9/9/9/9/9/9/9/8K b - 1").unwrap();
                    pos.set_piece(
                        Square::from_row_col(4, 4).unwrap(),
                        Piece::new(PieceType::Pawn, color, false),
                    );
                    pos.set_piece(
                        Square::from_row_col(5, 4).unwrap(),
                        Piece::new(PieceType::Pawn, other_color, promoted),
                    );
                    let sfen = pos.to_sfen();
                    assert!(Position::from_sfen(&sfen).is_ok());
                    assert_eq!(
                        GameState::from_sfen(&sfen, 500).is_ok(),
                        color != other_color || promoted,
                        "{sfen}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_playable_sfen_dead_ranks_for_both_colors() {
        for color in [Color::Black, Color::White] {
            for pt in [PieceType::Pawn, PieceType::Lance, PieceType::Knight] {
                for row in 0..9 {
                    for promoted in [false, true] {
                        let mut pos = Position::from_sfen("8k/9/9/9/9/9/9/9/8K b - 1").unwrap();
                        pos.set_piece(
                            Square::from_row_col(row, 4).unwrap(),
                            Piece::new(pt, color, promoted),
                        );
                        let ranks_remaining = if color == Color::Black { row } else { 8 - row };
                        let minimum_ranks = if pt == PieceType::Knight { 2 } else { 1 };
                        let sfen = pos.to_sfen();
                        assert!(Position::from_sfen(&sfen).is_ok());
                        assert_eq!(
                            GameState::from_sfen(&sfen, 500).is_ok(),
                            promoted || ranks_remaining >= minimum_ranks,
                            "{sfen}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_from_sfen_rejects_missing_or_duplicate_kings() {
        for board in [
            "9/9/9/9/9/9/9/9/4K4",
            "4k4/9/9/9/9/9/9/9/9",
            "4k4/9/9/9/9/9/9/9/3KK4",
            "3kk4/9/9/9/9/9/9/9/4K4",
        ] {
            assert!(GameState::from_sfen(&format!("{board} b - 1"), 500).is_err());
        }
    }

    #[test]
    fn test_from_sfen_rejects_a_checked_nonmoving_king() {
        assert!(GameState::from_sfen("4k4/4R4/9/9/9/9/9/9/4K4 b - 1", 500).is_err());
        assert!(GameState::from_sfen("4k4/9/9/9/9/9/9/4r4/4K4 w - 1", 500).is_err());
        assert!(GameState::from_sfen("9/9/9/9/4k4/4K4/9/9/9 b - 1", 500).is_err());
    }

    #[test]
    fn test_from_sfen_allows_the_moving_king_to_be_in_check() {
        let mut game = GameState::from_sfen("4k4/4R4/9/9/9/9/9/9/4K4 w - 1", 500)
            .expect("a checked player must be allowed to answer the check");
        assert!(game.is_in_check());
        assert!(!game.legal_moves().is_empty());
    }

    #[test]
    fn test_from_sfen_rejects_excess_global_material_before_capture() {
        // 18 in hand plus the pawn on board would overflow the hash table on capture.
        assert!(GameState::from_sfen("4k4/9/9/9/4p4/9/9/9/4K4 b 18P 1", 500).is_err());
        // Promoted pieces still contribute their base type to the global total.
        assert!(GameState::from_sfen("4k4/9/9/9/4+r4/9/9/9/4K4 b 2R 1", 500).is_err());
    }
    use crate::types::{Color, GameResult, HandPieceType, Move, PieceType, Square};

    // -----------------------------------------------------------------------
    // test_make_unmake_roundtrip
    // -----------------------------------------------------------------------

    #[test]
    fn test_make_unmake_roundtrip() {
        let mut gs = GameState::new();
        let original_hash = gs.position.hash;
        let original_board = gs.position.board;
        let original_hands = gs.position.hands;

        let moves = gs.legal_moves();
        assert!(!moves.is_empty(), "opening must have legal moves");

        for mv in moves {
            let undo = gs.make_move(mv);
            gs.unmake_move(mv, undo);

            assert_eq!(
                gs.position.hash, original_hash,
                "hash mismatch after make/unmake of {:?}",
                mv
            );
            assert_eq!(
                gs.position.board, original_board,
                "board mismatch after make/unmake of {:?}",
                mv
            );
            assert_eq!(
                gs.position.hands, original_hands,
                "hands mismatch after make/unmake of {:?}",
                mv
            );
        }
    }

    // -----------------------------------------------------------------------
    // test_hash_matches_recomputation_after_move
    // -----------------------------------------------------------------------

    #[test]
    fn test_hash_matches_recomputation_after_move() {
        let mut gs = GameState::new();
        let moves = gs.legal_moves();

        for mv in moves {
            let undo = gs.make_move(mv);

            let recomputed = gs.position.compute_hash();
            assert_eq!(
                gs.position.hash, recomputed,
                "incremental hash != recomputed hash after {:?}",
                mv
            );

            gs.unmake_move(mv, undo);
        }
    }

    // -----------------------------------------------------------------------
    // test_attack_map_matches_recomputation_after_move
    // -----------------------------------------------------------------------

    #[test]
    fn test_attack_map_matches_recomputation_after_move() {
        let mut gs = GameState::new();
        let moves = gs.legal_moves();

        for mv in moves {
            let undo = gs.make_move(mv);

            let recomputed = compute_attack_map(&gs.position);
            assert_eq!(
                gs.attack_map, recomputed,
                "attack map mismatch after {:?}",
                mv
            );

            gs.unmake_move(mv, undo);
        }
    }

    // -----------------------------------------------------------------------
    // test_legal_moves_opening_count
    // -----------------------------------------------------------------------

    #[test]
    fn test_legal_moves_opening_count() {
        let mut gs = GameState::new();
        let moves = gs.legal_moves();
        assert_eq!(
            moves.len(),
            30,
            "standard Shogi opening must have exactly 30 legal moves, got {}",
            moves.len()
        );
    }

    // -----------------------------------------------------------------------
    // test_in_check_detection
    // -----------------------------------------------------------------------

    #[test]
    fn test_in_check_detection() {
        // Set up a position where Black's king is attacked by a White rook.
        // Black king at (8,4), White rook on (4,4) with clear column.
        let mut pos = Position::empty();
        pos.set_piece(
            Square::from_row_col(8, 4).unwrap(),
            Piece::new(PieceType::King, Color::Black, false),
        );
        pos.set_piece(
            Square::from_row_col(0, 4).unwrap(),
            Piece::new(PieceType::King, Color::White, false),
        );
        pos.set_piece(
            Square::from_row_col(4, 4).unwrap(),
            Piece::new(PieceType::Rook, Color::White, false),
        );
        pos.current_player = Color::Black;
        pos.hash = pos.compute_hash();

        let gs = GameState::from_position(pos, 500);
        assert!(
            gs.is_in_check(),
            "Black king should be in check from White rook"
        );
    }

    // -----------------------------------------------------------------------
    // test_capture_adds_to_hand
    // -----------------------------------------------------------------------

    #[test]
    fn test_capture_adds_to_hand() {
        // Place Black pawn at (5,4) and White pawn at (4,4).
        // Move Black pawn forward to capture White pawn.
        let mut pos = Position::empty();
        pos.set_piece(
            Square::from_row_col(8, 4).unwrap(),
            Piece::new(PieceType::King, Color::Black, false),
        );
        pos.set_piece(
            Square::from_row_col(0, 4).unwrap(),
            Piece::new(PieceType::King, Color::White, false),
        );
        pos.set_piece(
            Square::from_row_col(5, 4).unwrap(),
            Piece::new(PieceType::Pawn, Color::Black, false),
        );
        pos.set_piece(
            Square::from_row_col(4, 4).unwrap(),
            Piece::new(PieceType::Pawn, Color::White, false),
        );
        pos.current_player = Color::Black;
        pos.hash = pos.compute_hash();

        let mut gs = GameState::from_position(pos, 500);

        assert_eq!(gs.position.hand_count(Color::Black, HandPieceType::Pawn), 0);

        let capture_move = Move::Board {
            from: Square::from_row_col(5, 4).unwrap(),
            to: Square::from_row_col(4, 4).unwrap(),
            promote: false,
        };
        let _undo = gs.make_move(capture_move);

        assert_eq!(
            gs.position.hand_count(Color::Black, HandPieceType::Pawn),
            1,
            "Black should have 1 pawn in hand after capture"
        );
    }

    // -----------------------------------------------------------------------
    // test_nifu_prevented
    // -----------------------------------------------------------------------

    #[test]
    fn test_nifu_prevented() {
        // Set up: Black has a pawn on col 4 and a pawn in hand.
        // Legal moves should NOT include dropping a pawn on col 4.
        let mut pos = Position::empty();
        pos.set_piece(
            Square::from_row_col(8, 4).unwrap(),
            Piece::new(PieceType::King, Color::Black, false),
        );
        pos.set_piece(
            Square::from_row_col(0, 4).unwrap(),
            Piece::new(PieceType::King, Color::White, false),
        );
        pos.set_piece(
            Square::from_row_col(6, 4).unwrap(),
            Piece::new(PieceType::Pawn, Color::Black, false),
        );
        pos.set_hand_count(Color::Black, HandPieceType::Pawn, 1);
        pos.current_player = Color::Black;
        pos.hash = pos.compute_hash();

        let mut gs = GameState::from_position(pos, 500);
        let moves = gs.legal_moves();

        // No pawn drop on column 4 should appear.
        let nifu_drops: Vec<_> = moves
            .iter()
            .filter(|m| {
                if let Move::Drop {
                    to,
                    piece_type: HandPieceType::Pawn,
                } = m
                {
                    to.col() == 4
                } else {
                    false
                }
            })
            .collect();

        assert!(
            nifu_drops.is_empty(),
            "Nifu: pawn drops on col 4 should be excluded, but found {:?}",
            nifu_drops
        );

        // But pawn drops on other columns should be allowed (where squares are empty).
        let other_col_drops: Vec<_> = moves
            .iter()
            .filter(|m| {
                if let Move::Drop {
                    to,
                    piece_type: HandPieceType::Pawn,
                } = m
                {
                    to.col() != 4
                } else {
                    false
                }
            })
            .collect();

        assert!(
            !other_col_drops.is_empty(),
            "Pawn drops on other columns should be allowed"
        );
    }

    // -----------------------------------------------------------------------
    // test_ply_tracking
    // -----------------------------------------------------------------------

    #[test]
    fn test_ply_tracking() {
        let mut gs = GameState::new();
        assert_eq!(gs.ply, 0);

        let moves = gs.legal_moves();
        let mv = moves[0];
        let undo = gs.make_move(mv);
        assert_eq!(gs.ply, 1);

        gs.unmake_move(mv, undo);
        assert_eq!(gs.ply, 0);
    }

    // -----------------------------------------------------------------------
    // test_check_termination_max_ply
    // -----------------------------------------------------------------------

    #[test]
    fn test_check_termination_max_ply() {
        let mut gs = GameState::with_max_ply(0);
        gs.check_termination();
        assert_eq!(gs.result, GameResult::MaxMoves);
    }

    // -----------------------------------------------------------------------
    // test_check_termination_checkmate
    // -----------------------------------------------------------------------

    #[test]
    fn test_check_termination_checkmate() {
        // A contrived checkmate: Black king at (0,0) hemmed in.
        // White rook on (0,8) gives check along row 0.
        // White gold at (1,1) controls escape squares (0,1), (1,0).
        // White rook on (8,1) covers (1,1) so king can't capture gold.
        let mut pos = Position::empty();
        pos.set_piece(
            Square::from_row_col(0, 0).unwrap(),
            Piece::new(PieceType::King, Color::Black, false),
        );
        pos.set_piece(
            Square::from_row_col(8, 8).unwrap(),
            Piece::new(PieceType::King, Color::White, false),
        );
        // Rook giving check along row 0.
        pos.set_piece(
            Square::from_row_col(0, 8).unwrap(),
            Piece::new(PieceType::Rook, Color::White, false),
        );
        // Gold covering (0,1), (1,0), and occupying (1,1).
        pos.set_piece(
            Square::from_row_col(1, 1).unwrap(),
            Piece::new(PieceType::Gold, Color::White, false),
        );
        // Second rook covering col 1 to protect the gold at (1,1).
        pos.set_piece(
            Square::from_row_col(8, 1).unwrap(),
            Piece::new(PieceType::Rook, Color::White, false),
        );
        pos.current_player = Color::Black;
        pos.hash = pos.compute_hash();

        let mut gs = GameState::from_position(pos, 500);
        gs.check_termination();
        assert_eq!(
            gs.result,
            GameResult::Checkmate {
                winner: Color::White
            },
            "Black should be checkmated"
        );
    }

    // -----------------------------------------------------------------------
    // test_from_sfen
    // -----------------------------------------------------------------------

    #[test]
    fn test_from_sfen() {
        let gs = GameState::from_sfen(
            "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",
            500,
        )
        .expect("failed to parse SFEN");

        assert_eq!(gs.position.current_player, Color::Black);
        assert_eq!(gs.ply, 0);
        assert_eq!(gs.max_ply, 500);
        assert_eq!(gs.result, GameResult::InProgress);
    }

    // -----------------------------------------------------------------------
    // test_hot_path_matches_ergonomic
    // -----------------------------------------------------------------------

    #[test]
    fn test_hot_path_matches_ergonomic() {
        let mut gs = GameState::new();

        // Collect moves from the ergonomic Vec-based API.
        let mut ergonomic = gs.legal_moves();
        ergonomic.sort_by_key(|m| format!("{:?}", m));

        // Collect moves from the hot-path MoveList API.
        let mut ml = MoveList::new();
        gs.generate_legal_moves_into(&mut ml);
        let mut hot_path: Vec<Move> = ml.iter().copied().collect();
        hot_path.sort_by_key(|m| format!("{:?}", m));

        assert_eq!(
            ergonomic.len(),
            hot_path.len(),
            "hot-path produced {} moves but ergonomic produced {}",
            hot_path.len(),
            ergonomic.len(),
        );
        assert_eq!(
            ergonomic, hot_path,
            "hot-path move set differs from ergonomic move set"
        );
    }

    // -----------------------------------------------------------------------
    // test_capture_promoted_piece_reverts — Gap #5
    // -----------------------------------------------------------------------

    /// Capturing a promoted piece should add the BASE (unpromoted) type to hand.
    #[test]
    fn test_capture_promoted_piece_reverts_to_base() {
        // Place a promoted White bishop (+B = Horse) and capture it with Black.
        let mut pos = Position::empty();
        pos.set_piece(
            Square::from_row_col(8, 4).unwrap(),
            Piece::new(PieceType::King, Color::Black, false),
        );
        pos.set_piece(
            Square::from_row_col(0, 4).unwrap(),
            Piece::new(PieceType::King, Color::White, false),
        );
        // White's promoted bishop (Horse) at (4,4)
        pos.set_piece(
            Square::from_row_col(4, 4).unwrap(),
            Piece::new(PieceType::Bishop, Color::White, true),
        );
        // Black rook at (4,0) — can capture the Horse at (4,4)
        pos.set_piece(
            Square::from_row_col(4, 0).unwrap(),
            Piece::new(PieceType::Rook, Color::Black, false),
        );
        pos.current_player = Color::Black;
        pos.hash = pos.compute_hash();

        let mut gs = GameState::from_position(pos, 500);

        // Verify no bishop in hand initially
        assert_eq!(
            gs.position.hand_count(Color::Black, HandPieceType::Bishop),
            0
        );

        // Black rook captures promoted bishop
        let capture = Move::Board {
            from: Square::from_row_col(4, 0).unwrap(),
            to: Square::from_row_col(4, 4).unwrap(),
            promote: false,
        };
        let _undo = gs.make_move(capture);

        // Black should have a BISHOP (not promoted) in hand
        assert_eq!(
            gs.position.hand_count(Color::Black, HandPieceType::Bishop),
            1,
            "Capturing a promoted bishop should add base Bishop to hand"
        );
    }

    // -----------------------------------------------------------------------
    // test_stalemate_is_loss — Gap #6
    // -----------------------------------------------------------------------

    /// In Shogi, stalemate (no legal moves, not in check) = loss for the
    /// player without moves. The code treats this as Checkmate{winner: opponent}.
    ///
    /// Position: Black king at (0,0), cornered.
    /// Adjacent squares (0,1), (1,0), (1,1) must all be attacked by White
    /// pieces WITHOUT those pieces also attacking (0,0).
    ///
    /// Strategy: use White knights — they jump and don't create line attacks.
    ///   - White knight at (2,0) attacks (0,1) [row-2, col+1 for White knight?]
    ///     Wait: White knight jumps DOWN 2 rows. From (2,0): (4,-1)=OOB, (4,1).
    ///     That doesn't attack (0,1).
    ///
    /// Better strategy: White gold at (1,2).
    ///   For White gold: forward=DOWN, backward=UP, left=LEFT, right=RIGHT,
    ///   fwd_left=DOWN_RIGHT, fwd_right=DOWN_LEFT.
    ///   So White gold at (1,2) attacks:
    ///     DOWN=(2,2), DOWN_RIGHT=(2,1), DOWN_LEFT=(2,3),
    ///     LEFT=(1,1), RIGHT=(1,3), UP=(0,2).
    ///   Attacks (1,1) ✓ but NOT (0,1) or (1,0) or (0,0). Good partial coverage.
    ///
    /// White gold at (1,2) covers (1,1).
    /// White silver at (2,1) for White: forward=DOWN, fwd_left=DOWN_RIGHT,
    ///   fwd_right=DOWN_LEFT, bwd_left=UP_RIGHT, bwd_right=UP_LEFT.
    ///   From (2,1): DOWN=(3,1), DOWN_RIGHT=(3,0), DOWN_LEFT=(3,2),
    ///   UP_RIGHT=(1,2), UP_LEFT=(1,0).
    ///   Attacks (1,0) ✓ but NOT (0,0). Good.
    ///
    /// (0,1) still needs coverage. White gold at (1,2) attacks (0,2) and (1,1)
    /// but not (0,1). Use another piece.
    /// White knight at (2,2): White knight jumps DOWN 2 → targets (4,1) and (4,3).
    ///   Doesn't help. White knights go DOWN, not UP.
    ///
    /// White bishop at (1,2) — slides diagonally, attacks (0,1) ✓ and also (0,3).
    /// Does it attack (0,0)? Diagonal from (1,2): UP_LEFT=(0,1), yes but
    /// actually UP_LEFT from (1,2) is (0,1), not (0,0). UP_LEFT goes row-1,col-1.
    /// (0,0) would be 2 steps UP_LEFT — but that's blocked by (0,1) which is...
    /// empty. So actually bishop slides from (1,2) in UP_LEFT direction:
    /// (0,1) — and stops if something is there. (0,1) is empty, so it attacks (0,1). ✓
    /// Next step would be (-1,0) = out of bounds. So bishop does NOT attack (0,0). ✓
    ///
    /// But bishop at (1,2) is a piece — and it's the same square as gold.
    /// We can't have both. Let's use bishop instead of gold.
    ///
    /// Final position:
    ///   Black king at (0,0)
    ///   White king at (4,4) (far away, no interference)
    ///   White bishop at (1,2): attacks (0,1) via UP_LEFT ✓, does NOT attack (0,0) ✓
    ///   White silver at (2,1): attacks (1,0) via bwd_right(UP_LEFT from (2,1)=(1,0)) ✓,
    ///     does NOT attack (0,0) ✓
    ///   White gold at (1,2)... wait, bishop is already there.
    ///
    ///   Need (1,1) covered too. White bishop at (1,2) attacks (0,1), (2,1), (2,3), (0,3).
    ///   Does NOT attack (1,1). Need another piece.
    ///   White silver at (2,1) attacks: (1,0) via UP_LEFT ✓. Also (1,2) via UP_RIGHT.
    ///   Does NOT attack (1,1).
    ///
    /// OK, let me just use a simpler approach: fill the 3 adjacent squares
    /// with White pieces that are each defended by another White piece, so the
    /// Black king can't capture them.
    ///
    /// Place White pawns at (0,1), (1,0), (1,1). White pawns attack DOWN
    /// (forward for White), so none of them attack (0,0). ✓ Not in check.
    /// Black king wants to capture one of them, but each must be defended:
    ///   - (0,1) defended by White king at (0,2)? No — White king at (0,2) attacks
    ///     (0,1) but also (1,1), (1,2). Does it attack (0,0)? King step from (0,2)
    ///     to (0,1) yes, to (1,1) yes, but (0,0) is 2 cols away — NO. ✓
    ///   - But then (0,1) is defended by White king. And (1,1) is also defended. ✓
    ///   - (1,0) — not defended yet. White knight at (3,1): jumps to (5,0) and (5,2)
    ///     for White. Wrong direction. Use White gold at (2,1):
    ///     White gold at (2,1): backward=UP=(1,1), RIGHT=(2,2), LEFT=(2,0),
    ///     forward=DOWN=(3,1), fwd_left=DOWN_RIGHT=(3,0), fwd_right=DOWN_LEFT=(3,2).
    ///     Attacks (1,1) ✓ but NOT (1,0). Hmm.
    ///
    /// Actually, simplest approach: use White rooks to defend the pawns, with
    /// the pawns themselves blocking the rook's ray to (0,0).
    ///   - White pawn at (1,0), White rook at (3,0). Rook slides UP: (2,0), (1,0)=blocked.
    ///     Rook attacks (2,0) and (1,0). (1,0) is the pawn — rook defends it. ✓
    ///     Rook does NOT reach (0,0) because pawn blocks. ✓
    ///   - White pawn at (0,1), White rook at (0,3). Rook slides LEFT: (0,2), (0,1)=blocked.
    ///     Rook defends (0,1). ✓ Does NOT reach (0,0). ✓
    ///   - (1,1): defended by White king at (0,2) ✓
    ///   - But king at (0,2)... do we still need it? Let me check.
    ///     Without king at (0,2), who defends (1,1)?
    ///     Rook at (3,0) attacks (1,0) but not (1,1).
    ///     Rook at (0,3) attacks (0,1) but not (1,1).
    ///     Need (1,1) defended. White pawn at (1,1) — is it defended?
    ///     Place White rook at (1,3). Rook slides LEFT: (1,2), (1,1)=blocked.
    ///     Defends (1,1). ✓ Does NOT attack (0,0) (different row). ✓
    ///
    /// Final clean position:
    ///   Black king (0,0)
    ///   White king (8,8) — far corner
    ///   White pawn (0,1) — blocks king, defended by rook at (0,3)
    ///   White pawn (1,0) — blocks king, defended by rook at (3,0)
    ///   White pawn (1,1) — blocks king, defended by rook at (1,3)
    ///   White rook (0,3) — defends (0,1) via row 0 slide
    ///   White rook (3,0) — defends (1,0) via col 0 slide
    ///   White rook (1,3) — wait, we already used 2 rooks and each player only
    ///   has 1. But for testing we can place whatever we want.
    ///
    /// Alternatively, use 1 rook + defensive positioning:
    ///   White pawn (0,1), (1,0), (1,1)
    ///   White king at (2,1) — king attacks all 8 adjacent:
    ///     (1,0) ✓, (1,1) ✓, (1,2), (2,0), (2,2), (3,0), (3,1), (3,2).
    ///     Does NOT attack (0,0) — too far. ✓
    ///     Defends (1,0) ✓ and (1,1) ✓.
    ///   (0,1) still needs defense. White rook at (0,5):
    ///     Slides LEFT: (0,4), (0,3), (0,2), (0,1)=blocked by pawn.
    ///     Defends (0,1) ✓. Does NOT reach (0,0) because pawn blocks. ✓
    #[test]
    fn test_stalemate_is_loss() {
        let mut pos = Position::empty();
        // Black king cornered
        pos.set_piece(
            Square::from_row_col(0, 0).unwrap(),
            Piece::new(PieceType::King, Color::Black, false),
        );
        // White king at (2,1) — defends (1,0) and (1,1), not (0,0)
        pos.set_piece(
            Square::from_row_col(2, 1).unwrap(),
            Piece::new(PieceType::King, Color::White, false),
        );
        // White pawns blocking all 3 adjacent squares
        // Pawns attack DOWN (forward for White), NOT toward (0,0)
        pos.set_piece(
            Square::from_row_col(0, 1).unwrap(),
            Piece::new(PieceType::Pawn, Color::White, false),
        );
        pos.set_piece(
            Square::from_row_col(1, 0).unwrap(),
            Piece::new(PieceType::Pawn, Color::White, false),
        );
        pos.set_piece(
            Square::from_row_col(1, 1).unwrap(),
            Piece::new(PieceType::Pawn, Color::White, false),
        );
        // White rook at (0,5) defends pawn at (0,1) via row 0 slide
        // (ray blocked by pawn at (0,1), so doesn't reach (0,0))
        pos.set_piece(
            Square::from_row_col(0, 5).unwrap(),
            Piece::new(PieceType::Rook, Color::White, false),
        );
        pos.current_player = Color::Black;
        pos.hash = pos.compute_hash();

        let mut gs = GameState::from_position(pos, 500);

        // Verify Black is NOT in check
        assert!(!gs.is_in_check(), "Black king should NOT be in check");

        // Verify Black has no legal moves
        let moves = gs.legal_moves();
        assert!(
            moves.is_empty(),
            "Black should have no legal moves (stalemate), got {} moves: {:?}",
            moves.len(),
            moves
        );

        // check_termination should declare White the winner
        gs.check_termination();
        assert_eq!(
            gs.result,
            GameResult::Checkmate {
                winner: Color::White
            },
            "Stalemate should result in loss for the player without moves"
        );
    }

    // -----------------------------------------------------------------------
    // test_multi_ply_consistency — Gap #11
    // -----------------------------------------------------------------------

    /// Play 20+ moves and verify hash and attack map remain consistent
    /// with from-scratch recomputation after every move.
    #[test]
    fn test_multi_ply_hash_and_attack_consistency() {
        let mut gs = GameState::new();

        for ply in 0..30 {
            let moves = gs.legal_moves();
            if moves.is_empty() {
                break;
            }

            // Pick a deterministic "random" move using ply as seed
            let mv = moves[ply % moves.len()];
            gs.make_move(mv);

            // Verify hash
            let recomputed_hash = gs.position.compute_hash();
            assert_eq!(
                gs.position.hash,
                recomputed_hash,
                "Hash mismatch at ply {} after {:?}",
                ply + 1,
                mv
            );

            // Verify attack map
            let recomputed_map = compute_attack_map(&gs.position);
            assert_eq!(
                gs.attack_map,
                recomputed_map,
                "Attack map mismatch at ply {} after {:?}",
                ply + 1,
                mv
            );
        }
    }

    // -----------------------------------------------------------------------
    // test_write_legal_mask_into — Gap #16
    // -----------------------------------------------------------------------

    /// Verify write_legal_mask_into produces a mask with exactly 30 true bits
    /// at startpos (matching legal_moves().len()).
    #[test]
    fn test_write_legal_mask_into_startpos() {
        let mut gs = GameState::new();

        // Use a trivial identity encoder for testing
        let encode_fn = |mv: Move| -> usize {
            // Encode each move to a unique index based on its debug repr hash.
            // This is just for testing — we only need injectivity within the 30 moves.
            match mv {
                Move::Board { from, to, promote } => {
                    from.index() * 162 + to.index() * 2 + if promote { 1 } else { 0 }
                }
                Move::Drop { to, piece_type } => 81 * 162 + to.index() * 7 + piece_type.index(),
            }
        };

        let mask_size = 81 * 162 + 81 * 7; // large enough for our encoding
        let mut mask = vec![false; mask_size];
        gs.write_legal_mask_into(&mut mask, &encode_fn);

        let true_count = mask.iter().filter(|&&x| x).count();
        assert_eq!(
            true_count, 30,
            "Startpos legal mask should have exactly 30 true bits, got {}",
            true_count
        );

        // Verify consistency with legal_moves
        let legal = gs.legal_moves();
        for mv in &legal {
            let idx = encode_fn(*mv);
            assert!(
                mask[idx],
                "Legal move {:?} not set in mask at index {}",
                mv, idx
            );
        }
    }

    // -----------------------------------------------------------------------
    // Perft tests — move generation ground truth
    // -----------------------------------------------------------------------

    /// Recursive perft: count leaf nodes at `depth` from the current position.
    fn perft(gs: &mut GameState, depth: u32) -> u64 {
        if depth == 0 {
            return 1;
        }
        let moves = gs.legal_moves();
        if depth == 1 {
            return moves.len() as u64;
        }
        let mut nodes = 0u64;
        for mv in moves {
            let undo = gs.make_move(mv);
            nodes += perft(gs, depth - 1);
            gs.unmake_move(mv, undo);
        }
        nodes
    }

    #[test]
    fn test_perft_depth_1_startpos() {
        let mut gs = GameState::new();
        assert_eq!(perft(&mut gs, 1), 30, "perft(1) from startpos must be 30");
    }

    #[test]
    fn test_perft_depth_2_startpos() {
        let mut gs = GameState::new();
        assert_eq!(perft(&mut gs, 2), 900, "perft(2) from startpos must be 900");
    }

    #[test]
    fn test_perft_depth_3_startpos() {
        let mut gs = GameState::new();
        assert_eq!(
            perft(&mut gs, 3),
            25470,
            "perft(3) from startpos must be 25470"
        );
    }

    // -----------------------------------------------------------------------
    // Nifu edge case: promoted pawn does NOT block pawn drop
    // -----------------------------------------------------------------------

    #[test]
    fn test_nifu_promoted_pawn_does_not_block_drop() {
        // A promoted pawn (Tokin) on col 4 should NOT prevent dropping
        // an unpromoted pawn on col 4. Only unpromoted pawns trigger nifu.
        let mut pos = Position::empty();
        pos.set_piece(
            Square::from_row_col(8, 4).unwrap(),
            Piece::new(PieceType::King, Color::Black, false),
        );
        pos.set_piece(
            Square::from_row_col(0, 4).unwrap(),
            Piece::new(PieceType::King, Color::White, false),
        );
        // Promoted pawn (Tokin) on col 4 — should NOT trigger nifu
        pos.set_piece(
            Square::from_row_col(5, 4).unwrap(),
            Piece::new(PieceType::Pawn, Color::Black, true), // promoted!
        );
        pos.set_hand_count(Color::Black, HandPieceType::Pawn, 1);
        pos.current_player = Color::Black;
        pos.hash = pos.compute_hash();

        let mut gs = GameState::from_position(pos, 500);

        // Pawn drops on col 4 should be ALLOWED (Tokin doesn't count as unpromoted pawn)
        let moves = gs.legal_moves();
        let col4_pawn_drops: Vec<_> = moves
            .iter()
            .filter(|m| matches!(m, Move::Drop { to, piece_type: HandPieceType::Pawn } if to.col() == 4))
            .collect();

        assert!(
            !col4_pawn_drops.is_empty(),
            "Promoted pawn (Tokin) on col 4 should NOT block pawn drops on col 4"
        );
    }

    #[test]
    fn test_nifu_white_pawn_drop_blocked() {
        // White has an unpromoted pawn on col 3 and a pawn in hand.
        // Dropping on col 3 should be blocked; other columns allowed.
        let mut pos = Position::empty();
        pos.set_piece(
            Square::from_row_col(8, 4).unwrap(),
            Piece::new(PieceType::King, Color::Black, false),
        );
        pos.set_piece(
            Square::from_row_col(0, 4).unwrap(),
            Piece::new(PieceType::King, Color::White, false),
        );
        pos.set_piece(
            Square::from_row_col(3, 3).unwrap(),
            Piece::new(PieceType::Pawn, Color::White, false),
        );
        pos.set_hand_count(Color::White, HandPieceType::Pawn, 1);
        pos.current_player = Color::White;
        pos.hash = pos.compute_hash();

        let mut gs = GameState::from_position(pos, 500);
        let moves = gs.legal_moves();

        let col3_drops: Vec<_> = moves
            .iter()
            .filter(|m| matches!(m, Move::Drop { to, piece_type: HandPieceType::Pawn } if to.col() == 3))
            .collect();

        assert!(
            col3_drops.is_empty(),
            "White nifu: pawn drops on col 3 should be blocked, found {:?}",
            col3_drops
        );
    }

    // -----------------------------------------------------------------------
    // Deep make/unmake roundtrip with captures and drops
    // -----------------------------------------------------------------------

    #[test]
    fn test_deep_make_unmake_roundtrip_with_captures() {
        // Set up a position where captures and drops are possible.
        let mut pos = Position::empty();
        // Kings
        pos.set_piece(
            Square::from_row_col(8, 4).unwrap(),
            Piece::new(PieceType::King, Color::Black, false),
        );
        pos.set_piece(
            Square::from_row_col(0, 4).unwrap(),
            Piece::new(PieceType::King, Color::White, false),
        );
        // Black rook at (4,0) and White pawn at (4,4) — capturable
        pos.set_piece(
            Square::from_row_col(4, 0).unwrap(),
            Piece::new(PieceType::Rook, Color::Black, false),
        );
        pos.set_piece(
            Square::from_row_col(4, 4).unwrap(),
            Piece::new(PieceType::Pawn, Color::White, false),
        );
        // Black pawn to move forward
        pos.set_piece(
            Square::from_row_col(6, 0).unwrap(),
            Piece::new(PieceType::Pawn, Color::Black, false),
        );
        // White rook
        pos.set_piece(
            Square::from_row_col(2, 8).unwrap(),
            Piece::new(PieceType::Rook, Color::White, false),
        );
        pos.current_player = Color::Black;
        pos.hash = pos.compute_hash();

        let mut gs = GameState::from_position(pos, 500);
        let original_hash = gs.position.hash;
        let original_board = gs.position.board;
        let original_hands = gs.position.hands;

        // Play several moves, collecting undo info
        let mut history: Vec<(Move, UndoInfo)> = Vec::new();

        // Move 1: Black pawn (6,0) -> (5,0)
        let mv1 = Move::Board {
            from: Square::from_row_col(6, 0).unwrap(),
            to: Square::from_row_col(5, 0).unwrap(),
            promote: false,
        };
        history.push((mv1, gs.make_move(mv1)));

        // Move 2: White rook (2,8) -> (2,0)
        let mv2 = Move::Board {
            from: Square::from_row_col(2, 8).unwrap(),
            to: Square::from_row_col(2, 0).unwrap(),
            promote: false,
        };
        history.push((mv2, gs.make_move(mv2)));

        // Move 3: Black rook captures White pawn at (4,4)
        let mv3 = Move::Board {
            from: Square::from_row_col(4, 0).unwrap(),
            to: Square::from_row_col(4, 4).unwrap(),
            promote: false,
        };
        history.push((mv3, gs.make_move(mv3)));

        // Move 4: White king moves (0,4) -> (0,3)
        let mv4 = Move::Board {
            from: Square::from_row_col(0, 4).unwrap(),
            to: Square::from_row_col(0, 3).unwrap(),
            promote: false,
        };
        history.push((mv4, gs.make_move(mv4)));

        // Move 5: Black drops the captured pawn
        let mv5 = Move::Drop {
            to: Square::from_row_col(3, 3).unwrap(),
            piece_type: HandPieceType::Pawn,
        };
        history.push((mv5, gs.make_move(mv5)));

        // Now unmake all moves in reverse order
        while let Some((mv, undo)) = history.pop() {
            gs.unmake_move(mv, undo);
        }

        assert_eq!(
            gs.position.hash, original_hash,
            "Hash not restored after deep make/unmake with captures and drops"
        );
        assert_eq!(
            gs.position.board, original_board,
            "Board not restored after deep make/unmake with captures and drops"
        );
        assert_eq!(
            gs.position.hands, original_hands,
            "Hands not restored after deep make/unmake with captures and drops"
        );
        assert_eq!(gs.ply, 0, "Ply not restored after deep make/unmake");
    }

    // -----------------------------------------------------------------------
    // Hot-path equivalence with drops and nifu
    // -----------------------------------------------------------------------

    // -----------------------------------------------------------------------
    // King-safety filter: legal_moves() must exclude self-check
    // -----------------------------------------------------------------------

    /// Fabricate a position where Black's king is attacked along a line, and
    /// a Black piece blocks the attack. Moving that blocker should be illegal
    /// (it exposes the king). Verify legal_moves() excludes such moves.
    #[test]
    fn test_king_safety_filter_pinned_piece() {
        // Black king at (4,4). White rook at (4,8) attacks along row 4.
        // Black pawn at (4,6) blocks the rook's ray — it is pinned.
        // Moving the pawn forward (3,6) would expose the king. The pawn
        // should NOT appear in legal_moves() as a board move.
        let mut pos = Position::empty();
        pos.set_piece(
            Square::from_row_col(4, 4).unwrap(),
            Piece::new(PieceType::King, Color::Black, false),
        );
        pos.set_piece(
            Square::from_row_col(0, 0).unwrap(),
            Piece::new(PieceType::King, Color::White, false),
        );
        pos.set_piece(
            Square::from_row_col(4, 8).unwrap(),
            Piece::new(PieceType::Rook, Color::White, false),
        );
        // Black pawn at (4,6) — pinned along row 4
        pos.set_piece(
            Square::from_row_col(4, 6).unwrap(),
            Piece::new(PieceType::Pawn, Color::Black, false),
        );
        pos.current_player = Color::Black;
        pos.hash = pos.compute_hash();

        let mut gs = GameState::from_position(pos, 500);
        let moves = gs.legal_moves();

        // The pinned pawn should NOT be able to move forward
        let pawn_moves: Vec<_> = moves
            .iter()
            .filter(|m| {
                if let Move::Board { from, .. } = m {
                    *from == Square::from_row_col(4, 6).unwrap()
                } else {
                    false
                }
            })
            .collect();

        assert!(
            pawn_moves.is_empty(),
            "Pinned pawn at (4,6) should have no legal moves, but found {:?}",
            pawn_moves
        );
    }

    /// When the king is in check, all moves must either block, capture the
    /// attacker, or move the king to safety. No other moves are legal.
    #[test]
    fn test_king_safety_filter_must_escape_check() {
        // Black king at (4,4). White rook at (4,8) gives check along row 4.
        // Black has a bishop at (6,6). The bishop can block at (4,6) or
        // the king can move to a safe square.
        let mut pos = Position::empty();
        pos.set_piece(
            Square::from_row_col(4, 4).unwrap(),
            Piece::new(PieceType::King, Color::Black, false),
        );
        pos.set_piece(
            Square::from_row_col(0, 0).unwrap(),
            Piece::new(PieceType::King, Color::White, false),
        );
        pos.set_piece(
            Square::from_row_col(4, 8).unwrap(),
            Piece::new(PieceType::Rook, Color::White, false),
        );
        pos.set_piece(
            Square::from_row_col(6, 6).unwrap(),
            Piece::new(PieceType::Bishop, Color::Black, false),
        );
        pos.current_player = Color::Black;
        pos.hash = pos.compute_hash();

        let mut gs = GameState::from_position(pos, 500);

        // Verify Black is in check
        assert!(gs.is_in_check(), "Black king should be in check from rook");

        let moves = gs.legal_moves();

        // Every legal move must result in king NOT being in check
        for mv in &moves {
            let undo = gs.make_move(*mv);
            let mover = gs.position.current_player.opponent(); // Black
            let king_sq = gs.position.find_king(mover).expect("king must exist");
            let king_attacked = gs.attack_map[gs.position.current_player as usize][king_sq.index()];
            gs.unmake_move(*mv, undo);
            assert_eq!(
                king_attacked, 0,
                "Legal move {:?} leaves king in check — king-safety filter broken",
                mv
            );
        }

        // Should have at least one move (king can move, bishop can block)
        assert!(!moves.is_empty(), "Should have escape moves from check");
    }

    // -----------------------------------------------------------------------
    // unmake_move: explicit hand count + board state assertions after capture
    // -----------------------------------------------------------------------

    #[test]
    fn test_unmake_capture_explicit_hand_and_board() {
        // Black rook captures White pawn. After unmake, verify:
        // 1. Captured pawn is back on the board
        // 2. Black's hand count for Pawn is back to 0
        // 3. Rook is back at its original square
        let mut pos = Position::empty();
        pos.set_piece(
            Square::from_row_col(8, 4).unwrap(),
            Piece::new(PieceType::King, Color::Black, false),
        );
        pos.set_piece(
            Square::from_row_col(0, 4).unwrap(),
            Piece::new(PieceType::King, Color::White, false),
        );
        let rook_sq = Square::from_row_col(4, 0).unwrap();
        let pawn_sq = Square::from_row_col(4, 4).unwrap();
        pos.set_piece(rook_sq, Piece::new(PieceType::Rook, Color::Black, false));
        pos.set_piece(pawn_sq, Piece::new(PieceType::Pawn, Color::White, false));
        pos.current_player = Color::Black;
        pos.hash = pos.compute_hash();

        let mut gs = GameState::from_position(pos, 500);

        // Snapshot before capture
        let orig_rook = gs.position.piece_at(rook_sq);
        let orig_pawn = gs.position.piece_at(pawn_sq);
        let orig_hand = gs.position.hand_count(Color::Black, HandPieceType::Pawn);
        assert_eq!(orig_hand, 0);

        // Capture
        let capture = Move::Board {
            from: rook_sq,
            to: pawn_sq,
            promote: false,
        };
        let undo = gs.make_move(capture);

        // After capture: pawn gone, rook at pawn_sq, pawn in hand
        assert!(
            gs.position.piece_at(rook_sq).is_none(),
            "rook should have left from-square"
        );
        assert_eq!(
            gs.position.hand_count(Color::Black, HandPieceType::Pawn),
            1,
            "Black should have 1 pawn in hand after capture"
        );

        // Unmake
        gs.unmake_move(capture, undo);

        // After unmake: everything restored
        assert_eq!(
            gs.position.piece_at(rook_sq),
            orig_rook,
            "Rook should be back at original square"
        );
        assert_eq!(
            gs.position.piece_at(pawn_sq),
            orig_pawn,
            "Captured pawn should be restored"
        );
        assert_eq!(
            gs.position.hand_count(Color::Black, HandPieceType::Pawn),
            0,
            "Hand count should be restored to 0 after unmake"
        );
        assert_eq!(
            gs.position.current_player,
            Color::Black,
            "Side to move should be restored"
        );
    }

    /// Unmake a promoting capture: verify piece type reverts and hand is correct.
    #[test]
    fn test_unmake_promoting_capture_explicit() {
        // Black pawn at (1,3) captures White silver at (0,4) with promotion.
        // After unmake: pawn should be unpromoted at (1,3), silver should be at (0,4).
        let mut pos = Position::empty();
        pos.set_piece(
            Square::from_row_col(8, 4).unwrap(),
            Piece::new(PieceType::King, Color::Black, false),
        );
        pos.set_piece(
            Square::from_row_col(0, 0).unwrap(),
            Piece::new(PieceType::King, Color::White, false),
        );
        let pawn_sq = Square::from_row_col(1, 3).unwrap();
        let silver_sq = Square::from_row_col(0, 4).unwrap();
        pos.set_piece(pawn_sq, Piece::new(PieceType::Pawn, Color::Black, false));
        pos.set_piece(
            silver_sq,
            Piece::new(PieceType::Silver, Color::White, false),
        );
        pos.current_player = Color::Black;
        pos.hash = pos.compute_hash();

        let mut gs = GameState::from_position(pos, 500);
        let orig_hash = gs.position.hash;

        let capture = Move::Board {
            from: pawn_sq,
            to: silver_sq,
            promote: true,
        };
        let undo = gs.make_move(capture);

        // After: promoted pawn (Tokin) at silver_sq, silver in hand
        let placed = gs.position.piece_at(silver_sq).unwrap();
        assert!(placed.is_promoted(), "Pawn should be promoted after move");
        assert_eq!(placed.piece_type(), PieceType::Pawn);
        assert_eq!(
            gs.position.hand_count(Color::Black, HandPieceType::Silver),
            1
        );

        // Unmake
        gs.unmake_move(capture, undo);

        // After unmake: unpromoted pawn at pawn_sq, silver at silver_sq, hand empty
        let restored_pawn = gs.position.piece_at(pawn_sq).unwrap();
        assert!(
            !restored_pawn.is_promoted(),
            "Pawn should be unpromoted after unmake"
        );
        assert_eq!(restored_pawn.piece_type(), PieceType::Pawn);

        let restored_silver = gs.position.piece_at(silver_sq).unwrap();
        assert_eq!(restored_silver.piece_type(), PieceType::Silver);
        assert_eq!(restored_silver.color(), Color::White);

        assert_eq!(
            gs.position.hand_count(Color::Black, HandPieceType::Silver),
            0
        );
        assert_eq!(gs.position.hash, orig_hash, "Hash should be restored");
    }

    #[test]
    fn test_hot_path_matches_ergonomic_with_drops() {
        // Position with pieces in hand so drops are generated
        let mut pos = Position::empty();
        pos.set_piece(
            Square::from_row_col(8, 4).unwrap(),
            Piece::new(PieceType::King, Color::Black, false),
        );
        pos.set_piece(
            Square::from_row_col(0, 4).unwrap(),
            Piece::new(PieceType::King, Color::White, false),
        );
        // Unpromoted pawn on col 4 to trigger nifu filtering
        pos.set_piece(
            Square::from_row_col(6, 4).unwrap(),
            Piece::new(PieceType::Pawn, Color::Black, false),
        );
        pos.set_hand_count(Color::Black, HandPieceType::Pawn, 2);
        pos.set_hand_count(Color::Black, HandPieceType::Gold, 1);
        pos.current_player = Color::Black;
        pos.hash = pos.compute_hash();

        let mut gs = GameState::from_position(pos, 500);

        let mut ergonomic = gs.legal_moves();
        ergonomic.sort_by_key(|m| format!("{:?}", m));

        let mut ml = MoveList::new();
        gs.generate_legal_moves_into(&mut ml);
        let mut hot_path: Vec<Move> = ml.iter().copied().collect();
        hot_path.sort_by_key(|m| format!("{:?}", m));

        assert_eq!(
            ergonomic.len(),
            hot_path.len(),
            "hot-path produced {} moves but ergonomic produced {} (with drops + nifu)",
            hot_path.len(),
            ergonomic.len(),
        );
        assert_eq!(
            ergonomic, hot_path,
            "hot-path move set differs from ergonomic move set (with drops + nifu)"
        );
    }

    // -----------------------------------------------------------------------
    // Drop + unmake roundtrip: hash, board, hands, pawn_columns
    // -----------------------------------------------------------------------

    #[test]
    fn test_make_unmake_drop_roundtrip_hash_and_hands() {
        // Position with a pawn in hand, drop it, then unmake.
        let mut pos = Position::empty();
        pos.set_piece(
            Square::from_row_col(8, 4).unwrap(),
            Piece::new(PieceType::King, Color::Black, false),
        );
        pos.set_piece(
            Square::from_row_col(0, 4).unwrap(),
            Piece::new(PieceType::King, Color::White, false),
        );
        pos.set_hand_count(Color::Black, HandPieceType::Gold, 2);
        pos.current_player = Color::Black;
        pos.hash = pos.compute_hash();

        let mut gs = GameState::from_position(pos, 500);
        let original_hash = gs.position.hash;
        let original_board = gs.position.board;
        let original_hands = gs.position.hands;
        let original_pawn_cols = gs.pawn_columns;

        // Drop a gold on an empty square
        let drop_mv = Move::Drop {
            to: Square::from_row_col(4, 4).unwrap(),
            piece_type: HandPieceType::Gold,
        };
        let undo = gs.make_move(drop_mv);

        // Verify the drop took effect
        assert_eq!(
            gs.position.hand_count(Color::Black, HandPieceType::Gold),
            1,
            "Hand count should decrease after drop"
        );
        assert!(
            gs.position
                .piece_at(Square::from_row_col(4, 4).unwrap())
                .is_some(),
            "Dropped piece should be on the board"
        );

        // Unmake
        gs.unmake_move(drop_mv, undo);

        assert_eq!(
            gs.position.hash, original_hash,
            "Hash not restored after drop+unmake"
        );
        assert_eq!(
            gs.position.board, original_board,
            "Board not restored after drop+unmake"
        );
        assert_eq!(
            gs.position.hands, original_hands,
            "Hands not restored after drop+unmake"
        );
        assert_eq!(
            gs.pawn_columns, original_pawn_cols,
            "pawn_columns not restored after drop+unmake"
        );
    }

    // -----------------------------------------------------------------------
    // Pawn drop + unmake: pawn_columns consistency
    // -----------------------------------------------------------------------

    #[test]
    fn test_pawn_columns_after_pawn_drop_unmake() {
        let mut pos = Position::empty();
        pos.set_piece(
            Square::from_row_col(8, 4).unwrap(),
            Piece::new(PieceType::King, Color::Black, false),
        );
        pos.set_piece(
            Square::from_row_col(0, 4).unwrap(),
            Piece::new(PieceType::King, Color::White, false),
        );
        pos.set_hand_count(Color::Black, HandPieceType::Pawn, 1);
        pos.current_player = Color::Black;
        pos.hash = pos.compute_hash();

        let mut gs = GameState::from_position(pos, 500);

        // Column 2 should have no pawn before drop
        assert!(!gs.pawn_columns[Color::Black as usize][2]);

        let drop_mv = Move::Drop {
            to: Square::from_row_col(5, 2).unwrap(),
            piece_type: HandPieceType::Pawn,
        };
        let undo = gs.make_move(drop_mv);

        // After drop, column 2 should have a pawn
        // Note: pawn_columns is recomputed from perspective of the new position
        // but the dropped pawn's column was set in make_move.
        // After make_move, current_player flipped, so check the original color's columns.
        assert!(
            gs.pawn_columns[Color::Black as usize][2],
            "pawn_columns should mark col 2 after pawn drop"
        );

        gs.unmake_move(drop_mv, undo);

        // After unmake, column 2 should be clear again
        assert!(
            !gs.pawn_columns[Color::Black as usize][2],
            "pawn_columns should clear col 2 after pawn drop unmake"
        );
    }

    // -----------------------------------------------------------------------
    // check_termination idempotence
    // -----------------------------------------------------------------------

    #[test]
    fn test_check_termination_idempotent() {
        // A position that IS terminal (max_ply = 0)
        let mut gs = GameState::with_max_ply(0);
        gs.check_termination();
        let first_result = gs.result;
        assert_eq!(first_result, GameResult::MaxMoves);

        // Calling again should return the same result
        gs.check_termination();
        assert_eq!(
            gs.result, first_result,
            "check_termination should be idempotent"
        );
    }

    #[test]
    fn test_check_termination_idempotent_checkmate() {
        // Reuse the checkmate position from earlier
        let mut pos = Position::empty();
        pos.set_piece(
            Square::from_row_col(0, 0).unwrap(),
            Piece::new(PieceType::King, Color::Black, false),
        );
        pos.set_piece(
            Square::from_row_col(8, 8).unwrap(),
            Piece::new(PieceType::King, Color::White, false),
        );
        pos.set_piece(
            Square::from_row_col(0, 8).unwrap(),
            Piece::new(PieceType::Rook, Color::White, false),
        );
        pos.set_piece(
            Square::from_row_col(1, 1).unwrap(),
            Piece::new(PieceType::Gold, Color::White, false),
        );
        pos.set_piece(
            Square::from_row_col(8, 1).unwrap(),
            Piece::new(PieceType::Rook, Color::White, false),
        );
        pos.current_player = Color::Black;
        pos.hash = pos.compute_hash();

        let mut gs = GameState::from_position(pos, 500);
        gs.check_termination();
        let first = gs.result;
        assert!(first.is_terminal());

        gs.check_termination();
        assert_eq!(
            gs.result, first,
            "check_termination should be idempotent for checkmate"
        );
    }

    // -----------------------------------------------------------------------
    // compute_pawn_columns: direct verification
    // -----------------------------------------------------------------------

    #[test]
    fn test_compute_pawn_columns_correctness() {
        let mut pos = Position::empty();
        // Black unpromoted pawn on col 3
        pos.set_piece(
            Square::from_row_col(6, 3).unwrap(),
            Piece::new(PieceType::Pawn, Color::Black, false),
        );
        // Black PROMOTED pawn on col 5 — should NOT count
        pos.set_piece(
            Square::from_row_col(4, 5).unwrap(),
            Piece::new(PieceType::Pawn, Color::Black, true),
        );
        // White unpromoted pawn on col 7
        pos.set_piece(
            Square::from_row_col(2, 7).unwrap(),
            Piece::new(PieceType::Pawn, Color::White, false),
        );

        let cols = compute_pawn_columns(&pos);
        assert!(
            cols[Color::Black as usize][3],
            "Black should have pawn on col 3"
        );
        assert!(
            !cols[Color::Black as usize][5],
            "Promoted pawn should NOT count for nifu"
        );
        assert!(
            cols[Color::White as usize][7],
            "White should have pawn on col 7"
        );
        assert!(!cols[Color::White as usize][0], "No pawn on col 0");
    }

    #[test]
    fn test_from_sfen_invalid_returns_error() {
        let result = GameState::from_sfen("not a valid sfen string", 500);
        assert!(result.is_err(), "Invalid SFEN should return Err, got Ok");
    }

    #[test]
    fn test_from_sfen_empty_returns_error() {
        let result = GameState::from_sfen("", 500);
        assert!(result.is_err(), "Empty SFEN should return Err, got Ok");
    }

    #[test]
    #[ignore] // ~2s on release, ~30s on debug — run with: cargo test --release -- --ignored
    fn test_perft_depth_4_startpos() {
        let mut gs = GameState::new();
        assert_eq!(
            perft(&mut gs, 4),
            719_731,
            "perft(4) from startpos must be 719,731"
        );
    }

    // ===================================================================
    // Gap #1: unmake_move isolation tests for drops (including check)
    // ===================================================================

    /// Drop a piece that delivers check, then unmake: verify all 4 invariants.
    #[test]
    fn test_unmake_drop_with_check() {
        // Black king at (8,4), White king at (0,4).
        // Give Black a rook in hand. Drop it at (1,4) to check the White king.
        let mut pos = Position::empty();
        pos.set_piece(
            Square::from_row_col(8, 4).unwrap(),
            Piece::new(PieceType::King, Color::Black, false),
        );
        pos.set_piece(
            Square::from_row_col(0, 4).unwrap(),
            Piece::new(PieceType::King, Color::White, false),
        );
        pos.set_hand_count(Color::Black, HandPieceType::Rook, 1);
        pos.current_player = Color::Black;
        pos.hash = pos.compute_hash();

        let mut gs = GameState::from_position(pos.clone(), 500);
        let original_hash = gs.position.hash;
        let original_board = gs.position.board;
        let original_hands = gs.position.hands;
        let original_attack_map = gs.attack_map;

        let drop_move = Move::Drop {
            to: Square::from_row_col(1, 4).unwrap(),
            piece_type: HandPieceType::Rook,
        };

        let undo = gs.make_move(drop_move);

        // After move: White should be in check (rook on (1,4) attacks (0,4))
        assert!(
            gs.is_in_check(),
            "White king should be in check from dropped rook"
        );
        // Rook should be off hand
        assert_eq!(gs.position.hand_count(Color::Black, HandPieceType::Rook), 0);

        gs.unmake_move(drop_move, undo);

        assert_eq!(
            gs.position.hash, original_hash,
            "hash not restored after unmake drop-with-check"
        );
        assert_eq!(
            gs.position.board, original_board,
            "board not restored after unmake drop-with-check"
        );
        assert_eq!(
            gs.position.hands, original_hands,
            "hands not restored after unmake drop-with-check"
        );
        assert_eq!(
            gs.attack_map, original_attack_map,
            "attack map not restored after unmake drop-with-check"
        );
    }

    /// Drop a gold that delivers check, then unmake. Tests a non-sliding drop.
    #[test]
    fn test_unmake_gold_drop_with_check() {
        // White king at (0,4). Black drops gold at (1,4) — gold attacks diagonally
        // forward and orthogonally, including (0,4).
        let mut pos = Position::empty();
        pos.set_piece(
            Square::from_row_col(8, 4).unwrap(),
            Piece::new(PieceType::King, Color::Black, false),
        );
        pos.set_piece(
            Square::from_row_col(0, 4).unwrap(),
            Piece::new(PieceType::King, Color::White, false),
        );
        pos.set_hand_count(Color::Black, HandPieceType::Gold, 2);
        pos.current_player = Color::Black;
        pos.hash = pos.compute_hash();

        let mut gs = GameState::from_position(pos, 500);
        let original_hash = gs.position.hash;
        let original_board = gs.position.board;
        let original_hands = gs.position.hands;

        let drop_move = Move::Drop {
            to: Square::from_row_col(1, 4).unwrap(),
            piece_type: HandPieceType::Gold,
        };

        let undo = gs.make_move(drop_move);
        assert!(
            gs.is_in_check(),
            "White king should be in check from dropped gold"
        );

        gs.unmake_move(drop_move, undo);

        assert_eq!(gs.position.hash, original_hash, "hash not restored");
        assert_eq!(gs.position.board, original_board, "board not restored");
        assert_eq!(gs.position.hands, original_hands, "hands not restored");
        assert_eq!(
            gs.position.hand_count(Color::Black, HandPieceType::Gold),
            2,
            "gold hand count should be restored to 2"
        );
    }

    /// Unmake a pawn drop (non-check). Verify pawn_columns are correctly restored.
    #[test]
    fn test_unmake_pawn_drop_restores_pawn_columns() {
        let mut pos = Position::empty();
        pos.set_piece(
            Square::from_row_col(8, 4).unwrap(),
            Piece::new(PieceType::King, Color::Black, false),
        );
        pos.set_piece(
            Square::from_row_col(0, 4).unwrap(),
            Piece::new(PieceType::King, Color::White, false),
        );
        pos.set_hand_count(Color::Black, HandPieceType::Pawn, 1);
        pos.current_player = Color::Black;
        pos.hash = pos.compute_hash();

        let mut gs = GameState::from_position(pos, 500);
        let original_pawn_cols = gs.pawn_columns;

        // No pawn on column 0 yet
        assert!(!gs.pawn_columns[Color::Black as usize][0]);

        let drop_move = Move::Drop {
            to: Square::from_row_col(5, 0).unwrap(),
            piece_type: HandPieceType::Pawn,
        };
        let undo = gs.make_move(drop_move);

        // After drop, column 0 should have a black pawn
        // (pawn_columns is updated in make_move)

        gs.unmake_move(drop_move, undo);

        assert_eq!(
            gs.pawn_columns, original_pawn_cols,
            "pawn_columns not restored after unmake pawn drop"
        );
    }

    // ===================================================================
    // Gap #1b: Stalemate for White (symmetric with existing Black stalemate test)
    // ===================================================================

    /// White is stalemated (no legal moves, not in check). White loses.
    #[test]
    fn test_stalemate_white_loses() {
        // Mirror of test_stalemate_is_loss: White king cornered at (8,8).
        let mut pos = Position::empty();
        // White king cornered at (8,8)
        pos.set_piece(
            Square::from_row_col(8, 8).unwrap(),
            Piece::new(PieceType::King, Color::White, false),
        );
        // Black king at (6,7) — defends (7,7) and (7,8), not (8,8)
        pos.set_piece(
            Square::from_row_col(6, 7).unwrap(),
            Piece::new(PieceType::King, Color::Black, false),
        );
        // Black pawns blocking all 3 adjacent squares
        // White pawns move UP; Black pawns move DOWN. These are Black pawns
        // so they attack DOWN from their position — they don't attack (8,8).
        pos.set_piece(
            Square::from_row_col(8, 7).unwrap(),
            Piece::new(PieceType::Pawn, Color::Black, false),
        );
        pos.set_piece(
            Square::from_row_col(7, 8).unwrap(),
            Piece::new(PieceType::Pawn, Color::Black, false),
        );
        pos.set_piece(
            Square::from_row_col(7, 7).unwrap(),
            Piece::new(PieceType::Pawn, Color::Black, false),
        );
        // Black rook at (8,3) — defends pawn at (8,7) via row slide
        // (ray blocked by pawn at (8,7), so doesn't reach (8,8))
        pos.set_piece(
            Square::from_row_col(8, 3).unwrap(),
            Piece::new(PieceType::Rook, Color::Black, false),
        );
        pos.current_player = Color::White;
        pos.hash = pos.compute_hash();

        let mut gs = GameState::from_position(pos, 500);

        assert!(!gs.is_in_check(), "White king should NOT be in check");
        let moves = gs.legal_moves();
        assert!(
            moves.is_empty(),
            "White should have no legal moves (stalemate), got {} moves",
            moves.len()
        );

        gs.check_termination();
        assert_eq!(
            gs.result,
            GameResult::Checkmate {
                winner: Color::Black
            },
            "Stalemate should result in loss for the player without moves (White loses)"
        );
    }

    // ===================================================================
    // Gap #1c: check_termination idempotency after no-legal-moves
    // ===================================================================

    /// Calling check_termination multiple times on the same terminal state is safe.
    #[test]
    fn test_check_termination_idempotent_stalemate() {
        // Reuse the stalemate-for-Black setup
        let mut pos = Position::empty();
        pos.set_piece(
            Square::from_row_col(0, 0).unwrap(),
            Piece::new(PieceType::King, Color::Black, false),
        );
        pos.set_piece(
            Square::from_row_col(2, 1).unwrap(),
            Piece::new(PieceType::King, Color::White, false),
        );
        pos.set_piece(
            Square::from_row_col(0, 1).unwrap(),
            Piece::new(PieceType::Pawn, Color::White, false),
        );
        pos.set_piece(
            Square::from_row_col(1, 0).unwrap(),
            Piece::new(PieceType::Pawn, Color::White, false),
        );
        pos.set_piece(
            Square::from_row_col(1, 1).unwrap(),
            Piece::new(PieceType::Pawn, Color::White, false),
        );
        pos.set_piece(
            Square::from_row_col(0, 5).unwrap(),
            Piece::new(PieceType::Rook, Color::White, false),
        );
        pos.current_player = Color::Black;
        pos.hash = pos.compute_hash();

        let mut gs = GameState::from_position(pos, 500);
        gs.check_termination();
        let result_first = gs.result;

        gs.check_termination();
        assert_eq!(
            gs.result, result_first,
            "check_termination should be idempotent on stalemate"
        );

        gs.check_termination();
        assert_eq!(
            gs.result, result_first,
            "check_termination should be idempotent on third call"
        );
    }

    // ===================================================================
    // Gap #10: Cross-module fuzz-like consistency test
    // ===================================================================

    /// Play many random games and verify hash + attack map consistency at every ply.
    /// This catches interaction bugs between game.rs, rules.rs, movegen.rs, and attack.rs.
    #[test]
    fn test_fuzz_consistency_100_games() {
        for seed in 0u64..100 {
            let mut gs = GameState::with_max_ply(200);
            let mut rng_state = seed;

            for _ply in 0..200 {
                gs.check_termination();
                if gs.result.is_terminal() {
                    break;
                }

                let moves = gs.legal_moves();
                if moves.is_empty() {
                    break;
                }

                // Simple xorshift for deterministic "random" move selection
                rng_state ^= rng_state << 13;
                rng_state ^= rng_state >> 7;
                rng_state ^= rng_state << 17;
                let mv = moves[rng_state as usize % moves.len()];

                gs.make_move(mv);

                // Verify hash
                let recomputed_hash = gs.position.compute_hash();
                assert_eq!(
                    gs.position.hash, recomputed_hash,
                    "Hash mismatch in game {} at ply {}",
                    seed, gs.ply
                );

                // Verify attack map
                let recomputed_map = compute_attack_map(&gs.position);
                assert_eq!(
                    gs.attack_map, recomputed_map,
                    "Attack map mismatch in game {} at ply {}",
                    seed, gs.ply
                );

                // Verify pawn columns
                let recomputed_pawn_cols = compute_pawn_columns(&gs.position);
                assert_eq!(
                    gs.pawn_columns, recomputed_pawn_cols,
                    "Pawn columns mismatch in game {} at ply {}",
                    seed, gs.ply
                );
            }
        }
    }

    // ===================================================================
    // Gap #10b: make/unmake roundtrip with captures and drops over many plies
    // ===================================================================

    /// Play forward, then unmake all moves back to the start, verifying at each step.
    #[test]
    fn test_full_game_make_unmake_stack() {
        let mut gs = GameState::new();
        let original_hash = gs.position.hash;
        let original_board = gs.position.board;

        let mut move_stack: Vec<(Move, UndoInfo)> = Vec::new();

        // Play forward 40 ply
        for _ in 0..40 {
            let moves = gs.legal_moves();
            if moves.is_empty() {
                break;
            }
            let mv = moves[0]; // deterministic: always pick first legal move
            let undo = gs.make_move(mv);
            move_stack.push((mv, undo));
        }

        // Now unmake all moves back
        while let Some((mv, undo)) = move_stack.pop() {
            gs.unmake_move(mv, undo);
        }

        assert_eq!(
            gs.position.hash, original_hash,
            "hash not restored after full unmake stack"
        );
        assert_eq!(
            gs.position.board, original_board,
            "board not restored after full unmake stack"
        );
        assert_eq!(gs.ply, 0, "ply should be 0 after full unmake");
    }
}
