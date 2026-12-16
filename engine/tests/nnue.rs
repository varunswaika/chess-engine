//! The network's sums are updated move by move; they must always equal the
//! sums of the same position set up from scratch.

use chess::bitboard::WHITE;
use chess::movegen::legal_moves;
use chess::nnue::{install, Network, HIDDEN, INPUTS, QA};
use chess::position::Position;
use chess::search::MATE_BOUND;

#[test]
fn incremental_accumulator_matches_a_fresh_one() {
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut random = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut small = |limit: u64| (random() % (2 * limit + 1)) as i16 - limit as i16;
    let network = Network {
        feature_weights: (0..INPUTS * HIDDEN).map(|_| small(60)).collect(),
        feature_bias: std::array::from_fn(|_| small(60)),
        output_weights: std::array::from_fn(|_| small(60)),
        output_bias: 1234,
        scale: 400,
    };
    install(&network.to_bytes()).expect("the network round-trips through its file format");

    // Random games: castling, en passant and promotions all turn up.
    for _ in 0..40 {
        let mut pos = Position::start();
        let mut line = Vec::new();
        for _ in 0..120 {
            let list = legal_moves(&pos);
            if list.is_empty() {
                break;
            }
            let m = list.as_slice()[(random() % list.len() as u64) as usize];
            let before = (pos.fen(), pos.hash, pos.mg, pos.eg, pos.phase, pos.ply(), pos.network_eval());
            pos.make(m);
            line.push(m);
            assert_eq!(pos.hash, pos.compute_hash());
            let fresh = Position::from_fen(&pos.fen()).unwrap();
            assert_eq!(pos.fen(), fresh.fen());
            assert_eq!(pos.hash, fresh.hash);
            assert_eq!((pos.mg, pos.eg, pos.phase), (fresh.mg, fresh.eg, fresh.phase));
            assert_eq!(pos.network_eval(), fresh.network_eval(), "after {}", pos.fen());
            pos.unmake(m);
            line.pop();
            assert_eq!(
                (pos.fen(), pos.hash, pos.mg, pos.eg, pos.phase, pos.ply(), pos.network_eval()),
                before,
                "undo {}",
                pos.fen()
            );
            pos.make(m);
            line.push(m);
            if !pos.in_check() && random() % 17 == 0 {
                let before = (pos.fen(), pos.hash, pos.mg, pos.eg, pos.phase, pos.ply(), pos.network_eval());
                pos.make_null();
                assert_eq!(pos.hash, pos.compute_hash());
                let fresh = Position::from_fen(&pos.fen()).unwrap();
                assert_eq!(pos.network_eval(), fresh.network_eval());
                pos.unmake_null();
                assert_eq!((pos.fen(), pos.hash, pos.mg, pos.eg, pos.phase, pos.ply(), pos.network_eval()), before);
            }
        }
        while let Some(m) = line.pop() {
            pos.unmake(m);
        }
        let start = Position::start();
        assert_eq!(
            (pos.fen(), pos.hash, pos.mg, pos.eg, pos.phase, pos.ply()),
            (start.fen(), start.hash, start.mg, start.eg, start.phase, start.ply())
        );
        assert_eq!(pos.network_eval(), start.network_eval());
    }
}

#[test]
fn extreme_network_weights_do_not_overflow() {
    let network = Network {
        feature_weights: vec![i16::MAX; INPUTS * HIDDEN],
        feature_bias: [i16::MAX; HIDDEN],
        output_weights: [i16::MAX; 2 * HIDDEN],
        output_bias: i32::MAX,
        scale: i32::MAX,
    };
    let mut accumulator = [[0i16; HIDDEN]; 2];
    network.add(&mut accumulator, WHITE, 0, 0);
    network.add(&mut accumulator, WHITE, 0, 1);
    network.add(&mut accumulator, WHITE, 0, 2);
    network.remove(&mut accumulator, WHITE, 0, 2);
    network.remove(&mut accumulator, WHITE, 0, 1);
    network.remove(&mut accumulator, WHITE, 0, 0);
    assert_eq!(accumulator, [[0; HIDDEN]; 2]);

    let saturated = [[QA as i16; HIDDEN]; 2];
    assert_eq!(network.evaluate(&saturated, WHITE), MATE_BOUND - 1);
    let negative = Network { scale: i32::MIN, ..network };
    assert_eq!(negative.evaluate(&saturated, WHITE), -(MATE_BOUND - 1));
}
