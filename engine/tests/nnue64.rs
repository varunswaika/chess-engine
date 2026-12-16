//! A network file with 64 hidden units still loads and updates the
//! accumulator incrementally.

use chess::nnue::{install, Mode, Network, HIDDEN, INPUTS};
use chess::notation::find_move;
use chess::position::Position;

#[test]
fn a_64_unit_network_still_updates_incrementally() {
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut random = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut small = |limit: u64| (random() % (2 * limit + 1)) as i16 - limit as i16;
    let mut feature_bias = [0i16; HIDDEN];
    feature_bias[..64].iter_mut().for_each(|b| *b = small(60));
    let mut output_weights = [0i16; 2 * HIDDEN];
    output_weights[..128].iter_mut().for_each(|w| *w = small(60));
    let network = Network {
        feature_weights: (0..INPUTS * 64).map(|_| small(60)).collect(),
        feature_bias,
        output_weights,
        output_bias: 1234,
        scale: 400,
        mode: Mode::Replace,
        alpha_milli: 1000,
    };
    let bytes = network.to_bytes();
    assert_eq!(i32::from_le_bytes(bytes[4..8].try_into().unwrap()), 64);
    install(&bytes).expect("a 64-unit network loads");

    let start = "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1";
    let mut pos = Position::from_fen(start).unwrap();
    let mut played = Vec::new();
    for text in "e1g1 e8g8".split_whitespace() {
        let m = find_move(&pos, text).unwrap_or_else(|| panic!("{text} should be legal"));
        pos.make(m);
        played.push(m);
        let fresh = Position::from_fen(&pos.fen()).unwrap();
        assert_eq!(pos.accumulator(), fresh.accumulator(), "after {text}");
        assert_eq!(pos.network_eval(), fresh.network_eval(), "after {text}");
    }
    while let Some(m) = played.pop() {
        pos.unmake(m);
    }
    assert_eq!(pos.fen(), start);
    assert_eq!(pos.accumulator(), Position::from_fen(start).unwrap().accumulator());
}
