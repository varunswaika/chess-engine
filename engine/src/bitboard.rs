//! Bitboards: a set of squares is one 64-bit word, bit 0 = a1, bit 63 = h8.
//! Knight, king and pawn attacks are plain tables. Bishop and rook attacks
//! use magic bitboards: the blockers on the piece's lines are multiplied by a
//! constant that gathers them into the top bits, which index a table of
//! precomputed attack sets. The tables are built at compile time.

pub const WHITE: usize = 0;
pub const BLACK: usize = 1;

pub const PAWN: usize = 0;
pub const KNIGHT: usize = 1;
pub const BISHOP: usize = 2;
pub const ROOK: usize = 3;
pub const QUEEN: usize = 4;
pub const KING: usize = 5;
/// Board entry for an empty square.
pub const EMPTY: u8 = 6;

pub const FILE_A: u64 = 0x0101_0101_0101_0101;
pub const FILE_H: u64 = FILE_A << 7;
pub const RANK_1: u64 = 0xff;
pub const RANK_8: u64 = RANK_1 << 56;

#[inline]
pub fn bit(sq: usize) -> u64 {
    1u64 << sq
}

#[inline]
pub fn lsb(b: u64) -> usize {
    b.trailing_zeros() as usize
}

/// Iterates over the squares of a set, lowest first.
pub struct Bits(pub u64);

impl Iterator for Bits {
    type Item = usize;
    #[inline]
    fn next(&mut self) -> Option<usize> {
        if self.0 == 0 {
            return None;
        }
        let sq = lsb(self.0);
        self.0 &= self.0 - 1;
        Some(sq)
    }
}

#[inline]
pub fn bits(b: u64) -> Bits {
    Bits(b)
}

#[derive(Clone, Copy)]
struct Magic {
    mask: u64,
    factor: u64,
    shift: u32,
    offset: usize,
}

struct Tables {
    knight: [u64; 64],
    king: [u64; 64],
    pawn: [[u64; 64]; 2],
    between: [u64; 64 * 64],
    line: [u64; 64 * 64],
    bishop: [Magic; 64],
    rook: [Magic; 64],
    sliding: [u64; SLIDING_LEN],
}

const BISHOP_DIRS: [(i32, i32); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];
const ROOK_DIRS: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];

/// Attacks found the slow way, by walking each ray until a blocker.
const fn ray_attacks(sq: usize, occupied: u64, dirs: &[(i32, i32); 4]) -> u64 {
    let mut attacks = 0;
    let mut i = 0;
    while i < 4 {
        let (df, dr) = dirs[i];
        let (mut f, mut r) = ((sq % 8) as i32 + df, (sq / 8) as i32 + dr);
        while f >= 0 && f < 8 && r >= 0 && r < 8 {
            let b = 1u64 << ((r * 8 + f) as usize);
            attacks |= b;
            if occupied & b != 0 {
                break;
            }
            f += df;
            r += dr;
        }
        i += 1;
    }
    attacks
}

const fn step_attacks(sq: usize, steps: &[(i32, i32)]) -> u64 {
    let mut attacks = 0;
    let mut i = 0;
    while i < steps.len() {
        let (df, dr) = steps[i];
        let (f, r) = ((sq % 8) as i32 + df, (sq / 8) as i32 + dr);
        if f >= 0 && f < 8 && r >= 0 && r < 8 {
            attacks |= 1u64 << ((r * 8 + f) as usize);
        }
        i += 1;
    }
    attacks
}

/// A blocker on the last square of a ray changes nothing, so the edges are
/// left out of the mask.
const fn magic_mask(sq: usize, dirs: &[(i32, i32); 4]) -> u64 {
    let edges = ((RANK_1 | RANK_8) & !(RANK_1 << (sq & 56))) | ((FILE_A | FILE_H) & !(FILE_A << (sq & 7)));
    ray_attacks(sq, 0, dirs) & !edges
}

const fn sliding_len() -> usize {
    let mut total = 0;
    let mut sq = 0;
    while sq < 64 {
        total += 1usize << magic_mask(sq, &BISHOP_DIRS).count_ones();
        total += 1usize << magic_mask(sq, &ROOK_DIRS).count_ones();
        sq += 1;
    }
    total
}

const SLIDING_LEN: usize = sliding_len();

const fn fill_magic(
    sliding: &mut [u64],
    offset: usize,
    sq: usize,
    dirs: &[(i32, i32); 4],
    mask: u64,
    factor: u64,
    shift: u32,
) {
    let mut subset = 0u64;
    loop {
        let attacks = ray_attacks(sq, subset, dirs);
        let index = (subset.wrapping_mul(factor) >> shift) as usize;
        sliding[offset + index] = attacks;
        subset = subset.wrapping_sub(mask) & mask;
        if subset == 0 {
            break;
        }
    }
}

const fn build_tables() -> Tables {
    let knight_steps = [(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)];
    let king_steps = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)];
    let mut t = Tables {
        knight: [0; 64],
        king: [0; 64],
        pawn: [[0; 64]; 2],
        between: [0; 64 * 64],
        line: [0; 64 * 64],
        bishop: [Magic { mask: 0, factor: 0, shift: 0, offset: 0 }; 64],
        rook: [Magic { mask: 0, factor: 0, shift: 0, offset: 0 }; 64],
        sliding: [0; SLIDING_LEN],
    };
    let mut sq = 0;
    while sq < 64 {
        t.knight[sq] = step_attacks(sq, &knight_steps);
        t.king[sq] = step_attacks(sq, &king_steps);
        t.pawn[WHITE][sq] = step_attacks(sq, &[(-1, 1), (1, 1)]);
        t.pawn[BLACK][sq] = step_attacks(sq, &[(-1, -1), (1, -1)]);
        sq += 1;
    }
    let mut offset = 0;
    let mut sq = 0;
    while sq < 64 {
        let mask = magic_mask(sq, &BISHOP_DIRS);
        let factor = BISHOP_FACTOR[sq];
        let shift = 64 - mask.count_ones();
        let magic = Magic { mask, factor, shift, offset };
        fill_magic(&mut t.sliding, offset, sq, &BISHOP_DIRS, mask, factor, shift);
        t.bishop[sq] = magic;
        offset += 1usize << mask.count_ones();
        let mask = magic_mask(sq, &ROOK_DIRS);
        let factor = ROOK_FACTOR[sq];
        let shift = 64 - mask.count_ones();
        let magic = Magic { mask, factor, shift, offset };
        fill_magic(&mut t.sliding, offset, sq, &ROOK_DIRS, mask, factor, shift);
        t.rook[sq] = magic;
        offset += 1usize << mask.count_ones();
        sq += 1;
    }
    let mut a = 0;
    while a < 64 {
        let mut which = 0;
        while which < 2 {
            let dirs = if which == 0 { &BISHOP_DIRS } else { &ROOK_DIRS };
            let attacks = ray_attacks(a, 0, dirs);
            let mut remaining = attacks;
            while remaining != 0 {
                let b = remaining.trailing_zeros() as usize;
                remaining &= remaining - 1;
                t.between[a * 64 + b] = ray_attacks(a, 1u64 << b, dirs) & ray_attacks(b, 1u64 << a, dirs);
                t.line[a * 64 + b] = (attacks & ray_attacks(b, 0, dirs)) | (1u64 << a) | (1u64 << b);
            }
            which += 1;
        }
        a += 1;
    }
    t
}

// Magic factors for the masks in `magic_mask`, found once and kept here so
// the attack tables can be built at compile time.
#[rustfmt::skip]
const BISHOP_FACTOR: [u64; 64] = [
    0x8008029802002200, 0x4202100102008801, 0x0041020881024000, 0x2418061040804001,
    0x0804504004140804, 0x0200829040030010, 0x0000809008200200, 0x0002044208040200,
    0x0001911001010c01, 0x0200200404006840, 0x05009001284110c0, 0x7150680a410a0004,
    0x0002940421001011, 0x0002020202200002, 0x0004008208224282, 0x2010004208010801,
    0x0040004504040c00, 0x0109002002008200, 0x0008801004220020, 0x844c802802024027,
    0xc0120024010c0200, 0x0812080100a00401, 0x0014241044220800, 0x00824102020a0184,
    0x0004208040088100, 0x0021042008080800, 0x4200404104050208, 0x0048a00804010020,
    0x0007840000802000, 0xd804081001010080, 0x10184b100a008208, 0x0004028c00221100,
    0x4801049120c19000, 0x0440900804040840, 0x6084020a48080080, 0x0882404800248200,
    0x0084210010040040, 0x0410100282004040, 0x8002040840040210, 0x3001040485802220,
    0x0005080240007000, 0x80010402020c2008, 0x0140104138001000, 0x0200404200802808,
    0x082102a00a006100, 0xa0a02004014284a0, 0x0411440080800400, 0x2011181083060b80,
    0x2804010802900040, 0x0000804442200010, 0xc000050098440008, 0x001b4000c2088000,
    0x000200b010504220, 0x0003404801010400, 0x1808081004084120, 0xb020111402908050,
    0x4202088088180201, 0x0500428201412030, 0x0202000212010404, 0x0000008400420200,
    0x00300c4040250110, 0x0b20008810500080, 0x4a08041002420410, 0x8058200804604082,
];

#[rustfmt::skip]
const ROOK_FACTOR: [u64; 64] = [
    0x2080002080400010, 0x00c0002001401000, 0x2100110008402002, 0x0880080081041000,
    0x0200020020041008, 0x2300040008010012, 0x0c00283004008201, 0x0180010000407a80,
    0x0168800080400020, 0x0010400040201000, 0x1001002001001048, 0x1001002408100100,
    0x0801000408010012, 0x4001000209000400, 0x08a20004c8020001, 0x2002801145002280,
    0x0080860021004200, 0x001000c009402002, 0x0010002008002400, 0x100a808010020800,
    0x8101010008000410, 0x0244008002000480, 0x0000040010810208, 0x2000020000448534,
    0x4104400480008033, 0x0000810100204000, 0x0440430900200010, 0x0002090100100420,
    0x4400080100041100, 0x0001000300080400, 0x0004084400011002, 0x0023040200008041,
    0x0580050043002080, 0x0400804002802008, 0x0001002001004010, 0x1000200901001000,
    0x0000080080800400, 0x5404800200800401, 0x2000020804000150, 0x0800008402000041,
    0x0180002000504000, 0x0070002000424008, 0x1040408012020020, 0x8010040008004040,
    0x2001080100110004, 0x0000020004008080, 0x0021010810040002, 0x0800008c43020024,
    0x0000800021005100, 0x0080984000210100, 0x0401220144108200, 0x6008018210030880,
    0x0884000800800480, 0x0005220080640080, 0x0482011002080400, 0x2000210044008200,
    0x8208210040120882, 0x0040008100102049, 0x0042102082000a42, 0xc401210810000501,
    0x0241001002480005, 0x0081000400880241, 0x0000009008024124, 0x0048122980410402,
];

static TABLES: Tables = build_tables();

#[inline]
pub fn knight_attacks(sq: usize) -> u64 {
    TABLES.knight[sq]
}

#[inline]
pub fn king_attacks(sq: usize) -> u64 {
    TABLES.king[sq]
}

/// Squares a pawn of `colour` on `sq` attacks.
#[inline]
pub fn pawn_attacks(colour: usize, sq: usize) -> u64 {
    TABLES.pawn[colour][sq]
}

#[inline]
fn slide(magic: &Magic, occupied: u64) -> u64 {
    let index = ((occupied & magic.mask).wrapping_mul(magic.factor) >> magic.shift) as usize;
    TABLES.sliding[magic.offset + index]
}

#[inline]
pub fn bishop_attacks(sq: usize, occupied: u64) -> u64 {
    slide(&TABLES.bishop[sq], occupied)
}

#[inline]
pub fn rook_attacks(sq: usize, occupied: u64) -> u64 {
    slide(&TABLES.rook[sq], occupied)
}

/// Squares strictly between two squares on a shared line, else empty.
#[inline]
pub fn between(a: usize, b: usize) -> u64 {
    TABLES.between[a * 64 + b]
}

/// The whole line through two squares, edge to edge, else empty.
#[inline]
pub fn line(a: usize, b: usize) -> u64 {
    TABLES.line[a * 64 + b]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn magic_attacks_match_the_slow_ray_walk() {
        for sq in 0..64 {
            let bmask = magic_mask(sq, &BISHOP_DIRS);
            let mut blockers = 0u64;
            loop {
                let occupied = blockers | FILE_A | RANK_8;
                assert_eq!(bishop_attacks(sq, occupied), ray_attacks(sq, occupied, &BISHOP_DIRS), "bishop {sq}");
                blockers = blockers.wrapping_sub(bmask) & bmask;
                if blockers == 0 {
                    break;
                }
            }
            let rmask = magic_mask(sq, &ROOK_DIRS);
            let mut blockers = 0u64;
            loop {
                let occupied = blockers | FILE_A | RANK_8;
                assert_eq!(rook_attacks(sq, occupied), ray_attacks(sq, occupied, &ROOK_DIRS), "rook {sq}");
                blockers = blockers.wrapping_sub(rmask) & rmask;
                if blockers == 0 {
                    break;
                }
            }
        }
    }
}
