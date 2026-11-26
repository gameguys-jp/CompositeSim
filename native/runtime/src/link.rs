//! リンク (「送信だけ」のモード) の受け手側。
//!
//! エミュレータの機械は映像チップの出力 (画素) を TCP で送るだけにして、受像側の PC が鎖全体
//! (Ref-1 の回路 → 伝送路 → 受像機) を回す。送り手は C (`native/link/csrt_link.c`、GPU も Rust も要らない)。
//! 画素は生成回路の入口 (映像チップのデジタル出力) なので、送る量は小さく (256×240 の DAC のコードで 123 KB / フレーム)、
//! 受像側の結果はローカルで `set_pixels` に渡したときとビット単位で同じになる。
//!
//! 通信 (リトルエンディアン。1 つのメッセージ = 24 バイトの見出し + 中身):
//!
//! | 位置 | 型 | 中身 |
//! |---|---|---|
//! | 0 | u32 | magic ("CSL1") |
//! | 4 | u16 | 種類 (HELLO / FRAME / PALETTE) |
//! | 6 | u16 | flags (HELLO は版) |
//! | 8 | u32 | seq (FRAME の番号。1 ずつ増える) |
//! | 12 | u32 | format (FRAME の画素の形式 `ref1::PIX_*`。HELLO は DAC のビット数) |
//! | 16 | u16, u16 | width, height (画素の大きさ。PALETTE は width = 個数、height = 1) |
//! | 20 | u32 | 中身のバイト数 |
//!
//! - HELLO (受け手 → 送り手、接続の直後): 受け手の回路の画素の大きさと DAC のビット数を知らせる。
//! - FRAME: 生成側の 1 フレームの画素 (行を詰めて並べる。CODE16 は u16 のリトルエンディアン)。
//!   flags の bit 0 (`F_DELTA`) が立っていれば行の差分: 中身の先頭に ceil(height / 8) バイトの「変わった行」のビット列
//!   (行 r はバイト r / 8 のビット r % 8)、続けて変わった行だけを並べる (ほかの行は前のフレームのまま)。
//!   差分は、同じ接続で前に同じ形式・大きさのフレームを受けたときだけ使える。
//! - PALETTE: RGBA8 (u32) の並び (INDEX8 のフレームで使う)。
//!
//! 送り手はエミュレータの 1 フレームごとに 1 回 FRAME を送る (変わらなくても送る)。受け手は FRAME 1 つで鎖を 1 ブロック進める。

use std::io::{Read, Write};
use std::net::TcpStream;

use crate::gpu::Res;
use crate::ref1::{PIX_CODE16, PIX_INDEX8, PIX_RGBA8};

pub const MAGIC: u32 = u32::from_le_bytes(*b"CSL1");
pub const VERSION: u16 = 1;
pub const T_HELLO: u16 = 1;
pub const T_FRAME: u16 = 2;
pub const T_PALETTE: u16 = 3;
pub const F_DELTA: u16 = 1;
pub const HEADER: usize = 24;
/// 既定の待ち受けの番号
pub const PORT: u16 = 5730;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Header {
    pub kind: u16,
    pub flags: u16,
    pub seq: u32,
    pub format: u32,
    pub width: u16,
    pub height: u16,
    pub bytes: u32,
}

impl Header {
    pub fn encode(&self) -> [u8; HEADER] {
        let mut b = [0u8; HEADER];
        b[0..4].copy_from_slice(&MAGIC.to_le_bytes());
        b[4..6].copy_from_slice(&self.kind.to_le_bytes());
        b[6..8].copy_from_slice(&self.flags.to_le_bytes());
        b[8..12].copy_from_slice(&self.seq.to_le_bytes());
        b[12..16].copy_from_slice(&self.format.to_le_bytes());
        b[16..18].copy_from_slice(&self.width.to_le_bytes());
        b[18..20].copy_from_slice(&self.height.to_le_bytes());
        b[20..24].copy_from_slice(&self.bytes.to_le_bytes());
        b
    }

    pub fn decode(b: &[u8; HEADER]) -> Res<Header> {
        let u16_at = |i: usize| u16::from_le_bytes([b[i], b[i + 1]]);
        let u32_at = |i: usize| u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
        if u32_at(0) != MAGIC {
            return Err("リンク: 見出しの magic が違います".into());
        }
        Ok(Header {
            kind: u16_at(4),
            flags: u16_at(6),
            seq: u32_at(8),
            format: u32_at(12),
            width: u16_at(16),
            height: u16_at(18),
            bytes: u32_at(20),
        })
    }
}

/// 画素の形式の 1 画素のバイト数
pub fn bytes_per_pixel(format: u32) -> Res<usize> {
    match format {
        PIX_RGBA8 => Ok(4),
        PIX_CODE16 => Ok(2),
        PIX_INDEX8 => Ok(1),
        f => Err(format!("リンク: 画素の形式 {f} は知りません")),
    }
}

/// 受けたメッセージ
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Msg {
    /// 1 フレームの画素 (差分を戻した、詰めた行。`set_pixels` にそのまま渡せる)
    Frame { seq: u32, format: u32, width: u32, height: u32, data: Vec<u8>, wire_bytes: usize },
    Palette(Vec<u32>),
}

/// 受け手の 1 本の接続。差分を戻して、フレームを詰めた画素で返す。
pub struct LinkConn {
    stream: TcpStream,
    pw: u32,
    ph: u32,
    /// 前のフレーム (形式、詰めた行)
    prev: Option<(u32, Vec<u8>)>,
    last_seq: Option<u32>,
    /// seq が飛んだ回数 (送り手がフレームを送らなかった)
    pub gaps: u64,
}

impl LinkConn {
    /// 受けた接続に HELLO (画素の大きさと DAC のビット数) を送る。
    pub fn new(stream: TcpStream, pixel_size: (u32, u32, u32)) -> Res<LinkConn> {
        let (pw, ph, bits) = pixel_size;
        let _ = stream.set_nodelay(true);
        let hello = Header {
            kind: T_HELLO,
            flags: VERSION,
            seq: 0,
            format: bits,
            width: u16::try_from(pw).map_err(|_| "リンク: 画素の横幅が大きすぎます")?,
            height: u16::try_from(ph).map_err(|_| "リンク: 画素の行数が大きすぎます")?,
            bytes: 0,
        };
        let mut c = LinkConn { stream, pw, ph, prev: None, last_seq: None, gaps: 0 };
        c.stream.write_all(&hello.encode()).map_err(|e| format!("リンク: HELLO を送れません: {e}"))?;
        Ok(c)
    }

    /// 次のメッセージ。送り手が接続を閉じたら None。
    pub fn next(&mut self) -> Res<Option<Msg>> {
        let mut hb = [0u8; HEADER];
        match self.stream.read_exact(&mut hb) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
            Err(e) => return Err(format!("リンク: 受信: {e}")),
        }
        let h = Header::decode(&hb)?;
        let mut body = vec![0u8; h.bytes as usize];
        self.stream.read_exact(&mut body).map_err(|e| format!("リンク: 受信: {e}"))?;
        match h.kind {
            T_FRAME => self.frame(&h, &body).map(Some),
            T_PALETTE => {
                let n = h.width as usize;
                if n == 0 || n > 256 || body.len() != 4 * n {
                    return Err("リンク: パレットの大きさが違います".into());
                }
                Ok(Some(Msg::Palette(body.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())))
            }
            k => Err(format!("リンク: メッセージの種類 {k} は知りません")),
        }
    }

    fn frame(&mut self, h: &Header, body: &[u8]) -> Res<Msg> {
        let (w, hh) = (h.width as u32, h.height as u32);
        if (w, hh) != (self.pw, self.ph) {
            return Err(format!("リンク: 画素の大きさ {w}×{hh} が回路 ({}×{}) と違います", self.pw, self.ph));
        }
        let row = w as usize * bytes_per_pixel(h.format)?;
        let rows = hh as usize;
        let data = if h.flags & F_DELTA != 0 {
            let nb = rows.div_ceil(8);
            let mut cur = match self.prev.take() {
                Some((f, v)) if f == h.format && v.len() == row * rows => v,
                _ => return Err("リンク: 差分のフレームの前に、同じ形式のフレームがありません".into()),
            };
            if body.len() < nb {
                return Err("リンク: 差分のビット列が短い".into());
            }
            let (bits, mut rest) = body.split_at(nb);
            for r in 0..rows {
                if bits[r / 8] >> (r % 8) & 1 != 0 {
                    if rest.len() < row {
                        return Err("リンク: 差分の行が足りません".into());
                    }
                    cur[r * row..(r + 1) * row].copy_from_slice(&rest[..row]);
                    rest = &rest[row..];
                }
            }
            if !rest.is_empty() {
                return Err("リンク: 差分の行が余っています".into());
            }
            cur
        } else {
            if body.len() != row * rows {
                return Err("リンク: フレームの大きさが違います".into());
            }
            body.to_vec()
        };
        if let Some(s) = self.last_seq {
            if h.seq != s.wrapping_add(1) {
                self.gaps += 1;
            }
        }
        self.last_seq = Some(h.seq);
        self.prev = Some((h.format, data.clone()));
        Ok(Msg::Frame { seq: h.seq, format: h.format, width: w, height: hh, data, wire_bytes: HEADER + body.len() })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::{TcpListener, TcpStream};

    fn send(s: &mut TcpStream, h: Header, body: &[u8]) {
        let mut h = h;
        h.bytes = body.len() as u32;
        s.write_all(&h.encode()).unwrap();
        s.write_all(body).unwrap();
    }

    #[test]
    fn delta_roundtrip() {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap();
        let t = std::thread::spawn(move || {
            let mut s = TcpStream::connect(addr).unwrap();
            let mut hb = [0u8; HEADER];
            s.read_exact(&mut hb).unwrap();
            let h = Header::decode(&hb).unwrap();
            assert_eq!((h.kind, h.flags, h.format, h.width, h.height), (T_HELLO, VERSION, 4, 3, 10));
            let f = |seq, flags| Header { kind: T_FRAME, flags, seq, format: PIX_INDEX8, width: 3, height: 10, bytes: 0 };
            let full: Vec<u8> = (0..30).collect();
            send(&mut s, f(7, 0), &full);
            // 行 1 と 9 を変える
            let mut body = vec![0b0000_0010, 0b0000_0010];
            body.extend([100, 101, 102, 200, 201, 202]);
            send(&mut s, f(8, F_DELTA), &body);
            send(&mut s, Header { kind: T_PALETTE, flags: 0, seq: 0, format: 0, width: 2, height: 1, bytes: 0 }, &[1, 0, 0, 0, 0xff, 0xff, 0xff, 0xff]);
            send(&mut s, f(10, F_DELTA), &[0, 0]);
        });
        let (st, _) = l.accept().unwrap();
        let mut c = LinkConn::new(st, (3, 10, 4)).unwrap();
        let Some(Msg::Frame { data, seq: 7, .. }) = c.next().unwrap() else { panic!() };
        assert_eq!(data, (0..30).collect::<Vec<u8>>());
        let Some(Msg::Frame { data, seq: 8, .. }) = c.next().unwrap() else { panic!() };
        let mut want: Vec<u8> = (0..30).collect();
        want[3..6].copy_from_slice(&[100, 101, 102]);
        want[27..30].copy_from_slice(&[200, 201, 202]);
        assert_eq!(data, want);
        assert_eq!(c.next().unwrap(), Some(Msg::Palette(vec![1, 0xffff_ffff])));
        let Some(Msg::Frame { data: d2, seq: 10, .. }) = c.next().unwrap() else { panic!() };
        assert_eq!(d2, want);
        assert_eq!(c.gaps, 1);
        assert_eq!(c.next().unwrap(), None);
        t.join().unwrap();
    }
}
